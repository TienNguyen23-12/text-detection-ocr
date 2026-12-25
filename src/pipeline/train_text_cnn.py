import argparse
import csv
import json
import random
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.image_utils import (
    compose_transforms,
    crop_bounding_box,
    map_detections_to_source_frame,
    to_grayscale,
    validate_image,
)
from src.core.interfaces import BasePreprocessor, BaseTextDetector
from src.core.models import BoundingBox, RecognizedText
from src.detection.classical import build_text_proposal_detector
from src.detection.text_region_cnn import TextRegionCNN, crop_box_windows
from src.evaluation.dataset import (
    DatasetSample,
    ICDAR2015DatasetLoader,
    annotations_to_ground_truths,
)
from src.evaluation.metrics import merge_into_text_lines
from src.pipeline.config_loader import load_merged_config
from src.preprocessing.augmentation import DocumentAugmentor
from src.preprocessing.presets import build_default_dip_preprocessors


def _require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyTorch is required for training TextRegionCNN") from exc
    return torch, nn, DataLoader


class Uint8PatchDataset:
    def __init__(
        self,
        images_tensor: Any,
        labels_tensor: Any,
        augment: bool = False,
        seed: int = 42,
        torch_mod: Any = None,
    ) -> None:
        self._images = images_tensor
        self._labels = labels_tensor
        self._augment = augment
        self._rng = random.Random(seed)
        if torch_mod is None and augment:
            torch_mod, _, _ = _require_torch()
        self._torch = torch_mod

    def __len__(self) -> int:
        return int(self._labels.size(0))

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        tensor = self._images[index].float().div_(255.0)
        if self._augment:
            alpha = self._rng.uniform(0.85, 1.15)
            beta = self._rng.uniform(-0.06, 0.06)
            tensor = tensor.mul(alpha).add_(beta)
            noise_std = self._rng.uniform(0.0, 0.025)
            if noise_std > 0.005 and self._torch is not None:
                tensor = tensor.add_(self._torch.randn_like(tensor) * noise_std)
            tensor = tensor.clamp_(0.0, 1.0)
        return tensor, self._labels[index]


def _load_pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def compute_overlap_shares(box: BoundingBox, text_boxes: np.ndarray) -> np.ndarray:
    widths = np.minimum(box.x_max, text_boxes[:, 2]) - np.maximum(
        box.x_min, text_boxes[:, 0]
    )
    heights = np.minimum(box.y_max, text_boxes[:, 3]) - np.maximum(
        box.y_min, text_boxes[:, 1]
    )
    text_areas = (text_boxes[:, 2] - text_boxes[:, 0]) * (
        text_boxes[:, 3] - text_boxes[:, 1]
    )
    smaller_areas = np.maximum(np.minimum(box.area, text_areas), 1)
    return np.maximum(widths, 0) * np.maximum(heights, 0) / smaller_areas


def stack_box_corners(boxes: list[BoundingBox]) -> np.ndarray:
    return np.array(
        [(box.x_min, box.y_min, box.x_max, box.y_max) for box in boxes],
        dtype=np.float64,
    ).reshape(-1, 4)


def compute_line_fits(boxes: np.ndarray, lines: np.ndarray) -> np.ndarray:
    if len(boxes) == 0 or len(lines) == 0:
        return np.zeros(len(boxes), dtype=np.float64)
    shared_widths = np.maximum(
        np.minimum(boxes[:, None, 2], lines[None, :, 2])
        - np.maximum(boxes[:, None, 0], lines[None, :, 0]),
        0,
    )
    shared_heights = np.maximum(
        np.minimum(boxes[:, None, 3], lines[None, :, 3])
        - np.maximum(boxes[:, None, 1], lines[None, :, 1]),
        0,
    )
    shared_areas = shared_widths * shared_heights
    box_areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    clipped_line_areas = shared_widths * (lines[:, 3] - lines[:, 1])[None, :]
    union_areas = box_areas[:, None] + clipped_line_areas - shared_areas
    return (shared_areas / np.maximum(union_areas, 1.0)).max(axis=1)


@dataclass(frozen=True)
class MinedProposals:
    boxes: list[BoundingBox]
    windows: list[np.ndarray]
    line_fits: np.ndarray


@dataclass(frozen=True)
class ProposalLabelRule:
    min_line_fit: float = 0.5
    max_background_fit: float = 0.3
    text_only_sources: tuple[str, ...] = ()

    def label_of(self, line_fit: float, source: str) -> int | None:
        if line_fit >= self.min_line_fit:
            return 1
        if line_fit > self.max_background_fit or source in self.text_only_sources:
            return None
        return 0


@dataclass(frozen=True)
class ProposalPatches:
    images: np.ndarray
    labels: np.ndarray
    sources: np.ndarray


def compute_balanced_sampling_weights(
    labels: np.ndarray, sources: np.ndarray
) -> np.ndarray:
    weights = np.zeros(len(labels), dtype=np.float64)
    for label in np.unique(labels):
        label_sources = np.unique(sources[labels == label])
        for source in label_sources:
            group = (labels == label) & (sources == source)
            weights[group] = 1.0 / (len(label_sources) * group.sum())
    return weights


@dataclass(frozen=True)
class PatchSample:
    image: np.ndarray
    label: int


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    val_f1: float = 0.0
    learning_rate: float = 0.0


@dataclass(frozen=True)
class PatchEvaluationMetrics:
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    total_patches: int
    positive_patches: int
    negative_patches: int


@dataclass(frozen=True)
class TrainingSummary:
    best_epoch: int
    best_val_accuracy: float
    weights_path: Path
    history_csv_path: Path
    plot_path: Path
    history: list[EpochMetrics]
    best_val_loss: float = 0.0
    best_val_f1: float = 0.0


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 5e-4
    label_smoothing: float = 0.05
    dropout: float = 0.3
    early_stopping_patience: int = 5
    lr_scheduler_patience: int = 2
    lr_scheduler_factor: float = 0.5
    checkpoint_metric: str = "val_loss"
    use_class_weights: bool = True
    max_class_weight: float = 5.0
    adaptive_negatives: bool = True
    offline_augment_positives: bool = False
    patch_size: tuple[int, int] = (32, 64)
    roi_padding_px: int = 2
    negatives_per_image: int = 6
    hard_negatives_per_image: int = 4
    max_negative_overlap: float = 0.1
    max_patches_per_source: int | None = None
    patch_shard_size: int = 2000
    num_workers: int = 0
    io_workers: int = 8
    seed: int = 42
    device: str = "auto"
    augment_train: bool = True
    proposal_sources: tuple[str, ...] = ()
    proposal_min_line_fit: float = 0.5
    proposal_max_background_fit: float = 0.3
    proposal_text_only_sources: tuple[str, ...] = ()
    proposal_degraded_copies: int = 0
    document_epochs: int = 0
    document_learning_rate: float = 3e-4

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError("label_smoothing must be in [0.0, 1.0)")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0.0, 1.0)")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be >= 0")
        if self.lr_scheduler_patience < 0:
            raise ValueError("lr_scheduler_patience must be >= 0")
        if not 0.0 < self.lr_scheduler_factor < 1.0:
            raise ValueError("lr_scheduler_factor must be in (0.0, 1.0)")
        if self.checkpoint_metric not in {"val_loss", "val_accuracy"}:
            raise ValueError("checkpoint_metric must be 'val_loss' or 'val_accuracy'")
        if self.max_class_weight < 1.0:
            raise ValueError("max_class_weight must be >= 1.0")
        if self.negatives_per_image < 0:
            raise ValueError("negatives_per_image must be >= 0")
        if self.hard_negatives_per_image < 0:
            raise ValueError("hard_negatives_per_image must be >= 0")
        if not 0.0 <= self.max_negative_overlap <= 1.0:
            raise ValueError("max_negative_overlap must be in [0.0, 1.0]")
        if self.max_patches_per_source is not None and self.max_patches_per_source <= 0:
            raise ValueError("max_patches_per_source must be > 0")
        if self.patch_shard_size <= 0:
            raise ValueError("patch_shard_size must be > 0")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.io_workers <= 0:
            raise ValueError("io_workers must be > 0")
        if not 0.0 < self.proposal_min_line_fit <= 1.0:
            raise ValueError("proposal_min_line_fit must be in (0.0, 1.0]")
        if not 0.0 <= self.proposal_max_background_fit < self.proposal_min_line_fit:
            raise ValueError(
                "proposal_max_background_fit must be in [0.0, proposal_min_line_fit)"
            )
        if self.proposal_degraded_copies < 0:
            raise ValueError("proposal_degraded_copies must be >= 0")
        if self.document_epochs < 0:
            raise ValueError("document_epochs must be >= 0")
        if self.document_learning_rate <= 0.0:
            raise ValueError("document_learning_rate must be > 0")

    @property
    def proposal_label_rule(self) -> ProposalLabelRule:
        return ProposalLabelRule(
            min_line_fit=self.proposal_min_line_fit,
            max_background_fit=self.proposal_max_background_fit,
            text_only_sources=self.proposal_text_only_sources,
        )

    @classmethod
    def from_config_dict(cls, config: dict[str, Any]) -> "TrainingConfig":
        training_cfg = config.get("training", {})
        dataset_cfg = config.get("dataset", {})
        raw_patch = training_cfg.get("patch_size", [32, 64])
        patch_size = (int(raw_patch[0]), int(raw_patch[1]))
        raw_cap = training_cfg.get("max_patches_per_source")
        max_patches = int(raw_cap) if raw_cap is not None else None
        return cls(
            epochs=int(training_cfg.get("epochs", 30)),
            batch_size=int(training_cfg.get("batch_size", 32)),
            learning_rate=float(training_cfg.get("learning_rate", 0.001)),
            weight_decay=float(training_cfg.get("weight_decay", 5e-4)),
            label_smoothing=float(training_cfg.get("label_smoothing", 0.05)),
            dropout=float(training_cfg.get("dropout", 0.3)),
            early_stopping_patience=int(training_cfg.get("early_stopping_patience", 5)),
            lr_scheduler_patience=int(training_cfg.get("lr_scheduler_patience", 2)),
            lr_scheduler_factor=float(training_cfg.get("lr_scheduler_factor", 0.5)),
            checkpoint_metric=str(training_cfg.get("checkpoint_metric", "val_loss")),
            use_class_weights=bool(training_cfg.get("use_class_weights", True)),
            max_class_weight=float(training_cfg.get("max_class_weight", 5.0)),
            adaptive_negatives=bool(training_cfg.get("adaptive_negatives", True)),
            offline_augment_positives=bool(
                training_cfg.get("offline_augment_positives", False)
            ),
            patch_size=patch_size,
            roi_padding_px=int(training_cfg.get("roi_padding_px", 2)),
            negatives_per_image=int(training_cfg.get("negatives_per_image", 6)),
            hard_negatives_per_image=int(
                training_cfg.get("hard_negatives_per_image", 4)
            ),
            max_negative_overlap=float(training_cfg.get("max_negative_overlap", 0.1)),
            max_patches_per_source=max_patches,
            patch_shard_size=int(training_cfg.get("patch_shard_size", 2000)),
            num_workers=int(training_cfg.get("num_workers", 0)),
            io_workers=int(training_cfg.get("io_workers", 8)),
            seed=int(dataset_cfg.get("seed", 42)),
            device=str(training_cfg.get("device", "auto")),
            augment_train=bool(training_cfg.get("augment_train", True)),
            proposal_sources=tuple(training_cfg.get("proposal_sources") or ()),
            proposal_min_line_fit=float(training_cfg.get("proposal_min_line_fit", 0.5)),
            proposal_max_background_fit=float(
                training_cfg.get("proposal_max_background_fit", 0.3)
            ),
            proposal_text_only_sources=tuple(
                training_cfg.get("proposal_text_only_sources") or ()
            ),
            proposal_degraded_copies=int(
                training_cfg.get("proposal_degraded_copies", 0)
            ),
            document_epochs=int(training_cfg.get("document_epochs", 0)),
            document_learning_rate=float(
                training_cfg.get("document_learning_rate", 3e-4)
            ),
        )


class TextPatchDatasetBuilder:
    def __init__(self, augmentor: DocumentAugmentor | None = None) -> None:
        self._augmentor = augmentor if augmentor is not None else DocumentAugmentor()

    def prepare_patch_uint8(
        self, patch: np.ndarray, patch_size: tuple[int, int]
    ) -> np.ndarray:
        validate_image(patch)
        target_height, target_width = patch_size
        resized, _, _ = self._augmentor.resize_with_pad(
            patch,
            target_width=target_width,
            target_height=target_height,
            pad_value=0,
        )
        return resized[np.newaxis, :, :].astype(np.uint8)

    def prepare_patch_tensor(
        self, patch: np.ndarray, patch_size: tuple[int, int]
    ) -> np.ndarray:
        validate_image(patch)
        target_height, target_width = patch_size
        resized, _, _ = self._augmentor.resize_with_pad(
            patch,
            target_width=target_width,
            target_height=target_height,
            pad_value=0,
        )
        normalized = self._augmentor.normalize_zero_one(resized)
        return normalized[np.newaxis, :, :].astype(np.float32)

    def extract_patches(
        self,
        samples: list[DatasetSample],
        patch_size: tuple[int, int] = (32, 64),
        roi_padding_px: int = 2,
        negatives_per_image: int = 5,
        max_negative_overlap: float = 0.1,
        seed: int = 42,
        augment_positives: bool = False,
        hard_negatives_per_image: int = 0,
        max_patches_per_source: int | None = None,
    ) -> list[PatchSample]:
        images_u8, labels = self.extract_uint8_patches(
            samples=samples,
            patch_size=patch_size,
            roi_padding_px=roi_padding_px,
            negatives_per_image=negatives_per_image,
            max_negative_overlap=max_negative_overlap,
            seed=seed,
            augment_positives=augment_positives,
            hard_negatives_per_image=hard_negatives_per_image,
            max_patches_per_source=max_patches_per_source,
            skip_unreadable=False,
        )
        return [
            PatchSample(
                image=(images_u8[idx].astype(np.float32) / 255.0),
                label=int(labels[idx]),
            )
            for idx in range(len(labels))
        ]

    def extract_uint8_patches_divide_and_conquer(
        self,
        samples: list[DatasetSample],
        patch_size: tuple[int, int] = (32, 64),
        roi_padding_px: int = 2,
        negatives_per_image: int = 5,
        max_negative_overlap: float = 0.1,
        seed: int = 42,
        augment_positives: bool = False,
        hard_negatives_per_image: int = 0,
        max_patches_per_source: int | None = None,
        shard_size: int = 2000,
        skip_unreadable: bool = True,
        io_workers: int = 8,
        progress_interval: int = 5000,
        progress_label: str | None = None,
        adaptive_negatives: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        if shard_size <= 0:
            raise ValueError("shard_size must be > 0")
        if not samples:
            empty_shape = (0, 1, patch_size[0], patch_size[1])
            return np.empty(empty_shape, dtype=np.uint8), np.empty((0,), dtype=np.int64)

        shards = self._divide_sample_shards(samples, shard_size=shard_size)
        if len(shards) == 1:
            return self.extract_uint8_patches(
                samples=shards[0],
                patch_size=patch_size,
                roi_padding_px=roi_padding_px,
                negatives_per_image=negatives_per_image,
                max_negative_overlap=max_negative_overlap,
                seed=seed,
                augment_positives=augment_positives,
                hard_negatives_per_image=hard_negatives_per_image,
                max_patches_per_source=max_patches_per_source,
                skip_unreadable=skip_unreadable,
                io_workers=io_workers,
                progress_interval=progress_interval,
                progress_label=progress_label,
                adaptive_negatives=adaptive_negatives,
            )

        shard_caps_list = self._allocate_shard_source_caps(
            shards, max_patches_per_source=max_patches_per_source
        )
        shard_outputs: list[tuple[np.ndarray, np.ndarray]] = []
        total_shards = len(shards)
        shard_progress_interval = (
            min(progress_interval, 1000) if progress_interval > 0 else 0
        )
        for idx, (shard_samples, shard_caps) in enumerate(
            zip(shards, shard_caps_list, strict=True)
        ):
            shard_label = (
                f"{progress_label}-s{idx + 1}/{total_shards}"
                if progress_label is not None
                else None
            )
            shard_images, shard_labels = self.extract_uint8_patches(
                samples=shard_samples,
                patch_size=patch_size,
                roi_padding_px=roi_padding_px,
                negatives_per_image=negatives_per_image,
                max_negative_overlap=max_negative_overlap,
                seed=seed + idx,
                augment_positives=augment_positives,
                hard_negatives_per_image=hard_negatives_per_image,
                max_patches_per_source=max_patches_per_source,
                source_patch_caps=shard_caps,
                skip_unreadable=skip_unreadable,
                io_workers=io_workers,
                progress_interval=shard_progress_interval,
                progress_label=shard_label,
                adaptive_negatives=adaptive_negatives,
            )
            if len(shard_labels) > 0:
                shard_outputs.append((shard_images, shard_labels))

        merged_images, merged_labels = self._merge_patch_tree(
            shard_outputs, patch_size=patch_size
        )
        if progress_label is not None:
            pos_count = int((merged_labels == 1).sum())
            neg_count = int((merged_labels == 0).sum())
            print(
                f"[{progress_label}] Merged {total_shards} shards -> "
                f"{len(merged_labels)} patches (pos={pos_count}, neg={neg_count})",
                flush=True,
            )
        return merged_images, merged_labels

    def _divide_sample_shards(
        self,
        samples: list[DatasetSample],
        shard_size: int,
    ) -> list[list[DatasetSample]]:
        if not samples:
            return []
        if len(samples) <= shard_size:
            return [samples]
        mid = len(samples) // 2
        return self._divide_sample_shards(
            samples[:mid], shard_size=shard_size
        ) + self._divide_sample_shards(samples[mid:], shard_size=shard_size)

    def _allocate_shard_source_caps(
        self,
        shards: list[list[DatasetSample]],
        max_patches_per_source: int | None,
    ) -> list[dict[str, int] | None]:
        if max_patches_per_source is None:
            return [None for _ in shards]

        total_by_source: dict[str, int] = {}
        shard_source_counts: list[dict[str, int]] = []
        for shard in shards:
            counts: dict[str, int] = {}
            for sample in shard:
                counts[sample.source] = counts.get(sample.source, 0) + 1
                total_by_source[sample.source] = (
                    total_by_source.get(sample.source, 0) + 1
                )
            shard_source_counts.append(counts)

        caps_by_shard: list[dict[str, int]] = [{} for _ in shards]
        for source_name, total_count in total_by_source.items():
            shard_indices = [
                idx
                for idx, counts in enumerate(shard_source_counts)
                if counts.get(source_name, 0) > 0
            ]
            allocated = 0
            remainders: list[tuple[float, int]] = []
            for idx in shard_indices:
                exact_share = (
                    max_patches_per_source
                    * shard_source_counts[idx][source_name]
                    / total_count
                )
                base_share = int(exact_share)
                caps_by_shard[idx][source_name] = base_share
                allocated += base_share
                remainders.append((exact_share - base_share, idx))
            leftover = max_patches_per_source - allocated
            remainders.sort(key=lambda item: (-item[0], item[1]))
            for _, idx in remainders[:leftover]:
                caps_by_shard[idx][source_name] += 1

        return caps_by_shard

    def _merge_patch_tree(
        self,
        shard_outputs: list[tuple[np.ndarray, np.ndarray]],
        patch_size: tuple[int, int],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not shard_outputs:
            empty_shape = (0, 1, patch_size[0], patch_size[1])
            return np.empty(empty_shape, dtype=np.uint8), np.empty((0,), dtype=np.int64)
        if len(shard_outputs) == 1:
            return shard_outputs[0]
        mid = len(shard_outputs) // 2
        left_images, left_labels = self._merge_patch_tree(
            shard_outputs[:mid], patch_size=patch_size
        )
        right_images, right_labels = self._merge_patch_tree(
            shard_outputs[mid:], patch_size=patch_size
        )
        return (
            np.concatenate((left_images, right_images), axis=0),
            np.concatenate((left_labels, right_labels), axis=0),
        )

    def extract_uint8_patches(
        self,
        samples: list[DatasetSample],
        patch_size: tuple[int, int] = (32, 64),
        roi_padding_px: int = 2,
        negatives_per_image: int = 5,
        max_negative_overlap: float = 0.1,
        seed: int = 42,
        augment_positives: bool = False,
        hard_negatives_per_image: int = 0,
        max_patches_per_source: int | None = None,
        skip_unreadable: bool = True,
        io_workers: int = 8,
        progress_interval: int = 5000,
        progress_label: str | None = None,
        source_patch_caps: dict[str, int] | None = None,
        adaptive_negatives: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        rng = random.Random(seed)
        patch_images: list[np.ndarray] = []
        patch_labels: list[int] = []
        source_counts: dict[str, int] = {}
        total_samples = len(samples)
        processed_count = 0
        chunk_size = 64

        use_pool = io_workers > 1 and total_samples > 16
        executor = ThreadPoolExecutor(max_workers=io_workers) if use_pool else None
        try:
            cursor = 0
            while cursor < total_samples:
                chunk_samples: list[DatasetSample] = []
                while cursor < total_samples and len(chunk_samples) < chunk_size:
                    candidate = samples[cursor]
                    cursor += 1
                    source_used = source_counts.get(candidate.source, 0)
                    source_cap = (
                        source_patch_caps.get(candidate.source)
                        if source_patch_caps is not None
                        else max_patches_per_source
                    )
                    if source_cap is not None and source_used >= source_cap:
                        continue
                    chunk_samples.append(candidate)

                if not chunk_samples:
                    break

                decoded_images = self._decode_image_chunk(chunk_samples, executor)
                for sample, image in zip(chunk_samples, decoded_images, strict=True):
                    source_used = source_counts.get(sample.source, 0)
                    source_cap = (
                        source_patch_caps.get(sample.source)
                        if source_patch_caps is not None
                        else max_patches_per_source
                    )
                    if source_cap is not None and source_used >= source_cap:
                        continue
                    if image is None:
                        if skip_unreadable:
                            continue
                        raise FileNotFoundError(
                            f"Unable to read sample image: {sample.image_path}"
                        )

                    remaining_for_source = (
                        source_cap - source_used if source_cap is not None else None
                    )
                    added_from_sample = self._extract_sample_patches(
                        image=image,
                        sample=sample,
                        patch_size=patch_size,
                        roi_padding_px=roi_padding_px,
                        negatives_per_image=negatives_per_image,
                        hard_negatives_per_image=hard_negatives_per_image,
                        max_negative_overlap=max_negative_overlap,
                        augment_positives=augment_positives,
                        remaining_for_source=remaining_for_source,
                        rng=rng,
                        patch_images=patch_images,
                        patch_labels=patch_labels,
                        adaptive_negatives=adaptive_negatives,
                    )
                    source_counts[sample.source] = source_used + added_from_sample
                    processed_count += 1
                    if (
                        progress_label is not None
                        and progress_interval > 0
                        and processed_count % progress_interval == 0
                    ):
                        print(
                            f"[{progress_label}] Processed "
                            f"{processed_count}/{total_samples} images -> "
                            f"{len(patch_labels)} patches",
                            flush=True,
                        )
        finally:
            if executor is not None:
                executor.shutdown(wait=True)

        if not patch_images:
            empty_shape = (0, 1, patch_size[0], patch_size[1])
            return np.empty(empty_shape, dtype=np.uint8), np.empty((0,), dtype=np.int64)

        labels_array = np.asarray(patch_labels, dtype=np.int64)
        if progress_label is not None:
            pos_count = int((labels_array == 1).sum())
            neg_count = int((labels_array == 0).sum())
            print(
                f"[{progress_label}] Ready: {len(labels_array)} patches "
                f"(pos={pos_count}, neg={neg_count}) from {source_counts}",
                flush=True,
            )

        return (
            np.stack(patch_images, axis=0).astype(np.uint8),
            labels_array,
        )

    def _decode_image_chunk(
        self,
        chunk_samples: list[DatasetSample],
        executor: ThreadPoolExecutor | None,
    ) -> list[np.ndarray | None]:
        paths = [str(sample.image_path) for sample in chunk_samples]
        if executor is None:
            return [cv2.imread(path) for path in paths]
        return list(executor.map(cv2.imread, paths))

    def _extract_sample_patches(
        self,
        image: np.ndarray,
        sample: DatasetSample,
        patch_size: tuple[int, int],
        roi_padding_px: int,
        negatives_per_image: int,
        hard_negatives_per_image: int,
        max_negative_overlap: float,
        augment_positives: bool,
        remaining_for_source: int | None,
        rng: random.Random,
        patch_images: list[np.ndarray],
        patch_labels: list[int],
        adaptive_negatives: bool = False,
    ) -> int:
        gray = to_grayscale(image)
        gt_boxes = [ann.box for ann in sample.annotations]
        added_from_sample = 0

        for box in gt_boxes:
            if (
                remaining_for_source is not None
                and added_from_sample >= remaining_for_source
            ):
                break
            roi = crop_bounding_box(gray, box, padding=roi_padding_px)
            if roi is None:
                continue
            patch_images.append(self.prepare_patch_uint8(roi, patch_size))
            patch_labels.append(1)
            added_from_sample += 1
            if augment_positives and (
                remaining_for_source is None or added_from_sample < remaining_for_source
            ):
                augmented = self._augment_positive_roi(roi, rng)
                patch_images.append(self.prepare_patch_uint8(augmented, patch_size))
                patch_labels.append(1)
                added_from_sample += 1

        img_h, img_w = gray.shape[:2]
        image_area = max(1, int(img_h) * int(img_w))
        if self._is_full_frame_text_sample(sample, image_area, gt_boxes):
            return added_from_sample

        target_random_neg = negatives_per_image
        target_hard_neg = hard_negatives_per_image
        if adaptive_negatives and gt_boxes:
            if negatives_per_image > 0:
                target_random_neg = max(
                    negatives_per_image, min(negatives_per_image * 4, len(gt_boxes))
                )
            if hard_negatives_per_image > 0:
                target_hard_neg = max(
                    hard_negatives_per_image,
                    min(hard_negatives_per_image * 3, max(1, len(gt_boxes) // 2)),
                )

        negative_boxes = self._sample_negative_boxes(
            image_shape=gray.shape[:2],
            gt_boxes=gt_boxes,
            count=target_random_neg,
            max_overlap=max_negative_overlap,
            rng=rng,
        )
        if target_hard_neg > 0:
            negative_boxes.extend(
                self._sample_hard_negative_boxes(
                    gray=gray,
                    gt_boxes=gt_boxes,
                    count=target_hard_neg,
                    max_overlap=max_negative_overlap,
                    rng=rng,
                )
            )

        for neg_box in negative_boxes:
            if (
                remaining_for_source is not None
                and added_from_sample >= remaining_for_source
            ):
                break
            roi = crop_bounding_box(gray, neg_box, padding=0)
            if roi is None:
                continue
            patch_images.append(self.prepare_patch_uint8(roi, patch_size))
            patch_labels.append(0)
            added_from_sample += 1

        return added_from_sample

    def _is_full_frame_text_sample(
        self,
        sample: DatasetSample,
        image_area: int,
        gt_boxes: list[BoundingBox],
    ) -> bool:
        if sample.source in {"synthtext", "iiit5k", "word_crop"}:
            return True
        return any((box.area / image_area) >= 0.85 for box in gt_boxes)

    def _augment_positive_roi(self, roi: np.ndarray, rng: random.Random) -> np.ndarray:
        alpha = rng.uniform(0.85, 1.15)
        beta = rng.uniform(-12.0, 12.0)
        return self._augmentor.adjust_brightness_contrast(roi, alpha=alpha, beta=beta)

    def _sample_hard_negative_boxes(
        self,
        gray: np.ndarray,
        gt_boxes: list[BoundingBox],
        count: int,
        max_overlap: float,
        rng: random.Random,
    ) -> list[BoundingBox]:
        if count <= 0:
            return []
        candidates = self._sample_negative_boxes(
            image_shape=gray.shape[:2],
            gt_boxes=gt_boxes,
            count=count * 10,
            max_overlap=max_overlap,
            rng=rng,
        )
        if not candidates:
            return []

        grad_x = cv2.Sobel(
            gray, cv2.CV_32F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT
        )
        grad_y = cv2.Sobel(
            gray, cv2.CV_32F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT
        )
        energy_map = np.abs(grad_x) + np.abs(grad_y)
        integral = cv2.integral(energy_map)

        scored: list[tuple[float, BoundingBox]] = []
        for box in candidates:
            area = max(1, box.area)
            box_sum = (
                integral[box.y_max, box.x_max]
                - integral[box.y_min, box.x_max]
                - integral[box.y_max, box.x_min]
                + integral[box.y_min, box.x_min]
            )
            scored.append((float(box_sum / area), box))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [box for _, box in scored[:count]]

    def _sample_negative_boxes(
        self,
        image_shape: tuple[int, int],
        gt_boxes: list[BoundingBox],
        count: int,
        max_overlap: float,
        rng: random.Random,
    ) -> list[BoundingBox]:
        if count <= 0:
            return []
        height, width = image_shape
        if height < 12 or width < 16:
            return []

        min_w = min(24, max(8, width // 6))
        max_w = max(min_w + 1, min(160, width // 2))
        min_h = min(12, max(8, height // 6))
        max_h = max(min_h + 1, min(80, height // 2))

        text_boxes = np.array(
            [(box.x_min, box.y_min, box.x_max, box.y_max) for box in gt_boxes],
            dtype=np.int64,
        ).reshape(-1, 4)
        selected: list[BoundingBox] = []
        attempts = 0
        max_attempts = count * 25
        while len(selected) < count and attempts < max_attempts:
            attempts += 1
            box_w = rng.randint(min_w, min(max_w, width - 1))
            box_h = rng.randint(min_h, min(max_h, height - 1))
            x_min = rng.randint(0, width - box_w)
            y_min = rng.randint(0, height - box_h)
            candidate = BoundingBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_min + box_w,
                y_max=y_min + box_h,
                confidence=1.0,
            )
            if np.all(compute_overlap_shares(candidate, text_boxes) <= max_overlap):
                selected.append(candidate)
        return selected


class RandomDocumentDegrader:
    def __init__(self, augmentor: DocumentAugmentor | None = None) -> None:
        self._augmentor = augmentor if augmentor is not None else DocumentAugmentor()
        self._degradations: tuple[
            Callable[[np.ndarray, random.Random], np.ndarray], ...
        ] = (
            self._add_salt_pepper_noise,
            self._add_gaussian_noise,
            self._add_motion_blur,
            self._reduce_light,
            self._add_uneven_illumination,
        )

    def degrade(self, image: np.ndarray, rng: random.Random) -> np.ndarray:
        return rng.choice(self._degradations)(image, rng)

    def _add_salt_pepper_noise(
        self, image: np.ndarray, rng: random.Random
    ) -> np.ndarray:
        return self._augmentor.add_salt_pepper_noise(
            image, amount=rng.uniform(0.01, 0.04), seed=rng.getrandbits(32)
        )

    def _add_gaussian_noise(self, image: np.ndarray, rng: random.Random) -> np.ndarray:
        return self._augmentor.add_gaussian_noise(
            image, sigma=rng.uniform(8.0, 25.0), seed=rng.getrandbits(32)
        )

    def _add_motion_blur(self, image: np.ndarray, rng: random.Random) -> np.ndarray:
        return self._augmentor.add_motion_blur(
            image,
            kernel_size=rng.choice((3, 5, 7, 9)),
            angle_deg=rng.uniform(-90.0, 90.0),
        )

    def _reduce_light(self, image: np.ndarray, rng: random.Random) -> np.ndarray:
        return self._augmentor.adjust_brightness_contrast(
            image, alpha=rng.uniform(0.5, 0.85), beta=rng.uniform(-30.0, 0.0)
        )

    def _add_uneven_illumination(
        self, image: np.ndarray, rng: random.Random
    ) -> np.ndarray:
        return self._augmentor.add_uneven_illumination(
            image, strength=rng.uniform(0.3, 0.7)
        )


class ProposalPatchMiner:
    def __init__(
        self,
        preprocessors: list[BasePreprocessor] | None = None,
        proposal_detector: BaseTextDetector | None = None,
        patch_size: tuple[int, int] = (32, 64),
        roi_padding_px: int = 2,
        degrader: RandomDocumentDegrader | None = None,
    ) -> None:
        self._preprocessors = (
            preprocessors
            if preprocessors is not None
            else build_default_dip_preprocessors()
        )
        self._proposal_detector = (
            proposal_detector
            if proposal_detector is not None
            else build_text_proposal_detector()
        )
        self._patch_size = patch_size
        self._roi_padding_px = roi_padding_px
        self._degrader = degrader if degrader is not None else RandomDocumentDegrader()
        self._patch_builder = TextPatchDatasetBuilder()

    def mine_patches(
        self,
        samples: list[DatasetSample],
        label_rule: ProposalLabelRule,
        io_workers: int,
        degraded_copies: int = 0,
        seed: int = 0,
    ) -> ProposalPatches:
        images = [np.empty((0, 1, *self._patch_size), dtype=np.uint8)]
        labels: list[int] = []
        sources: list[str] = []
        mined_from = samples * (1 + degraded_copies)
        degradation_seeds = [None] * len(samples) + [
            f"{seed}:{copy}:{sample.image_path.name}"
            for copy in range(degraded_copies)
            for sample in samples
        ]
        with ThreadPoolExecutor(max_workers=io_workers) as executor:
            mined_samples = executor.map(
                self.mine_sample, mined_from, degradation_seeds
            )
            for sample, degradation_seed, mined in zip(
                mined_from, degradation_seeds, mined_samples, strict=True
            ):
                patch_source = (
                    sample.source
                    if degradation_seed is None
                    else f"{sample.source}-degraded"
                )
                for windows, line_fit in zip(
                    mined.windows, mined.line_fits, strict=True
                ):
                    label = label_rule.label_of(float(line_fit), sample.source)
                    if label is None:
                        continue
                    images.append(windows)
                    labels.extend([label] * len(windows))
                    sources.extend([patch_source] * len(windows))
        return ProposalPatches(
            images=np.concatenate(images),
            labels=np.array(labels, dtype=np.int64),
            sources=np.array(sources, dtype=np.str_),
        )

    def mine_sample(
        self, sample: DatasetSample, degradation_seed: str | None = None
    ) -> MinedProposals:
        image = cv2.imread(str(sample.image_path))
        if image is None:
            return MinedProposals([], [], np.empty((0,), dtype=np.float64))
        if degradation_seed is not None:
            image = self._degrader.degrade(image, random.Random(degradation_seed))
        preprocessed, transform = self._preprocess(image)
        gray = to_grayscale(preprocessed)
        frame_size = (image.shape[1], image.shape[0])
        source_boxes: list[BoundingBox] = []
        windows: list[np.ndarray] = []
        for box in self._proposal_detector.detect(preprocessed):
            box_windows = crop_box_windows(
                gray, box, self._patch_size, self._roi_padding_px
            )
            mapped = map_detections_to_source_frame(
                [RecognizedText(box=box, text="", confidence=1.0)],
                transform,
                frame_size,
            )
            if not box_windows or not mapped:
                continue
            source_boxes.append(mapped[0].box)
            windows.append(
                np.stack(
                    [
                        self._patch_builder.prepare_patch_uint8(
                            window, self._patch_size
                        )
                        for window in box_windows
                    ]
                )
            )
        lines = merge_into_text_lines(annotations_to_ground_truths(sample.annotations))
        line_fits = compute_line_fits(
            stack_box_corners(source_boxes),
            stack_box_corners([line.box for line in lines]),
        )
        return MinedProposals(source_boxes, windows, line_fits)

    def _preprocess(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        current = image
        transform: np.ndarray | None = None
        for step in self._preprocessors:
            current, step_transform = step.process_with_transform(current)
            transform = compose_transforms(transform, step_transform)
        return current, transform


def save_history_csv(history: list[EpochMetrics], output_path: Path) -> Path:
    csv_path = Path(output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
                "val_f1",
                "learning_rate",
            ]
        )
        for item in history:
            writer.writerow(
                [
                    item.epoch,
                    f"{item.train_loss:.6f}",
                    f"{item.train_accuracy:.6f}",
                    f"{item.val_loss:.6f}",
                    f"{item.val_accuracy:.6f}",
                    f"{item.val_f1:.6f}",
                    f"{item.learning_rate:.6f}",
                ]
            )
    return csv_path


def plot_training_history(history: list[EpochMetrics], output_path: Path) -> Path:
    if not history:
        raise ValueError("Cannot plot empty training history")
    plt = _load_pyplot()
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = [item.epoch for item in history]
    train_losses = [item.train_loss for item in history]
    val_losses = [item.val_loss for item in history]
    train_accs = [item.train_accuracy for item in history]
    val_accs = [item.val_accuracy for item in history]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    axes[0].plot(epochs, train_losses, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_losses, marker="s", label="Val Loss")
    axes[0].set_title("TextRegionCNN Cross-Entropy Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    axes[0].legend()

    axes[1].plot(epochs, train_accs, marker="o", label="Train Accuracy")
    axes[1].plot(epochs, val_accs, marker="s", label="Val Accuracy")
    axes[1].set_title("TextRegionCNN Classification Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, linestyle="--", alpha=0.4)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


class TextRegionCNNTrainer:
    def __init__(
        self,
        config: TrainingConfig | None = None,
        model: TextRegionCNN | None = None,
        patch_builder: TextPatchDatasetBuilder | None = None,
        proposal_miner: ProposalPatchMiner | None = None,
    ) -> None:
        self._config = config if config is not None else TrainingConfig()
        self._model = model
        self._patch_builder = (
            patch_builder if patch_builder is not None else TextPatchDatasetBuilder()
        )
        self._proposal_miner = (
            proposal_miner
            if proposal_miner is not None
            else ProposalPatchMiner(
                patch_size=self._config.patch_size,
                roi_padding_px=self._config.roi_padding_px,
            )
        )

    def train(
        self,
        train_samples: list[DatasetSample],
        val_samples: list[DatasetSample],
        output_dir: Path,
    ) -> TrainingSummary:
        torch, nn, loader_cls = _require_torch()
        torch.manual_seed(self._config.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self._config.seed)

        device_name = (
            "cuda"
            if self._config.device == "auto" and torch.cuda.is_available()
            else ("cpu" if self._config.device == "auto" else self._config.device)
        )
        device = torch.device(device_name)

        print(
            f"[train] Extracting patches from {len(train_samples)} images "
            f"(shard_size={self._config.patch_shard_size})...",
            flush=True,
        )
        train_images, train_labels = (
            self._patch_builder.extract_uint8_patches_divide_and_conquer(
                samples=train_samples,
                patch_size=self._config.patch_size,
                roi_padding_px=self._config.roi_padding_px,
                negatives_per_image=self._config.negatives_per_image,
                hard_negatives_per_image=self._config.hard_negatives_per_image,
                max_negative_overlap=self._config.max_negative_overlap,
                max_patches_per_source=self._config.max_patches_per_source,
                shard_size=self._config.patch_shard_size,
                seed=self._config.seed,
                augment_positives=self._config.offline_augment_positives,
                skip_unreadable=True,
                io_workers=self._config.io_workers,
                progress_interval=5000,
                progress_label="train",
                adaptive_negatives=self._config.adaptive_negatives,
            )
        )
        if len(train_labels) == 0:
            raise ValueError("No training patches extracted from train_samples")

        val_cap = (
            max(1, self._config.max_patches_per_source // 5)
            if self._config.max_patches_per_source is not None
            else None
        )
        print(
            f"[val] Extracting patches from {len(val_samples)} images "
            f"(shard_size={self._config.patch_shard_size})...",
            flush=True,
        )
        val_images, val_labels = (
            self._patch_builder.extract_uint8_patches_divide_and_conquer(
                samples=val_samples,
                patch_size=self._config.patch_size,
                roi_padding_px=self._config.roi_padding_px,
                negatives_per_image=self._config.negatives_per_image,
                hard_negatives_per_image=self._config.hard_negatives_per_image,
                max_negative_overlap=self._config.max_negative_overlap,
                max_patches_per_source=val_cap,
                shard_size=self._config.patch_shard_size,
                seed=self._config.seed + 1,
                augment_positives=False,
                skip_unreadable=True,
                io_workers=self._config.io_workers,
                progress_interval=5000,
                progress_label="val",
                adaptive_negatives=self._config.adaptive_negatives,
            )
        )

        train_proposals = self._mine_proposals(
            train_samples,
            "train",
            degraded_copies=self._config.proposal_degraded_copies,
        )
        val_proposals = self._mine_proposals(val_samples, "val")
        if train_proposals is not None:
            train_images = np.concatenate((train_images, train_proposals.images))
            train_labels = np.concatenate((train_labels, train_proposals.labels))
        if val_proposals is not None:
            val_images = np.concatenate((val_images, val_proposals.images))
            val_labels = np.concatenate((val_labels, val_proposals.labels))

        train_loader = self._build_uint8_loader(
            images_u8=train_images,
            labels=train_labels,
            batch_size=self._config.batch_size,
            shuffle=True,
            device=device,
            num_workers=self._config.num_workers,
            torch_mod=torch,
            loader_cls=loader_cls,
            augment=self._config.augment_train,
            seed=self._config.seed,
        )
        val_loader = (
            self._build_uint8_loader(
                images_u8=val_images,
                labels=val_labels,
                batch_size=self._config.batch_size,
                shuffle=False,
                device=device,
                num_workers=self._config.num_workers,
                torch_mod=torch,
                loader_cls=loader_cls,
                augment=False,
                seed=self._config.seed + 1,
            )
            if len(val_labels) > 0
            else None
        )

        base_model = (
            self._model
            if self._model is not None
            else TextRegionCNN(
                input_size=self._config.patch_size,
                dropout=self._config.dropout,
            )
        )
        base_model.to(device)
        train_model: Any = base_model
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            train_model = nn.DataParallel(base_model)

        class_weights_tensor = self._compute_class_weights_tensor(
            train_labels=train_labels,
            device=device,
            torch_mod=torch,
        )
        criterion = nn.CrossEntropyLoss(
            weight=class_weights_tensor,
            label_smoothing=self._config.label_smoothing,
        )
        optimizer = torch.optim.Adam(
            base_model.parameters(),
            lr=self._config.learning_rate,
            weight_decay=self._config.weight_decay,
        )
        scheduler = (
            torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                mode="min",
                factor=self._config.lr_scheduler_factor,
                patience=self._config.lr_scheduler_patience,
            )
            if self._config.lr_scheduler_patience > 0
            else None
        )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "best_text_cnn.pth"

        gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
        print(
            f"Starting epoch loop on {device} (gpus={gpu_count}, "
            f"train_batches={len(train_loader)}, "
            f"num_workers={self._config.num_workers}, "
            f"checkpoint_metric={self._config.checkpoint_metric})",
            flush=True,
        )

        history: list[EpochMetrics] = []
        best_val_loss = float("inf")
        saved_best_loss = float("inf")
        saved_best_acc = -1.0
        epochs_without_improvement = 0

        for epoch in range(1, self._config.epochs + 1):
            metrics = self._train_and_validate_epoch(
                epoch=epoch,
                model=train_model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=optimizer,
                device=device,
                torch_mod=torch,
            )
            val_loss, val_acc = metrics.val_loss, metrics.val_accuracy
            if scheduler is not None:
                scheduler.step(val_loss)
            history.append(metrics)

            should_save = (
                val_loss < saved_best_loss - 1e-6
                if self._config.checkpoint_metric == "val_loss"
                else val_acc >= saved_best_acc
            )
            if should_save or epoch == 1:
                saved_best_loss = min(saved_best_loss, val_loss)
                saved_best_acc = max(saved_best_acc, val_acc)
                best_metrics = metrics
                self._save_checkpoint(base_model, metrics, weights_path, torch)

            if val_loss < best_val_loss - 1e-6:
                best_val_loss = val_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
                if (
                    self._config.early_stopping_patience > 0
                    and epochs_without_improvement
                    >= self._config.early_stopping_patience
                ):
                    print(
                        f"[train] Early stopping at epoch {epoch} "
                        f"(best_val_loss={best_val_loss:.4f}, "
                        f"best_epoch={best_metrics.epoch})",
                        flush=True,
                    )
                    break

        if (
            self._config.document_epochs > 0
            and train_proposals is not None
            and len(train_proposals.labels) > 0
        ):
            checkpoint = torch.load(
                weights_path, map_location=device, weights_only=True
            )
            base_model.load_state_dict(checkpoint["model_state_dict"])
            history.extend(
                self._fine_tune_on_documents(
                    model=train_model,
                    proposals=train_proposals,
                    val_loader=val_loader,
                    first_epoch=len(history) + 1,
                    device=device,
                )
            )
            best_metrics = history[-1]
            self._save_checkpoint(base_model, best_metrics, weights_path, torch)

        history_csv_path = save_history_csv(history, out_dir / "history.csv")
        plot_path = plot_training_history(history, out_dir / "training_curves.png")
        return TrainingSummary(
            best_epoch=best_metrics.epoch,
            best_val_accuracy=best_metrics.val_accuracy,
            weights_path=weights_path,
            history_csv_path=history_csv_path,
            plot_path=plot_path,
            history=history,
            best_val_loss=best_metrics.val_loss,
            best_val_f1=best_metrics.val_f1,
        )

    def _fine_tune_on_documents(
        self,
        model: Any,
        proposals: ProposalPatches,
        val_loader: Any | None,
        first_epoch: int,
        device: Any,
    ) -> list[EpochMetrics]:
        torch, nn, loader_cls = _require_torch()
        sampling_weights = compute_balanced_sampling_weights(
            proposals.labels, proposals.sources
        )
        loader = self._build_uint8_loader(
            images_u8=proposals.images,
            labels=proposals.labels,
            batch_size=self._config.batch_size,
            shuffle=False,
            device=device,
            num_workers=self._config.num_workers,
            torch_mod=torch,
            loader_cls=loader_cls,
            augment=self._config.augment_train,
            seed=self._config.seed,
            sampler=torch.utils.data.WeightedRandomSampler(
                torch.from_numpy(sampling_weights), num_samples=len(sampling_weights)
            ),
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self._config.document_learning_rate,
            weight_decay=self._config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self._config.document_epochs
        )
        print(
            f"[documents] Fine-tuning on {len(proposals.labels)} proposal patches "
            f"for {self._config.document_epochs} epochs",
            flush=True,
        )
        history: list[EpochMetrics] = []
        for epoch in range(first_epoch, first_epoch + self._config.document_epochs):
            history.append(
                self._train_and_validate_epoch(
                    epoch=epoch,
                    model=model,
                    train_loader=loader,
                    val_loader=val_loader,
                    criterion=nn.CrossEntropyLoss(
                        label_smoothing=self._config.label_smoothing
                    ),
                    optimizer=optimizer,
                    device=device,
                    torch_mod=torch,
                )
            )
            scheduler.step()
        return history

    def _train_and_validate_epoch(
        self,
        epoch: int,
        model: Any,
        train_loader: Any,
        val_loader: Any | None,
        criterion: Any,
        optimizer: Any,
        device: Any,
        torch_mod: Any,
    ) -> EpochMetrics:
        learning_rate = float(optimizer.param_groups[0]["lr"])
        train_loss, train_acc, _, _, _ = self._run_epoch(
            model, train_loader, criterion, optimizer, device, torch_mod
        )
        val_loss, val_acc, val_f1 = train_loss, train_acc, 0.0
        if val_loader is not None:
            val_loss, val_acc, _, _, val_f1 = self._run_epoch(
                model, val_loader, criterion, None, device, torch_mod
            )
        total_epochs = self._config.epochs + self._config.document_epochs
        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} | "
            f"lr={learning_rate:.6f} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}",
            flush=True,
        )
        return EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            train_accuracy=train_acc,
            val_loss=val_loss,
            val_accuracy=val_acc,
            val_f1=val_f1,
            learning_rate=learning_rate,
        )

    def _save_checkpoint(
        self, model: Any, metrics: EpochMetrics, weights_path: Path, torch_mod: Any
    ) -> None:
        torch_mod.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": metrics.epoch,
                "val_accuracy": metrics.val_accuracy,
                "val_loss": metrics.val_loss,
                "val_f1": metrics.val_f1,
                "patch_size": list(self._config.patch_size),
            },
            weights_path,
        )

    def evaluate_patches(
        self,
        samples: list[DatasetSample],
        weights_path: Path,
        progress_label: str = "test",
    ) -> PatchEvaluationMetrics:
        torch, nn, loader_cls = _require_torch()
        device_name = (
            "cuda"
            if self._config.device == "auto" and torch.cuda.is_available()
            else ("cpu" if self._config.device == "auto" else self._config.device)
        )
        device = torch.device(device_name)

        test_images, test_labels = (
            self._patch_builder.extract_uint8_patches_divide_and_conquer(
                samples=samples,
                patch_size=self._config.patch_size,
                roi_padding_px=self._config.roi_padding_px,
                negatives_per_image=self._config.negatives_per_image,
                hard_negatives_per_image=self._config.hard_negatives_per_image,
                max_negative_overlap=self._config.max_negative_overlap,
                max_patches_per_source=self._config.max_patches_per_source,
                shard_size=self._config.patch_shard_size,
                seed=self._config.seed + 2,
                augment_positives=False,
                skip_unreadable=True,
                io_workers=self._config.io_workers,
                progress_interval=5000,
                progress_label=progress_label,
                adaptive_negatives=self._config.adaptive_negatives,
            )
        )
        if len(test_labels) == 0:
            raise ValueError("No evaluation patches extracted from test samples")

        eval_model = (
            self._model
            if self._model is not None
            else TextRegionCNN(
                input_size=self._config.patch_size,
                dropout=self._config.dropout,
            )
        )
        checkpoint = torch.load(
            Path(weights_path), map_location=device, weights_only=True
        )
        state_dict = (
            checkpoint["model_state_dict"]
            if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
            else checkpoint
        )
        eval_model.load_state_dict(state_dict)
        eval_model.to(device)
        eval_model.eval()

        eval_loader = self._build_uint8_loader(
            images_u8=test_images,
            labels=test_labels,
            batch_size=self._config.batch_size,
            shuffle=False,
            device=device,
            num_workers=self._config.num_workers,
            torch_mod=torch,
            loader_cls=loader_cls,
            augment=False,
            seed=self._config.seed + 2,
        )
        criterion = nn.CrossEntropyLoss()
        loss, accuracy, precision, recall, f1_score = self._run_epoch(
            eval_model, eval_loader, criterion, None, device, torch
        )
        pos_count = int((test_labels == 1).sum())
        neg_count = int((test_labels == 0).sum())
        return PatchEvaluationMetrics(
            loss=loss,
            accuracy=accuracy,
            precision=precision,
            recall=recall,
            f1_score=f1_score,
            total_patches=int(len(test_labels)),
            positive_patches=pos_count,
            negative_patches=neg_count,
        )

    def _mine_proposals(
        self, samples: list[DatasetSample], split: str, degraded_copies: int = 0
    ) -> ProposalPatches | None:
        selected = [
            sample
            for sample in samples
            if sample.source in self._config.proposal_sources
        ]
        if not selected:
            return None
        proposals = self._proposal_miner.mine_patches(
            selected,
            self._config.proposal_label_rule,
            self._config.io_workers,
            degraded_copies=degraded_copies,
            seed=self._config.seed,
        )
        positive_count = int(proposals.labels.sum())
        print(
            f"[{split}-proposals] {len(proposals.labels)} patches "
            f"(pos={positive_count}, neg={len(proposals.labels) - positive_count}) "
            f"from {len(selected)} images",
            flush=True,
        )
        return proposals

    def _compute_class_weights_tensor(
        self,
        train_labels: np.ndarray,
        device: Any,
        torch_mod: Any,
    ) -> Any:
        if not self._config.use_class_weights:
            return None
        n_neg = max(1, int((train_labels == 0).sum()))
        n_pos = max(1, int((train_labels == 1).sum()))
        total = float(n_neg + n_pos)
        min_w = 1.0 / self._config.max_class_weight
        w_neg = min(self._config.max_class_weight, max(min_w, total / (2.0 * n_neg)))
        w_pos = min(self._config.max_class_weight, max(min_w, total / (2.0 * n_pos)))
        return torch_mod.tensor([w_neg, w_pos], dtype=torch_mod.float32, device=device)

    def _build_uint8_loader(
        self,
        images_u8: np.ndarray,
        labels: np.ndarray,
        batch_size: int,
        shuffle: bool,
        device: Any,
        num_workers: int,
        torch_mod: Any,
        loader_cls: Any,
        augment: bool = False,
        seed: int = 42,
        sampler: Any | None = None,
    ) -> Any:
        tensor_x = torch_mod.from_numpy(images_u8)
        tensor_y = torch_mod.from_numpy(labels)
        return loader_cls(
            Uint8PatchDataset(
                tensor_x,
                tensor_y,
                augment=augment,
                seed=seed,
                torch_mod=torch_mod,
            ),
            batch_size=batch_size,
            shuffle=shuffle,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=(device.type == "cuda"),
        )

    def _run_epoch(
        self,
        model: Any,
        loader: Any,
        criterion: Any,
        optimizer: Any | None,
        device: Any,
        torch_mod: Any,
    ) -> tuple[float, float, float, float, float]:
        is_training = optimizer is not None
        model.train(is_training)
        total_loss = 0.0
        correct = 0
        total = 0
        tp = 0
        fp = 0
        fn = 0

        context = torch_mod.enable_grad() if is_training else torch_mod.no_grad()
        with context:
            for inputs, targets in loader:
                inputs = inputs.to(device)
                targets = targets.to(device)
                if is_training:
                    optimizer.zero_grad()
                logits = model(inputs)
                loss = criterion(logits, targets)
                if is_training:
                    loss.backward()
                    optimizer.step()

                batch_count = int(targets.size(0))
                total_loss += float(loss.item()) * batch_count
                preds = torch_mod.argmax(logits, dim=1)
                correct += int((preds == targets).sum().item())
                tp += int(((preds == 1) & (targets == 1)).sum().item())
                fp += int(((preds == 1) & (targets == 0)).sum().item())
                fn += int(((preds == 0) & (targets == 1)).sum().item())
                total += batch_count

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = (
            2.0 * precision * recall / (precision + recall)
            if (precision + recall) > 0.0
            else 0.0
        )
        return total_loss / total, correct / total, precision, recall, f1_score


def load_dataset_splits_from_config(
    config: dict[str, Any],
) -> tuple[list[DatasetSample], list[DatasetSample], list[DatasetSample]]:
    return ICDAR2015DatasetLoader().load_splits_from_config(config)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train TextRegionCNN on ICDAR2015 + SROIE2019 + FUNSD patches"
    )
    parser.add_argument(
        "--base-config", type=Path, default=Path("configs/default.yaml")
    )
    parser.add_argument(
        "--override-config", type=Path, default=Path("configs/kaggle.yaml")
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cli_overrides: dict[str, Any] = {"training": {}}
    if args.epochs is not None:
        cli_overrides["training"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cli_overrides["training"]["batch_size"] = args.batch_size
    if args.learning_rate is not None:
        cli_overrides["training"]["learning_rate"] = args.learning_rate
    if args.device is not None:
        cli_overrides["training"]["device"] = args.device

    override_cfg = args.override_config if args.override_config.is_file() else None
    config = load_merged_config(
        base_config_path=args.base_config,
        override_config_path=override_cfg,
        overrides=cli_overrides if cli_overrides["training"] else None,
    )
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path(config.get("paths", {}).get("output_dir", "outputs"))
    )

    train_samples, val_samples, test_samples = load_dataset_splits_from_config(config)
    source_summary = ICDAR2015DatasetLoader().summarize(
        train_samples + val_samples + test_samples
    )
    print(
        f"Loaded splits: train={len(train_samples)}, "
        f"val={len(val_samples)}, test={len(test_samples)} | "
        f"sources={source_summary.source_counts}",
        flush=True,
    )
    trainer = TextRegionCNNTrainer(config=TrainingConfig.from_config_dict(config))
    summary = trainer.train(
        train_samples=train_samples,
        val_samples=val_samples,
        output_dir=output_dir,
    )
    print(
        f"Training complete: best_epoch={summary.best_epoch}, "
        f"best_val_loss={summary.best_val_loss:.4f}, "
        f"best_val_accuracy={summary.best_val_accuracy:.4f}, "
        f"best_val_f1={summary.best_val_f1:.4f}, "
        f"weights={summary.weights_path}"
    )
    if test_samples:
        test_metrics = trainer.evaluate_patches(
            samples=test_samples,
            weights_path=summary.weights_path,
            progress_label="test",
        )
        test_metrics_path = output_dir / "test_metrics.json"
        test_metrics_path.write_text(
            json.dumps(
                {
                    "loss": test_metrics.loss,
                    "accuracy": test_metrics.accuracy,
                    "precision": test_metrics.precision,
                    "recall": test_metrics.recall,
                    "f1_score": test_metrics.f1_score,
                    "total_patches": test_metrics.total_patches,
                    "positive_patches": test_metrics.positive_patches,
                    "negative_patches": test_metrics.negative_patches,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(
            f"[test] Patches={test_metrics.total_patches} "
            f"(pos={test_metrics.positive_patches}, "
            f"neg={test_metrics.negative_patches}) | "
            f"loss={test_metrics.loss:.4f} acc={test_metrics.accuracy:.4f} "
            f"precision={test_metrics.precision:.4f} "
            f"recall={test_metrics.recall:.4f} f1={test_metrics.f1_score:.4f}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
