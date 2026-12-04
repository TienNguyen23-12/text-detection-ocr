import argparse
import csv
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.core.image_utils import crop_bounding_box, to_grayscale, validate_image
from src.core.models import BoundingBox
from src.detection.text_region_cnn import TextRegionCNN
from src.evaluation.dataset import DatasetSample, ICDAR2015DatasetLoader
from src.pipeline.config_loader import load_merged_config
from src.preprocessing.augmentation import DocumentAugmentor


def _require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch
        from torch import nn
        from torch.utils.data import DataLoader
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyTorch is required for training TextRegionCNN") from exc
    return torch, nn, DataLoader


class Uint8PatchDataset:
    def __init__(self, images_tensor: Any, labels_tensor: Any) -> None:
        self._images = images_tensor
        self._labels = labels_tensor

    def __len__(self) -> int:
        return int(self._labels.size(0))

    def __getitem__(self, index: int) -> tuple[Any, Any]:
        return self._images[index].float().div_(255.0), self._labels[index]


def _load_pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def compute_box_iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    inter_x_min = max(box_a.x_min, box_b.x_min)
    inter_y_min = max(box_a.y_min, box_b.y_min)
    inter_x_max = min(box_a.x_max, box_b.x_max)
    inter_y_max = min(box_a.y_max, box_b.y_max)
    inter_width = max(0, inter_x_max - inter_x_min)
    inter_height = max(0, inter_y_max - inter_y_min)
    intersection = inter_width * inter_height
    if intersection == 0:
        return 0.0
    union = box_a.area + box_b.area - intersection
    if union <= 0:
        return 0.0
    return float(intersection / union)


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


@dataclass(frozen=True)
class TrainingSummary:
    best_epoch: int
    best_val_accuracy: float
    weights_path: Path
    history_csv_path: Path
    plot_path: Path
    history: list[EpochMetrics]


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 30
    batch_size: int = 32
    learning_rate: float = 0.001
    weight_decay: float = 1e-4
    early_stopping_patience: int = 0
    patch_size: tuple[int, int] = (32, 64)
    roi_padding_px: int = 2
    negatives_per_image: int = 5
    hard_negatives_per_image: int = 0
    max_negative_iou: float = 0.1
    max_patches_per_source: int | None = None
    patch_shard_size: int = 2000
    num_workers: int = 0
    io_workers: int = 8
    seed: int = 42
    device: str = "auto"
    augment_train: bool = True

    def __post_init__(self) -> None:
        if self.epochs <= 0:
            raise ValueError("epochs must be > 0")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be > 0")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be > 0")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be >= 0")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be >= 0")
        if self.negatives_per_image < 0:
            raise ValueError("negatives_per_image must be >= 0")
        if self.hard_negatives_per_image < 0:
            raise ValueError("hard_negatives_per_image must be >= 0")
        if not 0.0 <= self.max_negative_iou <= 1.0:
            raise ValueError("max_negative_iou must be in [0.0, 1.0]")
        if self.max_patches_per_source is not None and self.max_patches_per_source <= 0:
            raise ValueError("max_patches_per_source must be > 0")
        if self.patch_shard_size <= 0:
            raise ValueError("patch_shard_size must be > 0")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.io_workers <= 0:
            raise ValueError("io_workers must be > 0")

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
            weight_decay=float(training_cfg.get("weight_decay", 1e-4)),
            early_stopping_patience=int(training_cfg.get("early_stopping_patience", 0)),
            patch_size=patch_size,
            roi_padding_px=int(training_cfg.get("roi_padding_px", 2)),
            negatives_per_image=int(training_cfg.get("negatives_per_image", 5)),
            hard_negatives_per_image=int(
                training_cfg.get("hard_negatives_per_image", 0)
            ),
            max_negative_iou=float(training_cfg.get("max_negative_iou", 0.1)),
            max_patches_per_source=max_patches,
            patch_shard_size=int(training_cfg.get("patch_shard_size", 2000)),
            num_workers=int(training_cfg.get("num_workers", 0)),
            io_workers=int(training_cfg.get("io_workers", 8)),
            seed=int(dataset_cfg.get("seed", 42)),
            device=str(training_cfg.get("device", "auto")),
            augment_train=bool(training_cfg.get("augment_train", True)),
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
        max_negative_iou: float = 0.1,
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
            max_negative_iou=max_negative_iou,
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
        max_negative_iou: float = 0.1,
        seed: int = 42,
        augment_positives: bool = False,
        hard_negatives_per_image: int = 0,
        max_patches_per_source: int | None = None,
        shard_size: int = 2000,
        skip_unreadable: bool = True,
        io_workers: int = 8,
        progress_interval: int = 5000,
        progress_label: str | None = None,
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
                max_negative_iou=max_negative_iou,
                seed=seed,
                augment_positives=augment_positives,
                hard_negatives_per_image=hard_negatives_per_image,
                max_patches_per_source=max_patches_per_source,
                skip_unreadable=skip_unreadable,
                io_workers=io_workers,
                progress_interval=progress_interval,
                progress_label=progress_label,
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
                max_negative_iou=max_negative_iou,
                seed=seed + idx,
                augment_positives=augment_positives,
                hard_negatives_per_image=hard_negatives_per_image,
                max_patches_per_source=max_patches_per_source,
                source_patch_caps=shard_caps,
                skip_unreadable=skip_unreadable,
                io_workers=io_workers,
                progress_interval=shard_progress_interval,
                progress_label=shard_label,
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
        max_negative_iou: float = 0.1,
        seed: int = 42,
        augment_positives: bool = False,
        hard_negatives_per_image: int = 0,
        max_patches_per_source: int | None = None,
        skip_unreadable: bool = True,
        io_workers: int = 8,
        progress_interval: int = 5000,
        progress_label: str | None = None,
        source_patch_caps: dict[str, int] | None = None,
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
                        max_negative_iou=max_negative_iou,
                        augment_positives=augment_positives,
                        remaining_for_source=remaining_for_source,
                        rng=rng,
                        patch_images=patch_images,
                        patch_labels=patch_labels,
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
        max_negative_iou: float,
        augment_positives: bool,
        remaining_for_source: int | None,
        rng: random.Random,
        patch_images: list[np.ndarray],
        patch_labels: list[int],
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

        negative_boxes = self._sample_negative_boxes(
            image_shape=gray.shape[:2],
            gt_boxes=gt_boxes,
            count=negatives_per_image,
            max_iou=max_negative_iou,
            rng=rng,
        )
        if hard_negatives_per_image > 0:
            negative_boxes.extend(
                self._sample_hard_negative_boxes(
                    gray=gray,
                    gt_boxes=gt_boxes,
                    count=hard_negatives_per_image,
                    max_iou=max_negative_iou,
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

    def _augment_positive_roi(self, roi: np.ndarray, rng: random.Random) -> np.ndarray:
        alpha = rng.uniform(0.85, 1.15)
        beta = rng.uniform(-12.0, 12.0)
        return self._augmentor.adjust_brightness_contrast(roi, alpha=alpha, beta=beta)

    def _sample_hard_negative_boxes(
        self,
        gray: np.ndarray,
        gt_boxes: list[BoundingBox],
        count: int,
        max_iou: float,
        rng: random.Random,
    ) -> list[BoundingBox]:
        if count <= 0:
            return []
        candidates = self._sample_negative_boxes(
            image_shape=gray.shape[:2],
            gt_boxes=gt_boxes,
            count=count * 10,
            max_iou=max_iou,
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
        max_iou: float,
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
            if all(
                compute_box_iou(candidate, gt_box) <= max_iou for gt_box in gt_boxes
            ):
                selected.append(candidate)
        return selected


def save_history_csv(history: list[EpochMetrics], output_path: Path) -> Path:
    csv_path = Path(output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"]
        )
        for item in history:
            writer.writerow(
                [
                    item.epoch,
                    f"{item.train_loss:.6f}",
                    f"{item.train_accuracy:.6f}",
                    f"{item.val_loss:.6f}",
                    f"{item.val_accuracy:.6f}",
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
    ) -> None:
        self._config = config if config is not None else TrainingConfig()
        self._model = model
        self._patch_builder = (
            patch_builder if patch_builder is not None else TextPatchDatasetBuilder()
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
                max_negative_iou=self._config.max_negative_iou,
                max_patches_per_source=self._config.max_patches_per_source,
                shard_size=self._config.patch_shard_size,
                seed=self._config.seed,
                augment_positives=self._config.augment_train,
                skip_unreadable=True,
                io_workers=self._config.io_workers,
                progress_interval=5000,
                progress_label="train",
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
                max_negative_iou=self._config.max_negative_iou,
                max_patches_per_source=val_cap,
                shard_size=self._config.patch_shard_size,
                seed=self._config.seed + 1,
                augment_positives=False,
                skip_unreadable=True,
                io_workers=self._config.io_workers,
                progress_interval=5000,
                progress_label="val",
            )
        )

        train_loader = self._build_uint8_loader(
            images_u8=train_images,
            labels=train_labels,
            batch_size=self._config.batch_size,
            shuffle=True,
            device=device,
            num_workers=self._config.num_workers,
            torch_mod=torch,
            loader_cls=loader_cls,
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
            )
            if len(val_labels) > 0
            else None
        )

        base_model = (
            self._model
            if self._model is not None
            else TextRegionCNN(input_size=self._config.patch_size)
        )
        base_model.to(device)
        train_model: Any = base_model
        if device.type == "cuda" and torch.cuda.device_count() > 1:
            train_model = nn.DataParallel(base_model)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            base_model.parameters(),
            lr=self._config.learning_rate,
            weight_decay=self._config.weight_decay,
        )

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "best_text_cnn.pth"

        gpu_count = torch.cuda.device_count() if device.type == "cuda" else 0
        print(
            f"Starting epoch loop on {device} (gpus={gpu_count}, "
            f"train_batches={len(train_loader)}, "
            f"num_workers={self._config.num_workers})",
            flush=True,
        )

        history: list[EpochMetrics] = []
        best_val_acc = -1.0
        best_val_loss = float("inf")
        epochs_without_improvement = 0
        best_epoch = 0

        for epoch in range(1, self._config.epochs + 1):
            train_loss, train_acc = self._run_epoch(
                train_model, train_loader, criterion, optimizer, device, torch
            )
            if val_loader is not None:
                val_loss, val_acc = self._run_epoch(
                    train_model, val_loader, criterion, None, device, torch
                )
            else:
                val_loss, val_acc = train_loss, train_acc

            history.append(
                EpochMetrics(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_accuracy=train_acc,
                    val_loss=val_loss,
                    val_accuracy=val_acc,
                )
            )
            print(
                f"Epoch {epoch:02d}/{self._config.epochs:02d} | "
                f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}",
                flush=True,
            )
            if val_acc >= best_val_acc:
                best_val_acc = val_acc
                best_epoch = epoch
                torch.save(
                    {
                        "model_state_dict": base_model.state_dict(),
                        "epoch": epoch,
                        "val_accuracy": val_acc,
                        "val_loss": val_loss,
                        "patch_size": list(self._config.patch_size),
                    },
                    weights_path,
                )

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
                    break

        history_csv_path = save_history_csv(history, out_dir / "history.csv")
        plot_path = plot_training_history(history, out_dir / "training_curves.png")
        return TrainingSummary(
            best_epoch=best_epoch,
            best_val_accuracy=best_val_acc,
            weights_path=weights_path,
            history_csv_path=history_csv_path,
            plot_path=plot_path,
            history=history,
        )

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
    ) -> Any:
        tensor_x = torch_mod.from_numpy(images_u8)
        tensor_y = torch_mod.from_numpy(labels)
        return loader_cls(
            Uint8PatchDataset(tensor_x, tensor_y),
            batch_size=batch_size,
            shuffle=shuffle,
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
    ) -> tuple[float, float]:
        is_training = optimizer is not None
        model.train(is_training)
        total_loss = 0.0
        correct = 0
        total = 0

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
                total += batch_count

        return total_loss / total, correct / total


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
        f"best_val_accuracy={summary.best_val_accuracy:.4f}, "
        f"weights={summary.weights_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
