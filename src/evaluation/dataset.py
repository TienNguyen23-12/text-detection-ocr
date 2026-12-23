import csv
import json
import os
import random
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar

from PIL import Image

from src.core.models import BoundingBox, RecognizedText
from src.evaluation.metrics import ILLEGIBLE_TEXT


@dataclass(frozen=True)
class TextAnnotation:
    box: BoundingBox
    transcription: str
    legible: bool


def annotations_to_ground_truths(
    annotations: list[TextAnnotation],
) -> list[RecognizedText]:
    return [
        RecognizedText(
            box=ann.box,
            text=ann.transcription if ann.legible else ILLEGIBLE_TEXT,
            confidence=1.0,
        )
        for ann in annotations
    ]


@dataclass(frozen=True)
class DatasetSample:
    image_path: Path
    gt_path: Path | None
    split: str
    width: int
    height: int
    extension: str
    annotations: list[TextAnnotation]
    source: str = "icdar2015"


@dataclass(frozen=True)
class DatasetSummary:
    total_images: int
    split_counts: dict[str, int]
    format_counts: dict[str, int]
    total_annotations: int
    legible_annotations: int
    illegible_annotations: int
    min_width: int
    max_width: int
    min_height: int
    max_height: int
    source_counts: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class DataCleanConfig:
    shard_size: int = 2000
    min_box_size: int = 2
    drop_empty_annotations: bool = True
    deduplicate: bool = True
    io_workers: int = 8

    def __post_init__(self) -> None:
        if self.shard_size <= 0:
            raise ValueError("shard_size must be > 0")
        if self.min_box_size < 1:
            raise ValueError("min_box_size must be >= 1")
        if self.io_workers <= 0:
            raise ValueError("io_workers must be > 0")

    @classmethod
    def from_config_dict(cls, config: dict[str, Any]) -> "DataCleanConfig":
        dataset_cfg = config.get("dataset", {})
        training_cfg = config.get("training", {})
        return cls(
            shard_size=int(dataset_cfg.get("clean_shard_size", 2000)),
            min_box_size=int(dataset_cfg.get("min_box_size", 2)),
            drop_empty_annotations=bool(
                dataset_cfg.get("drop_empty_annotations", True)
            ),
            deduplicate=bool(dataset_cfg.get("deduplicate", True)),
            io_workers=int(
                dataset_cfg.get("clean_workers", training_cfg.get("io_workers", 8))
            ),
        )


class DatasetCleaner:
    def clean_divide_and_conquer(
        self,
        samples: list[DatasetSample],
        config: DataCleanConfig | None = None,
        progress_label: str | None = None,
    ) -> list[DatasetSample]:
        if not samples:
            return []
        active_cfg = config if config is not None else DataCleanConfig()
        shards = self._divide_shards(samples, active_cfg.shard_size)
        if progress_label is not None:
            print(
                f"[{progress_label}] Divided {len(samples)} samples into "
                f"{len(shards)} shards (shard_size={active_cfg.shard_size})",
                flush=True,
            )
        if len(shards) > 1 and active_cfg.io_workers > 1:
            with ThreadPoolExecutor(max_workers=active_cfg.io_workers) as executor:
                cleaned_shards = list(
                    executor.map(
                        lambda shard: self._clean_shard(shard, active_cfg),
                        shards,
                    )
                )
        else:
            cleaned_shards = [self._clean_shard(shard, active_cfg) for shard in shards]
        merged = self._merge_shard_tree(
            cleaned_shards, deduplicate=active_cfg.deduplicate
        )
        if progress_label is not None:
            dropped = len(samples) - len(merged)
            print(
                f"[{progress_label}] Merged {len(shards)} shards -> "
                f"{len(merged)} clean samples (dropped={dropped})",
                flush=True,
            )
        return merged

    def _divide_shards(
        self,
        samples: list[DatasetSample],
        shard_size: int,
    ) -> list[list[DatasetSample]]:
        if not samples:
            return []
        if len(samples) <= shard_size:
            return [samples]
        mid = len(samples) // 2
        return self._divide_shards(samples[:mid], shard_size) + self._divide_shards(
            samples[mid:], shard_size
        )

    def _clean_shard(
        self,
        shard: list[DatasetSample],
        config: DataCleanConfig,
    ) -> list[DatasetSample]:
        cleaned: list[DatasetSample] = []
        seen_index: dict[tuple[str, str], int] = {}
        for sample in shard:
            cleaned_sample = self._clean_single_sample(sample, config)
            if cleaned_sample is None:
                continue
            if config.deduplicate:
                dedup_key = (
                    cleaned_sample.source,
                    self._normalized_path_key(cleaned_sample.image_path),
                )
                existing_idx = seen_index.get(dedup_key)
                if existing_idx is not None:
                    if len(cleaned_sample.annotations) > len(
                        cleaned[existing_idx].annotations
                    ):
                        cleaned[existing_idx] = cleaned_sample
                    continue
                seen_index[dedup_key] = len(cleaned)
            cleaned.append(cleaned_sample)
        cleaned.sort(key=self._sample_sort_key)
        return cleaned

    def _clean_single_sample(
        self,
        sample: DatasetSample,
        config: DataCleanConfig,
    ) -> DatasetSample | None:
        if sample.width <= 0 or sample.height <= 0:
            return None
        if not sample.image_path.is_file():
            return None
        cleaned_annotations: list[TextAnnotation] = []
        for ann in sample.annotations:
            cleaned_ann = self._clean_annotation(
                ann,
                width=sample.width,
                height=sample.height,
                min_box_size=config.min_box_size,
            )
            if cleaned_ann is not None:
                cleaned_annotations.append(cleaned_ann)
        if config.drop_empty_annotations and not cleaned_annotations:
            return None
        return replace(sample, annotations=cleaned_annotations)

    def _clean_annotation(
        self,
        ann: TextAnnotation,
        width: int,
        height: int,
        min_box_size: int,
    ) -> TextAnnotation | None:
        x_min = max(0, min(width, int(ann.box.x_min)))
        y_min = max(0, min(height, int(ann.box.y_min)))
        x_max = max(0, min(width, int(ann.box.x_max)))
        y_max = max(0, min(height, int(ann.box.y_max)))
        if (x_max - x_min) < min_box_size or (y_max - y_min) < min_box_size:
            return None
        polygon = None
        if ann.box.polygon is not None:
            polygon = tuple(
                (max(0, min(width, int(px))), max(0, min(height, int(py))))
                for px, py in ann.box.polygon
            )
        else:
            polygon = (
                (x_min, y_min),
                (x_max, y_min),
                (x_max, y_max),
                (x_min, y_max),
            )
        return TextAnnotation(
            box=BoundingBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                confidence=ann.box.confidence,
                polygon=polygon,
            ),
            transcription=ann.transcription.strip(),
            legible=ann.legible,
        )

    def _merge_shard_tree(
        self,
        shards: list[list[DatasetSample]],
        deduplicate: bool,
    ) -> list[DatasetSample]:
        if not shards:
            return []
        if len(shards) == 1:
            return shards[0]
        mid = len(shards) // 2
        left = self._merge_shard_tree(shards[:mid], deduplicate=deduplicate)
        right = self._merge_shard_tree(shards[mid:], deduplicate=deduplicate)
        return self._merge_two_sorted_shards(left, right, deduplicate=deduplicate)

    def _merge_two_sorted_shards(
        self,
        left: list[DatasetSample],
        right: list[DatasetSample],
        deduplicate: bool,
    ) -> list[DatasetSample]:
        merged: list[DatasetSample] = []
        seen_index: dict[tuple[str, str], int] = {}
        idx_left = 0
        idx_right = 0
        len_left = len(left)
        len_right = len(right)

        while idx_left < len_left and idx_right < len_right:
            if self._sample_sort_key(left[idx_left]) <= self._sample_sort_key(
                right[idx_right]
            ):
                candidate = left[idx_left]
                idx_left += 1
            else:
                candidate = right[idx_right]
                idx_right += 1
            self._append_merged_candidate(
                merged, seen_index, candidate, deduplicate=deduplicate
            )

        while idx_left < len_left:
            self._append_merged_candidate(
                merged, seen_index, left[idx_left], deduplicate=deduplicate
            )
            idx_left += 1

        while idx_right < len_right:
            self._append_merged_candidate(
                merged, seen_index, right[idx_right], deduplicate=deduplicate
            )
            idx_right += 1

        return merged

    def _append_merged_candidate(
        self,
        merged: list[DatasetSample],
        seen_index: dict[tuple[str, str], int],
        candidate: DatasetSample,
        deduplicate: bool,
    ) -> None:
        if deduplicate:
            dedup_key = (
                candidate.source,
                self._normalized_path_key(candidate.image_path),
            )
            existing_idx = seen_index.get(dedup_key)
            if existing_idx is not None:
                if len(candidate.annotations) > len(merged[existing_idx].annotations):
                    merged[existing_idx] = candidate
                return
            seen_index[dedup_key] = len(merged)
        merged.append(candidate)

    def _normalized_path_key(self, image_path: Path) -> str:
        try:
            return str(image_path.resolve())
        except OSError:
            return str(image_path)

    def _sample_sort_key(self, sample: DatasetSample) -> tuple[str, str, str]:
        return (sample.source, sample.image_path.name, str(sample.image_path))


class ICDAR2015DatasetLoader:
    _IMAGE_EXTENSIONS: ClassVar[frozenset[str]] = frozenset(
        {".jpg", ".jpeg", ".png", ".bmp"}
    )
    _JSON_MANIFEST_CANDIDATES: ClassVar[tuple[tuple[str, str], ...]] = (
        ("TextOCR_0.1_train.json", "textocr"),
        ("TextOCR_0.1_val.json", "textocr"),
        ("cocotext.v2.json", "cocotext"),
        ("COCO_Text.json", "cocotext"),
        ("annotations.json", "textocr"),
    )
    _LAYOUT_CANDIDATES: ClassVar[tuple[tuple[str, str, str], ...]] = (
        (
            "ch4_training_images",
            "ch4_training_localization_transcription_gt",
            "icdar2015",
        ),
        ("ch4_test_images", "Challenge4_Test_Task1_GT", "icdar2015"),
        ("train/images", "train/gt", "icdar2015"),
        ("SROIE2019/train/img", "SROIE2019/train/box", "sroie2019"),
        ("SROIE2019/test/img", "SROIE2019/test/box", "sroie2019"),
        ("train/img", "train/box", "sroie2019"),
        ("test/img", "test/box", "sroie2019"),
        ("img", "box", "sroie2019"),
        ("dataset/training_data/images", "dataset/training_data/annotations", "funsd"),
        ("dataset/testing_data/images", "dataset/testing_data/annotations", "funsd"),
        ("training_data/images", "training_data/annotations", "funsd"),
        ("testing_data/images", "testing_data/annotations", "funsd"),
        ("images/Train", "labels/Train", "totaltext"),
        ("images/train", "labels/train", "totaltext"),
        ("images/Test", "labels/Test", "totaltext"),
        ("images", "labels", "totaltext"),
        ("ctw1500_train_images", "ctw1500_train_labels", "ctw1500"),
        ("ctw1500_test_images", "ctw1500_test_labels", "ctw1500"),
        ("train/text_image", "train/text_label_circum", "ctw1500"),
        ("train/image", "train/json", "cord"),
        ("dev/image", "dev/json", "cord"),
        ("images", "annotations", "funsd"),
        ("images", "gt", "icdar2015"),
        ("data", "data", "cocotext"),
    )
    _WORD_CROP_DIR_CANDIDATES: ClassVar[tuple[tuple[str, str], ...]] = (
        ("SynthText_cropped/croppedimages", "synthtext"),
        ("croppedimages", "synthtext"),
        ("IIIT5K-Word_V3.0/IIIT5K/train", "iiit5k"),
        ("IIIT5K-Word_V3.0/IIIT5K/test", "iiit5k"),
        ("IIIT5K/train", "iiit5k"),
        ("IIIT5K/test", "iiit5k"),
        ("word_crops", "word_crop"),
    )

    def load_from_root(
        self,
        root_dir: Path,
        split: str = "unassigned",
        source: str | None = None,
        dataset_format: str | None = None,
        max_samples: int | None = None,
        seed: int = 42,
    ) -> list[DatasetSample]:
        root = Path(root_dir)
        if not root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {root}")

        if dataset_format == "word_crop":
            resolved_source = "word_crop" if source is None else source
            return self._load_word_crop_dir(
                root=root,
                split=split,
                source=resolved_source,
                max_samples=max_samples,
                seed=seed,
            )

        for manifest_name, detected_source in self._JSON_MANIFEST_CANDIDATES:
            manifest_path = root / manifest_name
            if manifest_path.is_file():
                resolved_source = detected_source if source is None else source
                return self._load_json_manifest(
                    root=root,
                    manifest_path=manifest_path,
                    split=split,
                    source=resolved_source,
                    max_samples=max_samples,
                    seed=seed,
                )

        for img_rel, gt_rel, detected_source in self._LAYOUT_CANDIDATES:
            images_dir = root / img_rel
            gt_dir = root / gt_rel
            if images_dir.is_dir() and gt_dir.is_dir():
                if images_dir == gt_dir and not self._has_paired_text_annotations(
                    images_dir
                ):
                    continue
                resolved_source = detected_source if source is None else source
                return self.load(
                    images_dir=images_dir,
                    gt_dir=gt_dir,
                    split=split,
                    source=resolved_source,
                    max_samples=max_samples,
                    seed=seed,
                )

        for crop_rel, detected_source in self._WORD_CROP_DIR_CANDIDATES:
            crop_dir = root / crop_rel
            if crop_dir.is_dir():
                resolved_source = detected_source if source is None else source
                return self._load_word_crop_dir(
                    root=crop_dir,
                    split=split,
                    source=resolved_source,
                    max_samples=max_samples,
                    seed=seed,
                )

        if self._has_paired_text_annotations(root):
            resolved_source = "cocotext" if source is None else source
            return self.load(
                images_dir=root,
                gt_dir=root,
                split=split,
                source=resolved_source,
                max_samples=max_samples,
                seed=seed,
            )

        raise FileNotFoundError(
            f"Could not detect supported dataset image/gt layout under: {root}"
        )

    def load_multiple(
        self,
        sources: list[tuple[str, Path]],
        split: str = "unassigned",
        max_samples_by_source: dict[str, int] | None = None,
        format_by_source: dict[str, str] | None = None,
        seed: int = 42,
        progress_label: str | None = None,
    ) -> list[DatasetSample]:
        combined: list[DatasetSample] = []
        for idx, (source_name, root_dir) in enumerate(sources):
            max_samples = (
                max_samples_by_source.get(source_name)
                if max_samples_by_source is not None
                else None
            )
            dataset_format = (
                format_by_source.get(source_name)
                if format_by_source is not None
                else None
            )
            loaded = self.load_from_root(
                root_dir=root_dir,
                split=split,
                source=source_name,
                dataset_format=dataset_format,
                max_samples=max_samples,
                seed=seed + idx,
            )
            combined.extend(loaded)
            if progress_label is not None:
                print(
                    f"[{progress_label}] Loaded {source_name}: "
                    f"{len(loaded)} samples (total={len(combined)})",
                    flush=True,
                )
        return combined

    def load(
        self,
        images_dir: Path,
        gt_dir: Path | None = None,
        split: str = "unassigned",
        source: str = "icdar2015",
        max_samples: int | None = None,
        seed: int = 42,
    ) -> list[DatasetSample]:
        images_path = Path(images_dir)
        if not images_path.is_dir():
            raise FileNotFoundError(f"Images directory not found: {images_path}")

        gt_root = Path(gt_dir) if gt_dir is not None else None
        image_files: list[Path] = []
        with os.scandir(images_path) as entries:
            for entry in entries:
                if (
                    entry.is_file(follow_symlinks=False)
                    and Path(entry.name).suffix.lower() in self._IMAGE_EXTENSIONS
                ):
                    image_files.append(Path(entry.path))
        image_files.sort(key=lambda item: item.name)
        image_files = self._subsample_items(image_files, max_samples, seed)
        sizes_by_path = self._read_image_sizes(image_files)

        samples: list[DatasetSample] = []
        for image_path in image_files:
            dimensions = sizes_by_path.get(image_path)
            if dimensions is None:
                continue
            width, height = dimensions
            gt_path = self._resolve_gt_path(image_path, gt_root)
            annotations = (
                self.parse_ground_truth(gt_path, image_size=(width, height))
                if gt_path is not None
                else []
            )
            samples.append(
                DatasetSample(
                    image_path=image_path,
                    gt_path=gt_path,
                    split=split,
                    width=width,
                    height=height,
                    extension=image_path.suffix.lower(),
                    annotations=annotations,
                    source=source,
                )
            )
        return samples

    def parse_ground_truth(
        self,
        gt_path: Path,
        image_size: tuple[int, int] | None = None,
    ) -> list[TextAnnotation]:
        path = Path(gt_path)
        if path.suffix.lower() == ".json":
            return self.parse_funsd_ground_truth(path)
        return self._parse_text_ground_truth(path, image_size=image_size)

    def parse_funsd_ground_truth(self, gt_path: Path) -> list[TextAnnotation]:
        payload = json.loads(Path(gt_path).read_text(encoding="utf-8-sig"))
        if "valid_line" in payload:
            return self._parse_cord_payload(payload)
        form_items = payload.get("form", [])
        annotations: list[TextAnnotation] = []
        for item in form_items:
            words = item.get("words")
            entries = words if isinstance(words, list) and words else [item]
            for entry in entries:
                annotation = self._parse_xyxy_entry(entry)
                if annotation is not None:
                    annotations.append(annotation)
        return annotations

    def _parse_cord_payload(self, payload: dict[str, object]) -> list[TextAnnotation]:
        raw_lines = payload.get("valid_line", [])
        if not isinstance(raw_lines, list):
            return []
        annotations: list[TextAnnotation] = []
        for line_item in raw_lines:
            if not isinstance(line_item, dict):
                continue
            words = line_item.get("words", [])
            if not isinstance(words, list):
                continue
            for word in words:
                if not isinstance(word, dict):
                    continue
                quad = word.get("quad")
                if not isinstance(quad, dict):
                    continue
                try:
                    xs = [int(float(quad[f"x{idx}"])) for idx in range(1, 5)]
                    ys = [int(float(quad[f"y{idx}"])) for idx in range(1, 5)]
                except (KeyError, TypeError, ValueError):
                    continue
                x_min, x_max = min(xs), max(xs)
                y_min, y_max = min(ys), max(ys)
                if x_max <= x_min or y_max <= y_min:
                    continue
                transcription = str(word.get("text", "")).strip()
                legible = bool(transcription and transcription != "###")
                polygon = tuple((xs[idx], ys[idx]) for idx in range(4))
                annotations.append(
                    TextAnnotation(
                        box=BoundingBox(
                            x_min=x_min,
                            y_min=y_min,
                            x_max=x_max,
                            y_max=y_max,
                            confidence=1.0,
                            polygon=polygon,
                        ),
                        transcription=transcription,
                        legible=legible,
                    )
                )
        return annotations

    def _parse_text_ground_truth(
        self,
        gt_path: Path,
        image_size: tuple[int, int] | None = None,
    ) -> list[TextAnnotation]:
        content = gt_path.read_text(encoding="utf-8-sig", errors="replace")
        annotations: list[TextAnnotation] = []
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            if "," in line:
                annotation = self._parse_polygon_line(line)
                if annotation is not None:
                    annotations.append(annotation)
                continue
            if image_size is not None:
                annotation = self._parse_yolo_line(line, image_size=image_size)
                if annotation is not None:
                    annotations.append(annotation)
        return annotations

    def _parse_polygon_line(self, line: str) -> TextAnnotation | None:
        if ",####" in line:
            coord_part, transcription = line.split(",####", maxsplit=1)
            raw_tokens = [token.strip() for token in coord_part.split(",")]
            if len(raw_tokens) < 8 or len(raw_tokens) % 2 != 0:
                return None
            try:
                numeric_coords = [int(float(token)) for token in raw_tokens]
            except ValueError:
                return None
            transcription = transcription.strip()
        else:
            raw_parts = line.split(",", maxsplit=8)
            if len(raw_parts) < 9:
                return None
            try:
                numeric_coords = [int(float(token.strip())) for token in raw_parts[:8]]
            except ValueError:
                return None
            transcription = raw_parts[8].strip()

        xs = numeric_coords[0::2]
        ys = numeric_coords[1::2]
        x_min, x_max = min(xs), max(xs)
        y_min, y_max = min(ys), max(ys)
        if x_max <= x_min or y_max <= y_min:
            return None

        polygon = tuple((xs[idx], ys[idx]) for idx in range(len(xs)))
        legible = bool(transcription and transcription != "###")
        return TextAnnotation(
            box=BoundingBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                confidence=1.0,
                polygon=polygon,
            ),
            transcription=transcription,
            legible=legible,
        )

    def _parse_yolo_line(
        self,
        line: str,
        image_size: tuple[int, int],
    ) -> TextAnnotation | None:
        tokens = line.split()
        if len(tokens) < 5:
            return None
        try:
            cx = float(tokens[1])
            cy = float(tokens[2])
            bw = float(tokens[3])
            bh = float(tokens[4])
        except ValueError:
            return None
        if bw <= 0.0 or bh <= 0.0 or bw > 1.05 or bh > 1.05:
            return None
        img_w, img_h = image_size
        x_min = max(0, int(round((cx - bw * 0.5) * img_w)))
        y_min = max(0, int(round((cy - bh * 0.5) * img_h)))
        x_max = min(img_w, int(round((cx + bw * 0.5) * img_w)))
        y_max = min(img_h, int(round((cy + bh * 0.5) * img_h)))
        if x_max <= x_min or y_max <= y_min:
            return None
        polygon = ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))
        return TextAnnotation(
            box=BoundingBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                confidence=1.0,
                polygon=polygon,
            ),
            transcription="",
            legible=True,
        )

    def _load_json_manifest(
        self,
        root: Path,
        manifest_path: Path,
        split: str,
        source: str,
        max_samples: int | None,
        seed: int,
    ) -> list[DatasetSample]:
        payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        imgs_map = payload.get("imgs", {})
        anns_map = payload.get("anns", {})
        if not isinstance(imgs_map, dict) or not isinstance(anns_map, dict):
            raise ValueError(f"Unsupported JSON manifest schema: {manifest_path}")

        image_index: dict[str, Path] | None = None
        candidates: list[tuple[str, dict[str, object], Path]] = []
        early_stop_single = max_samples is not None and max_samples <= 1
        for image_id in sorted(imgs_map.keys(), key=str):
            img_meta = imgs_map[image_id]
            if not isinstance(img_meta, dict):
                continue
            file_name = str(img_meta.get("file_name", ""))
            resolved_path: Path | None = None
            if file_name:
                direct = root / file_name
                if direct.is_file():
                    resolved_path = direct
                else:
                    if image_index is None:
                        image_index = self._build_image_index(root)
                    resolved_path = image_index.get(Path(file_name).name)
            if resolved_path is None:
                continue
            candidates.append((str(image_id), img_meta, resolved_path))
            if early_stop_single and len(candidates) >= 1:
                break

        selected = self._subsample_items(candidates, max_samples, seed)
        selected_ids = {image_id for image_id, _, _ in selected}
        anns_by_image: dict[str, list[TextAnnotation]] = {}
        for raw_ann in anns_map.values():
            if not isinstance(raw_ann, dict):
                continue
            image_id = str(raw_ann.get("image_id", ""))
            if image_id not in selected_ids:
                continue
            annotation = self._parse_xywh_manifest_entry(raw_ann)
            if annotation is not None:
                anns_by_image.setdefault(image_id, []).append(annotation)

        missing_size_paths = [
            image_path
            for _, img_meta, image_path in selected
            if int(img_meta.get("width", 0) or 0) <= 0
            or int(img_meta.get("height", 0) or 0) <= 0
        ]
        fallback_sizes = (
            self._read_image_sizes(missing_size_paths) if missing_size_paths else {}
        )

        samples: list[DatasetSample] = []
        for image_id, img_meta, image_path in selected:
            width = int(img_meta.get("width", 0) or 0)
            height = int(img_meta.get("height", 0) or 0)
            if width <= 0 or height <= 0:
                dimensions = fallback_sizes.get(image_path)
                if dimensions is None:
                    continue
                width, height = dimensions
            samples.append(
                DatasetSample(
                    image_path=image_path,
                    gt_path=manifest_path,
                    split=split,
                    width=width,
                    height=height,
                    extension=image_path.suffix.lower(),
                    annotations=anns_by_image.get(image_id, []),
                    source=source,
                )
            )
        return samples

    def _parse_xywh_manifest_entry(
        self, entry: dict[str, object]
    ) -> TextAnnotation | None:
        raw_box = entry.get("bbox")
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            return None
        try:
            x, y, w, h = (float(value) for value in raw_box)
        except (TypeError, ValueError):
            return None
        x_min = max(0, int(round(x)))
        y_min = max(0, int(round(y)))
        x_max = int(round(x + w))
        y_max = int(round(y + h))
        if x_max <= x_min or y_max <= y_min:
            return None
        transcription = str(entry.get("utf8_string", "")).strip()
        legibility = str(entry.get("legibility", "")).strip().lower()
        if legibility == "illegible":
            legible = False
        elif legibility == "legible":
            legible = True
        else:
            legible = bool(transcription and transcription not in {".", "###"})
        polygon = ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))
        return TextAnnotation(
            box=BoundingBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                confidence=1.0,
                polygon=polygon,
            ),
            transcription=transcription,
            legible=legible,
        )

    def _load_word_crop_dir(
        self,
        root: Path,
        split: str,
        source: str,
        max_samples: int | None,
        seed: int,
    ) -> list[DatasetSample]:
        collect_limit = (
            max_samples
            if max_samples is None or max_samples <= 1
            else min(max_samples * 2, max_samples + 10000)
        )
        image_files = self._collect_image_files_fast(root, limit=collect_limit)
        if not image_files:
            raise FileNotFoundError(f"No word-crop images found under: {root}")
        selected = self._subsample_items(image_files, max_samples, seed)
        sizes_by_path = self._read_image_sizes(selected)

        samples: list[DatasetSample] = []
        for image_path in selected:
            dimensions = sizes_by_path.get(image_path)
            if dimensions is None:
                continue
            width, height = dimensions
            if width <= 0 or height <= 0:
                continue
            polygon = ((0, 0), (width, 0), (width, height), (0, height))
            box = BoundingBox(
                x_min=0,
                y_min=0,
                x_max=width,
                y_max=height,
                confidence=1.0,
                polygon=polygon,
            )
            samples.append(
                DatasetSample(
                    image_path=image_path,
                    gt_path=None,
                    split=split,
                    width=width,
                    height=height,
                    extension=image_path.suffix.lower(),
                    annotations=[
                        TextAnnotation(
                            box=box,
                            transcription="",
                            legible=True,
                        )
                    ],
                    source=source,
                )
            )
        return samples

    def _collect_image_files_fast(
        self,
        root: Path,
        limit: int | None = None,
    ) -> list[Path]:
        collected: list[Path] = []
        pending_dirs: deque[Path] = deque([root])
        while pending_dirs:
            current = pending_dirs.popleft()
            try:
                with os.scandir(current) as entries:
                    child_dirs: list[Path] = []
                    child_files: list[Path] = []
                    for entry in entries:
                        if entry.is_dir(follow_symlinks=False):
                            child_dirs.append(Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            if (
                                Path(entry.name).suffix.lower()
                                in self._IMAGE_EXTENSIONS
                            ):
                                child_files.append(Path(entry.path))
                    child_dirs.sort(key=lambda item: item.name)
                    child_files.sort(key=lambda item: item.name)
                    for file_path in child_files:
                        collected.append(file_path)
                        if limit is not None and len(collected) >= limit:
                            return collected
                    pending_dirs.extend(child_dirs)
            except OSError:
                continue
        return collected

    def _read_single_image_size(self, image_path: Path) -> tuple[int, int] | None:
        try:
            with Image.open(image_path) as handle:
                return int(handle.size[0]), int(handle.size[1])
        except (OSError, ValueError):
            return None

    def _read_image_sizes(
        self,
        image_paths: list[Path],
        io_workers: int = 8,
    ) -> dict[Path, tuple[int, int]]:
        if not image_paths:
            return {}
        if io_workers <= 1 or len(image_paths) <= 32:
            raw_sizes = [self._read_single_image_size(path) for path in image_paths]
        else:
            with ThreadPoolExecutor(max_workers=io_workers) as executor:
                raw_sizes = list(
                    executor.map(self._read_single_image_size, image_paths)
                )
        return {
            path: dims
            for path, dims in zip(image_paths, raw_sizes, strict=True)
            if dims is not None
        }

    def _build_image_index(self, root: Path) -> dict[str, Path]:
        index: dict[str, Path] = {}
        for path in self._collect_image_files_fast(root):
            index.setdefault(path.name, path)
        return index

    def _has_paired_text_annotations(self, directory: Path) -> bool:
        has_image = False
        has_txt = False
        for path in directory.iterdir():
            if not path.is_file():
                continue
            suffix = path.suffix.lower()
            if suffix in self._IMAGE_EXTENSIONS:
                has_image = True
            elif suffix == ".txt":
                has_txt = True
            if has_image and has_txt:
                return True
        return False

    def _subsample_items(
        self,
        items: list,
        max_samples: int | None,
        seed: int,
    ) -> list:
        if max_samples is None or max_samples <= 0 or len(items) <= max_samples:
            return items
        rng = random.Random(seed)
        indices = sorted(rng.sample(range(len(items)), max_samples))
        return [items[idx] for idx in indices]

    def _parse_xyxy_entry(self, entry: dict[str, object]) -> TextAnnotation | None:
        raw_box = entry.get("box")
        if not isinstance(raw_box, list) or len(raw_box) != 4:
            return None
        try:
            x_min, y_min, x_max, y_max = (int(float(value)) for value in raw_box)
        except (TypeError, ValueError):
            return None
        if x_max <= x_min or y_max <= y_min:
            return None
        raw_text = entry.get("text", "")
        transcription = str(raw_text).strip()
        legible = bool(transcription and transcription != "###")
        polygon = ((x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max))
        return TextAnnotation(
            box=BoundingBox(
                x_min=x_min,
                y_min=y_min,
                x_max=x_max,
                y_max=y_max,
                confidence=1.0,
                polygon=polygon,
            ),
            transcription=transcription,
            legible=legible,
        )

    def clean_samples(
        self,
        samples: list[DatasetSample],
        config: DataCleanConfig | None = None,
        progress_label: str | None = None,
    ) -> list[DatasetSample]:
        return DatasetCleaner().clean_divide_and_conquer(
            samples, config=config, progress_label=progress_label
        )

    def split_two_stage(
        self,
        samples: list[DatasetSample],
        train_pool_ratio: float = 0.8,
        train_from_pool_ratio: float = 0.9,
        seed: int = 42,
        stratify_by_source: bool = True,
    ) -> list[DatasetSample]:
        if not 0.0 <= train_pool_ratio <= 1.0:
            raise ValueError(
                f"train_pool_ratio must be in [0.0, 1.0], got {train_pool_ratio}"
            )
        if not 0.0 <= train_from_pool_ratio <= 1.0:
            raise ValueError(
                "train_from_pool_ratio must be in [0.0, 1.0], "
                f"got {train_from_pool_ratio}"
            )
        if not samples:
            return []

        if stratify_by_source:
            groups: dict[str, list[DatasetSample]] = {}
            for sample in samples:
                groups.setdefault(sample.source, []).append(sample)
        else:
            groups = {"__all__": list(samples)}

        assigned: list[DatasetSample] = []
        for group_idx, source_key in enumerate(sorted(groups.keys())):
            ordered = sorted(
                groups[source_key],
                key=lambda item: (
                    item.source,
                    item.image_path.name,
                    str(item.image_path),
                ),
            )
            rng_stage1 = random.Random(seed + group_idx * 17)
            rng_stage1.shuffle(ordered)

            train_pool_count = self._compute_split_count(len(ordered), train_pool_ratio)
            train_pool = ordered[:train_pool_count]
            test_items = ordered[train_pool_count:]

            rng_stage2 = random.Random(seed + 10000 + group_idx * 17)
            rng_stage2.shuffle(train_pool)

            train_count = self._compute_split_count(
                len(train_pool), train_from_pool_ratio
            )
            train_items = train_pool[:train_count]
            val_items = train_pool[train_count:]

            assigned.extend(replace(item, split="train") for item in train_items)
            assigned.extend(replace(item, split="val") for item in val_items)
            assigned.extend(replace(item, split="test") for item in test_items)

        return assigned

    def _compute_split_count(self, total: int, primary_ratio: float) -> int:
        if total <= 0 or primary_ratio <= 0.0:
            return 0
        if primary_ratio >= 1.0:
            return total
        count = round(total * primary_ratio)
        if total >= 2:
            return max(1, min(total - 1, count))
        return count

    def load_splits_from_config(
        self,
        config: dict[str, Any],
    ) -> tuple[list[DatasetSample], list[DatasetSample], list[DatasetSample]]:
        raw_sources = config.get("datasets", [])
        dataset_cfg = config.get("dataset", {})
        seed = int(dataset_cfg.get("seed", 42))
        clean_enabled = bool(dataset_cfg.get("clean_enabled", True))
        clean_cfg = DataCleanConfig.from_config_dict(config)

        split_sources: list[tuple[str, Path]] = []
        train_only_sources: list[tuple[str, Path]] = []
        max_samples_by_source: dict[str, int] = {}
        format_by_source: dict[str, str] = {}

        for entry in raw_sources:
            root_path = Path(entry["root"])
            if not root_path.exists():
                continue
            source_name = str(entry["name"])
            source_pair = (source_name, root_path)
            if entry.get("max_samples") is not None:
                max_samples_by_source[source_name] = int(entry["max_samples"])
            if entry.get("format") is not None:
                format_by_source[source_name] = str(entry["format"])
            if bool(entry.get("train_only", False)):
                train_only_sources.append(source_pair)
            else:
                split_sources.append(source_pair)

        if not split_sources and not train_only_sources:
            raise FileNotFoundError("No configured dataset directories exist on disk")

        train_samples: list[DatasetSample] = []
        val_samples: list[DatasetSample] = []
        test_samples: list[DatasetSample] = []

        if split_sources:
            raw_loaded = self.load_multiple(
                split_sources,
                max_samples_by_source=max_samples_by_source or None,
                format_by_source=format_by_source or None,
                seed=seed,
                progress_label="dataset",
            )
            cleaned = (
                self.clean_samples(raw_loaded, config=clean_cfg, progress_label="clean")
                if clean_enabled
                else raw_loaded
            )
            split_mode = dataset_cfg.get("split_mode")
            has_legacy_ratios = (
                "train_ratio" in dataset_cfg
                and "train_pool_ratio" not in dataset_cfg
                and split_mode is None
            )
            if split_mode == "direct" or has_legacy_ratios:
                assigned = self.split_samples(
                    cleaned,
                    train_ratio=float(dataset_cfg.get("train_ratio", 0.7)),
                    val_ratio=float(dataset_cfg.get("val_ratio", 0.15)),
                    test_ratio=float(dataset_cfg.get("test_ratio", 0.15)),
                    seed=seed,
                )
            else:
                train_pool_ratio = float(dataset_cfg.get("train_pool_ratio", 0.8))
                if (
                    "test_ratio" in dataset_cfg
                    and "train_pool_ratio" not in dataset_cfg
                ):
                    train_pool_ratio = 1.0 - float(dataset_cfg["test_ratio"])
                assigned = self.split_two_stage(
                    cleaned,
                    train_pool_ratio=train_pool_ratio,
                    train_from_pool_ratio=float(
                        dataset_cfg.get("train_from_pool_ratio", 0.9)
                    ),
                    seed=seed,
                    stratify_by_source=bool(
                        dataset_cfg.get("stratify_by_source", True)
                    ),
                )
            train_samples = [item for item in assigned if item.split == "train"]
            val_samples = [item for item in assigned if item.split == "val"]
            test_samples = [item for item in assigned if item.split == "test"]
            print(
                f"[split] Ready: train={len(train_samples)}, "
                f"val={len(val_samples)}, test={len(test_samples)}",
                flush=True,
            )

        if train_only_sources:
            extra_raw = self.load_multiple(
                train_only_sources,
                split="train",
                max_samples_by_source=max_samples_by_source or None,
                format_by_source=format_by_source or None,
                seed=seed + 1000,
                progress_label="dataset-train-only",
            )
            extra_cleaned = (
                self.clean_samples(
                    extra_raw, config=clean_cfg, progress_label="clean-train-only"
                )
                if clean_enabled
                else extra_raw
            )
            train_samples.extend(replace(item, split="train") for item in extra_cleaned)

        return train_samples, val_samples, test_samples

    def split_samples(
        self,
        samples: list[DatasetSample],
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        seed: int = 42,
    ) -> list[DatasetSample]:
        total_ratio = train_ratio + val_ratio + test_ratio
        if abs(total_ratio - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")
        if min(train_ratio, val_ratio, test_ratio) < 0.0:
            raise ValueError("Split ratios must be non-negative")
        if not samples:
            return []

        ordered = sorted(samples, key=lambda item: (item.source, item.image_path.name))
        rng = random.Random(seed)
        rng.shuffle(ordered)

        total = len(ordered)
        train_end = min(total, round(total * train_ratio))
        val_end = min(total, train_end + round(total * val_ratio))

        assigned: list[DatasetSample] = []
        for idx, sample in enumerate(ordered):
            if idx < train_end:
                split_name = "train"
            elif idx < val_end:
                split_name = "val"
            else:
                split_name = "test"
            assigned.append(replace(sample, split=split_name))
        return assigned

    def summarize(self, samples: list[DatasetSample]) -> DatasetSummary:
        if not samples:
            return DatasetSummary(
                total_images=0,
                split_counts={},
                format_counts={},
                total_annotations=0,
                legible_annotations=0,
                illegible_annotations=0,
                min_width=0,
                max_width=0,
                min_height=0,
                max_height=0,
                source_counts={},
            )

        split_counts = dict(Counter(sample.split for sample in samples))
        format_counts = dict(Counter(sample.extension for sample in samples))
        source_counts = dict(Counter(sample.source for sample in samples))
        all_annotations = [ann for sample in samples for ann in sample.annotations]
        legible_count = sum(1 for ann in all_annotations if ann.legible)
        widths = [sample.width for sample in samples]
        heights = [sample.height for sample in samples]

        return DatasetSummary(
            total_images=len(samples),
            split_counts=split_counts,
            format_counts=format_counts,
            total_annotations=len(all_annotations),
            legible_annotations=legible_count,
            illegible_annotations=len(all_annotations) - legible_count,
            min_width=min(widths),
            max_width=max(widths),
            min_height=min(heights),
            max_height=max(heights),
            source_counts=source_counts,
        )

    def export_summary(
        self, samples: list[DatasetSample], output_dir: Path
    ) -> tuple[Path, Path]:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        summary = self.summarize(samples)
        summary_file = out_path / "dataset_summary.json"
        summary_file.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")

        splits_file = out_path / "dataset_splits.csv"
        with splits_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "source",
                    "image_name",
                    "split",
                    "width",
                    "height",
                    "extension",
                    "box_count",
                    "legible_count",
                ]
            )
            for sample in samples:
                legible_count = sum(1 for ann in sample.annotations if ann.legible)
                writer.writerow(
                    [
                        sample.source,
                        sample.image_path.name,
                        sample.split,
                        sample.width,
                        sample.height,
                        sample.extension,
                        len(sample.annotations),
                        legible_count,
                    ]
                )

        return summary_file, splits_file

    def _resolve_gt_path(self, image_path: Path, gt_root: Path | None) -> Path | None:
        if gt_root is None or not gt_root.is_dir():
            return None
        candidates = (
            gt_root / f"gt_{image_path.stem}.txt",
            gt_root / f"{image_path.stem}.txt",
            gt_root / f"{image_path.stem}.json",
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None
