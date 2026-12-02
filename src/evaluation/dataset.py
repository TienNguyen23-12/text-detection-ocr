import csv
import json
import os
import random
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import ClassVar

from PIL import Image

from src.core.models import BoundingBox


@dataclass(frozen=True)
class TextAnnotation:
    box: BoundingBox
    transcription: str
    legible: bool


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
            combined.extend(
                self.load_from_root(
                    root_dir=root_dir,
                    split=split,
                    source=source_name,
                    dataset_format=dataset_format,
                    max_samples=max_samples,
                    seed=seed + idx,
                )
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
                            transcription=image_path.stem,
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
