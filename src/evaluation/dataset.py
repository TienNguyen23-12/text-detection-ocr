import csv
import json
import random
from collections import Counter
from dataclasses import asdict, dataclass, replace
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


class ICDAR2015DatasetLoader:
    _IMAGE_EXTENSIONS: ClassVar[frozenset[str]] = frozenset({".jpg", ".jpeg", ".png", ".bmp"})
    _LAYOUT_CANDIDATES = (
        ("ch4_training_images", "ch4_training_localization_transcription_gt"),
        ("ch4_test_images", "Challenge4_Test_Task1_GT"),
        ("train/images", "train/gt"),
        ("images", "gt"),
    )

    def load_from_root(self, root_dir: Path, split: str = "unassigned") -> list[DatasetSample]:
        root = Path(root_dir)
        if not root.exists():
            raise FileNotFoundError(f"Dataset root does not exist: {root}")

        for img_rel, gt_rel in self._LAYOUT_CANDIDATES:
            images_dir = root / img_rel
            gt_dir = root / gt_rel
            if images_dir.is_dir() and gt_dir.is_dir():
                return self.load(images_dir=images_dir, gt_dir=gt_dir, split=split)

        raise FileNotFoundError(f"Could not detect ICDAR2015 image/gt layout under: {root}")

    def load(
        self,
        images_dir: Path,
        gt_dir: Path | None = None,
        split: str = "unassigned",
    ) -> list[DatasetSample]:
        images_path = Path(images_dir)
        if not images_path.is_dir():
            raise FileNotFoundError(f"Images directory not found: {images_path}")

        gt_root = Path(gt_dir) if gt_dir is not None else None
        image_files = sorted(
            path for path in images_path.iterdir()
            if path.is_file() and path.suffix.lower() in self._IMAGE_EXTENSIONS
        )

        samples: list[DatasetSample] = []
        for image_path in image_files:
            with Image.open(image_path) as handle:
                width, height = handle.size
            gt_path = self._resolve_gt_path(image_path, gt_root)
            annotations = self.parse_ground_truth(gt_path) if gt_path is not None else []
            samples.append(
                DatasetSample(
                    image_path=image_path,
                    gt_path=gt_path,
                    split=split,
                    width=width,
                    height=height,
                    extension=image_path.suffix.lower(),
                    annotations=annotations,
                )
            )
        return samples

    def parse_ground_truth(self, gt_path: Path) -> list[TextAnnotation]:
        content = Path(gt_path).read_text(encoding="utf-8-sig")
        annotations: list[TextAnnotation] = []
        for raw_line in content.splitlines():
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split(",", maxsplit=8)
            if len(parts) < 9:
                continue
            try:
                coords = [int(float(token.strip())) for token in parts[:8]]
            except ValueError:
                continue
            xs = coords[0::2]
            ys = coords[1::2]
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            if x_max <= x_min or y_max <= y_min:
                continue
            polygon = tuple((xs[idx], ys[idx]) for idx in range(4))
            transcription = parts[8].strip()
            legible = bool(transcription and transcription != "###")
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

        ordered = sorted(samples, key=lambda item: item.image_path.name)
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
            )

        split_counts = dict(Counter(sample.split for sample in samples))
        format_counts = dict(Counter(sample.extension for sample in samples))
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
        )

    def export_summary(self, samples: list[DatasetSample], output_dir: Path) -> tuple[Path, Path]:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        summary = self.summarize(samples)
        summary_file = out_path / "dataset_summary.json"
        summary_file.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")

        splits_file = out_path / "dataset_splits.csv"
        with splits_file.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["image_name", "split", "width", "height", "extension", "box_count", "legible_count"])
            for sample in samples:
                legible_count = sum(1 for ann in sample.annotations if ann.legible)
                writer.writerow(
                    [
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
        )
        for candidate in candidates:
            if candidate.is_file():
                return candidate
        return None
