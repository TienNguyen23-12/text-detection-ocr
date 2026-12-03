import argparse
import math
from pathlib import Path
from typing import Any, ClassVar

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.core.image_utils import bgr_to_hsi, bgr_to_rgb, ensure_uint8, validate_image
from src.core.interfaces import BasePreprocessor
from src.core.models import PipelineStageArtifact
from src.evaluation.dataset import DatasetSample, DatasetSummary, ICDAR2015DatasetLoader
from src.preprocessing import (
    AdaptiveMedianDenoisePreprocessor,
    AdaptiveThresholdPreprocessor,
    ClaheContrastPreprocessor,
    DeskewPreprocessor,
    GammaContrastPreprocessor,
    GaussianDenoisePreprocessor,
    HistogramEqualizationPreprocessor,
    HomomorphicIlluminationPreprocessor,
    MedianDenoisePreprocessor,
    MorphologyCleanupPreprocessor,
    OtsuThresholdPreprocessor,
    UnsharpMaskPreprocessor,
    WienerDeblurPreprocessor,
)


def _load_pyplot() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


class DIPStepVisualizer:
    _IMAGE_EXTENSIONS: ClassVar[frozenset[str]] = frozenset(
        {".jpg", ".jpeg", ".png", ".bmp"}
    )

    def build_default_steps(self) -> list[BasePreprocessor]:
        return [
            MedianDenoisePreprocessor(kernel_size=3),
            GaussianDenoisePreprocessor(sigma=1.0),
            AdaptiveMedianDenoisePreprocessor(max_kernel_size=7),
            GammaContrastPreprocessor(gamma=0.7),
            HistogramEqualizationPreprocessor(),
            ClaheContrastPreprocessor(clip_limit=2.0, tile_grid_size=(8, 8)),
            HomomorphicIlluminationPreprocessor(
                gamma_low=0.5, gamma_high=1.5, cutoff=30.0
            ),
            UnsharpMaskPreprocessor(sigma=1.0, weight_k=1.0),
            WienerDeblurPreprocessor(kernel_size=5, angle_deg=0.0, noise_ratio_k=0.01),
            OtsuThresholdPreprocessor(invert=False),
            AdaptiveThresholdPreprocessor(block_size=15, c_offset=5.0, invert=True),
            MorphologyCleanupPreprocessor(operation="close", kernel_size=(3, 3)),
            DeskewPreprocessor(min_angle_deg=0.5, max_angle_deg=45.0),
        ]

    def extract_hsi_intensity(self, image: np.ndarray) -> np.ndarray:
        validate_image(image)
        if image.ndim == 2:
            return ensure_uint8(image)
        if image.shape[2] == 1:
            return ensure_uint8(image[:, :, 0])
        _, _, intensity = bgr_to_hsi(image)
        return ensure_uint8(intensity * 255.0)

    def collect_step_artifacts(
        self,
        image: np.ndarray,
        steps: list[BasePreprocessor] | None = None,
        sequential: bool = False,
        include_hsi_intensity: bool = True,
    ) -> list[PipelineStageArtifact]:
        validate_image(image)
        source = ensure_uint8(image).copy()
        artifacts: list[PipelineStageArtifact] = [
            PipelineStageArtifact(stage_name="original", image=source)
        ]

        if include_hsi_intensity:
            artifacts.append(
                PipelineStageArtifact(
                    stage_name="hsi_intensity",
                    image=self.extract_hsi_intensity(source),
                )
            )

        active_steps = self.build_default_steps() if steps is None else list(steps)
        current = source
        last_binary: np.ndarray | None = None

        for step in active_steps:
            if sequential:
                step_input = current
            elif (
                isinstance(step, MorphologyCleanupPreprocessor)
                and last_binary is not None
            ):
                step_input = last_binary
            else:
                step_input = source

            processed = ensure_uint8(step.process(step_input))
            if (
                isinstance(
                    step, (OtsuThresholdPreprocessor, AdaptiveThresholdPreprocessor)
                )
                and last_binary is None
            ):
                last_binary = processed
            if sequential:
                current = processed

            artifacts.append(
                PipelineStageArtifact(stage_name=step.name, image=processed.copy())
            )

        return artifacts

    def save_preprocessing_grid(
        self,
        image: np.ndarray,
        output_path: Path,
        steps: list[BasePreprocessor] | None = None,
        sequential: bool = False,
        columns: int = 4,
        dpi: int = 150,
    ) -> Path:
        if columns <= 0:
            raise ValueError(f"columns must be > 0, got {columns}")
        if dpi <= 0:
            raise ValueError(f"dpi must be > 0, got {dpi}")

        artifacts = self.collect_step_artifacts(
            image=image, steps=steps, sequential=sequential
        )
        plt = _load_pyplot()
        rows = math.ceil(len(artifacts) / columns)
        figure, axes = plt.subplots(rows, columns, figsize=(columns * 3.6, rows * 3.0))
        flat_axes = np.atleast_1d(axes).ravel()

        try:
            for axis, artifact in zip(flat_axes, artifacts, strict=False):
                self._render_artifact_on_axis(axis, artifact)

            for axis in flat_axes[len(artifacts) :]:
                axis.axis("off")

            figure.tight_layout()
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, dpi=dpi, bbox_inches="tight")
            return target
        finally:
            plt.close(figure)

    def save_he_vs_clahe_comparison(
        self,
        image: np.ndarray,
        output_path: Path,
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
        dpi: int = 150,
    ) -> Path:
        validate_image(image)
        if dpi <= 0:
            raise ValueError(f"dpi must be > 0, got {dpi}")

        source = ensure_uint8(image)
        he_image = HistogramEqualizationPreprocessor().process(source)
        clahe_image = ClaheContrastPreprocessor(
            clip_limit=clip_limit,
            tile_grid_size=tile_grid_size,
        ).process(source)

        panels = [
            ("original", source),
            ("histogram_equalization", he_image),
            ("clahe", clahe_image),
        ]

        plt = _load_pyplot()
        figure, axes = plt.subplots(2, 3, figsize=(12.0, 6.5))

        try:
            for col_idx, (title, panel_image) in enumerate(panels):
                artifact = PipelineStageArtifact(stage_name=title, image=panel_image)
                self._render_artifact_on_axis(axes[0, col_idx], artifact)

                intensity = self.extract_hsi_intensity(panel_image)
                hist = cv2.calcHist([intensity], [0], None, [256], [0, 256]).ravel()
                axes[1, col_idx].plot(hist, color="#1f77b4", linewidth=1.2)
                axes[1, col_idx].set_xlim(0, 255)
                axes[1, col_idx].set_title(f"{title} (HSI-I Hist)", fontsize=9)
                axes[1, col_idx].set_xlabel("Intensity")
                axes[1, col_idx].set_ylabel("Pixels")

            figure.tight_layout()
            target = Path(output_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            figure.savefig(target, dpi=dpi, bbox_inches="tight")
            return target
        finally:
            plt.close(figure)

    def save_dataset_distribution(
        self,
        samples: list[DatasetSample],
        output_dir: Path,
        summary: DatasetSummary | None = None,
        dpi: int = 150,
    ) -> Path:
        if dpi <= 0:
            raise ValueError(f"dpi must be > 0, got {dpi}")

        resolved_summary = (
            ICDAR2015DatasetLoader().summarize(samples) if summary is None else summary
        )
        plt = _load_pyplot()
        figure, axes = plt.subplots(2, 2, figsize=(11.5, 8.5))

        try:
            self._plot_bar_counts(
                axes[0, 0],
                resolved_summary.source_counts,
                "Images by Dataset Source",
                "Source",
            )
            self._plot_bar_counts(
                axes[0, 1], resolved_summary.split_counts, "Images by Split", "Split"
            )
            self._plot_bar_counts(
                axes[1, 0],
                {
                    "legible": resolved_summary.legible_annotations,
                    "illegible": resolved_summary.illegible_annotations,
                },
                "Annotations Legibility",
                "Category",
            )
            self._plot_size_scatter(axes[1, 1], samples)

            figure.tight_layout()
            target_dir = Path(output_dir)
            target_dir.mkdir(parents=True, exist_ok=True)
            target = target_dir / "dataset_distribution.png"
            figure.savefig(target, dpi=dpi, bbox_inches="tight")
            return target
        finally:
            plt.close(figure)

    def standardize_samples(
        self,
        raw_dir: Path,
        output_dir: Path,
        max_side: int = 1280,
        prefix: str = "sample",
    ) -> list[Path]:
        source_dir = Path(raw_dir)
        if not source_dir.is_dir():
            raise FileNotFoundError(f"Raw sample directory not found: {source_dir}")
        if max_side <= 0:
            raise ValueError(f"max_side must be > 0, got {max_side}")
        clean_prefix = prefix.strip()
        if not clean_prefix:
            raise ValueError("prefix must not be empty")

        image_files = sorted(
            path
            for path in source_dir.iterdir()
            if path.is_file() and path.suffix.lower() in self._IMAGE_EXTENSIONS
        )
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)

        saved_paths: list[Path] = []
        for index, source_path in enumerate(image_files, start=1):
            with Image.open(source_path) as handle:
                oriented = ImageOps.exif_transpose(handle).convert("RGB")
                width, height = oriented.size
                longest_side = max(width, height)
                if longest_side > max_side:
                    scale = max_side / longest_side
                    resized_size = (
                        max(1, round(width * scale)),
                        max(1, round(height * scale)),
                    )
                    oriented = oriented.resize(resized_size, Image.Resampling.LANCZOS)
                destination = target_dir / f"{clean_prefix}_{index:02d}.jpg"
                oriented.save(destination, format="JPEG", quality=92)
                saved_paths.append(destination)

        return saved_paths

    def _render_artifact_on_axis(
        self, axis: Any, artifact: PipelineStageArtifact
    ) -> None:
        if artifact.image.ndim == 2:
            axis.imshow(artifact.image, cmap="gray", vmin=0, vmax=255)
        else:
            axis.imshow(bgr_to_rgb(artifact.image))
        axis.set_title(artifact.stage_name, fontsize=9)
        axis.axis("off")

    def _plot_bar_counts(
        self,
        axis: Any,
        counts: dict[str, int],
        title: str,
        x_label: str,
    ) -> None:
        axis.set_title(title, fontsize=10)
        axis.set_xlabel(x_label)
        axis.set_ylabel("Count")
        if not counts:
            axis.text(
                0.5, 0.5, "No data", ha="center", va="center", transform=axis.transAxes
            )
            return

        labels = list(counts.keys())
        values = [counts[label] for label in labels]
        bars = axis.bar(labels, values, color="#2b6cb0")
        for bar, value in zip(bars, values, strict=True):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                value,
                str(value),
                ha="center",
                va="bottom",
                fontsize=8,
            )

    def _plot_size_scatter(self, axis: Any, samples: list[DatasetSample]) -> None:
        axis.set_title("Image Dimensions (Width x Height)", fontsize=10)
        axis.set_xlabel("Width (px)")
        axis.set_ylabel("Height (px)")
        if not samples:
            axis.text(
                0.5,
                0.5,
                "No samples",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
            return

        grouped: dict[str, tuple[list[int], list[int]]] = {}
        for sample in samples:
            widths, heights = grouped.setdefault(sample.source, ([], []))
            widths.append(sample.width)
            heights.append(sample.height)

        for source_name, (widths, heights) in grouped.items():
            axis.scatter(widths, heights, label=source_name, alpha=0.75, s=24)
        axis.legend(fontsize=8)


def _parse_dataset_roots(raw_entries: list[str]) -> list[tuple[str, Path]]:
    parsed: list[tuple[str, Path]] = []
    for entry in raw_entries:
        if "=" not in entry:
            raise ValueError(
                f"Expected dataset entry in 'name=path' format, got: {entry}"
            )
        name, raw_path = entry.split("=", maxsplit=1)
        parsed.append((name.strip(), Path(raw_path.strip())))
    return parsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate Phase 4B DIP and dataset visuals"
    )
    parser.add_argument("--image", type=Path, default=None)
    parser.add_argument("--samples-raw-dir", type=Path, default=None)
    parser.add_argument("--samples-dir", type=Path, default=Path("data/samples"))
    parser.add_argument("--dataset-root", action="append", default=[])
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/phase4b_visuals")
    )
    parser.add_argument("--sequential", action="store_true")
    parser.add_argument("--max-side", type=int, default=1280)
    args = parser.parse_args(argv)

    visualizer = DIPStepVisualizer()

    if args.samples_raw_dir is not None:
        visualizer.standardize_samples(
            raw_dir=args.samples_raw_dir,
            output_dir=args.samples_dir,
            max_side=args.max_side,
        )

    if args.image is not None:
        loaded = cv2.imread(str(args.image))
        if loaded is None:
            raise FileNotFoundError(f"Could not read image: {args.image}")
        visualizer.save_preprocessing_grid(
            image=loaded,
            output_path=args.output_dir / "dip_steps_grid.png",
            sequential=args.sequential,
        )
        visualizer.save_he_vs_clahe_comparison(
            image=loaded,
            output_path=args.output_dir / "he_vs_clahe.png",
        )

    if args.dataset_root:
        loader = ICDAR2015DatasetLoader()
        sources = _parse_dataset_roots(args.dataset_root)
        samples = loader.load_multiple(sources)
        cleaned_samples = loader.clean_samples(samples)
        split_samples = loader.split_two_stage(cleaned_samples)
        loader.export_summary(split_samples, args.output_dir)
        visualizer.save_dataset_distribution(split_samples, args.output_dir)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
