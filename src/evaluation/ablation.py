import argparse
import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import cv2
import numpy as np

from src.core.image_utils import (
    compose_transforms,
    map_detections_to_source_frame,
    validate_image,
)
from src.core.interfaces import (
    BaseEvaluator,
    BasePreprocessor,
    BaseTextDetector,
    BaseTextRecognizer,
)
from src.core.models import EvaluationMetrics, RecognizedText
from src.evaluation.metrics import merge_into_text_lines
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline
from src.preprocessing import (
    DocumentAugmentor,
    HomomorphicIlluminationPreprocessor,
    WienerDeblurPreprocessor,
)
from src.preprocessing.presets import (
    DEFAULT_OCR_SKIP_STAGES,
    build_default_dip_preprocessors,
)

DegradationFn = Callable[[np.ndarray], np.ndarray]
GeometryFn = Callable[[tuple[int, int]], np.ndarray]
CONDITION_NAMES = (
    "clean",
    "salt_pepper",
    "gaussian_noise",
    "motion_blur",
    "low_light",
    "uneven_illumination",
    "rotated",
)


@dataclass(frozen=True)
class AblationExperimentResult:
    experiment_type: str
    variant_name: str
    condition_name: str
    metrics: EvaluationMetrics
    avg_latency_ms: float


class AblationRunner:
    _ROTATION_DEGRADATION_DEG: ClassVar[float] = 8.0
    _CSV_HEADERS: ClassVar[tuple[str, ...]] = (
        "experiment_type",
        "variant_name",
        "condition_name",
        "precision",
        "recall",
        "f1_score",
        "mean_iou",
        "mean_average_precision",
        "word_accuracy",
        "character_error_rate",
        "word_error_rate",
        "end_to_end_cer",
        "map_at_75",
        "map_50_95",
        "fps",
        "avg_latency_ms",
    )

    def __init__(
        self,
        detector: BaseTextDetector,
        recognizer: BaseTextRecognizer,
        evaluator: BaseEvaluator,
        roi_preprocessors: list[BasePreprocessor] | None = None,
        roi_padding_px: int = 4,
        augmentor: DocumentAugmentor | None = None,
    ) -> None:
        self._detector = detector
        self._recognizer = recognizer
        self._evaluator = evaluator
        self._roi_preprocessors = list(roi_preprocessors or [])
        self._roi_padding_px = max(0, roi_padding_px)
        self._augmentor = DocumentAugmentor() if augmentor is None else augmentor

    def build_default_ablation_configs(self) -> dict[str, list[BasePreprocessor]]:
        stages = self._build_demo_stages()
        resize = stages["resize"]
        deskew = stages["deskew"]
        flat_field = stages["flat_field"]
        restore = stages["adaptive_restore"]
        contrast = stages["clahe"]
        homomorphic = self._build_homomorphic()
        return {
            "no_preprocessing": [],
            "resize_only": [resize],
            "deskew_only": [deskew],
            "flat_field_only": [flat_field],
            "adaptive_restore_only": [restore],
            "contrast_clahe_only": [contrast],
            "homomorphic_only": [homomorphic],
            "full_dip": [resize, deskew, flat_field, restore, contrast],
            "full_dip_without_resize": [deskew, flat_field, restore, contrast],
            "full_dip_without_deskew": [resize, flat_field, restore, contrast],
            "full_dip_without_flat_field": [resize, deskew, restore, contrast],
            "full_dip_without_adaptive_restore": [
                resize,
                deskew,
                flat_field,
                contrast,
            ],
            "full_dip_without_contrast": [resize, deskew, flat_field, restore],
            "full_dip_with_homomorphic": [
                resize,
                deskew,
                homomorphic,
                restore,
                contrast,
            ],
        }

    def build_default_robustness_configs(self) -> dict[str, list[BasePreprocessor]]:
        stages = self._build_demo_stages()
        resize = stages["resize"]
        deskew = stages["deskew"]
        flat_field = stages["flat_field"]
        restore = stages["adaptive_restore"]
        contrast = stages["clahe"]
        homomorphic = self._build_homomorphic()
        wiener = WienerDeblurPreprocessor(
            kernel_size=7,
            angle_deg=0.0,
            noise_ratio_k=0.01,
        )
        return {
            "no_preprocessing": [],
            "full_dip": [resize, deskew, flat_field, restore, contrast],
            "full_dip_with_homomorphic": [
                resize,
                deskew,
                homomorphic,
                restore,
                contrast,
            ],
            "wiener_dip": [resize, deskew, wiener, contrast],
        }

    def _build_demo_stages(self) -> dict[str, BasePreprocessor]:
        return {step.name: step for step in build_default_dip_preprocessors()}

    def _build_homomorphic(self) -> HomomorphicIlluminationPreprocessor:
        return HomomorphicIlluminationPreprocessor(
            gamma_low=0.5,
            gamma_high=1.5,
            cutoff=30.0,
        )

    def build_default_degradations(
        self,
        seed: int = 42,
    ) -> dict[str, DegradationFn]:
        return {
            "clean": lambda image: image.copy(),
            "salt_pepper": lambda image: self._augmentor.add_salt_pepper_noise(
                image,
                amount=0.03,
                seed=seed,
            ),
            "gaussian_noise": lambda image: self._augmentor.add_gaussian_noise(
                image,
                mean=0.0,
                sigma=18.0,
                seed=seed,
            ),
            "motion_blur": lambda image: self._augmentor.add_motion_blur(
                image,
                kernel_size=7,
                angle_deg=0.0,
            ),
            "low_light": lambda image: self._augmentor.adjust_brightness_contrast(
                image,
                alpha=0.55,
                beta=-25.0,
            ),
            "uneven_illumination": lambda image: (
                self._augmentor.add_uneven_illumination(image, strength=0.6)
            ),
            "rotated": lambda image: self._augmentor.rotate(
                image, angle_deg=self._ROTATION_DEGRADATION_DEG
            ),
        }

    def build_default_degradation_geometries(self) -> dict[str, GeometryFn]:
        return {
            "rotated": lambda image_shape: self._augmentor.rotation_transform(
                image_shape, self._ROTATION_DEGRADATION_DEG
            ),
        }

    def run_ablation(
        self,
        images: list[np.ndarray],
        ground_truths: list[list[RecognizedText]],
        configs: dict[str, list[BasePreprocessor]] | None = None,
        degradations: dict[str, DegradationFn] | None = None,
        geometries: dict[str, GeometryFn] | None = None,
    ) -> list[AblationExperimentResult]:
        return self._run_conditions(
            "ablation",
            images,
            ground_truths,
            self.build_default_ablation_configs() if configs is None else configs,
            {"clean": np.copy} if degradations is None else degradations,
            geometries or {},
        )

    def run_robustness(
        self,
        images: list[np.ndarray],
        ground_truths: list[list[RecognizedText]],
        configs: dict[str, list[BasePreprocessor]] | None = None,
        degradations: dict[str, DegradationFn] | None = None,
        seed: int = 42,
        geometries: dict[str, GeometryFn] | None = None,
    ) -> list[AblationExperimentResult]:
        active_degradations = (
            self.build_default_degradations(seed=seed)
            if degradations is None
            else degradations
        )
        active_geometries = (
            self.build_default_degradation_geometries()
            if geometries is None and degradations is None
            else dict(geometries or {})
        )
        return self._run_conditions(
            "robustness",
            images,
            ground_truths,
            self.build_default_robustness_configs() if configs is None else configs,
            active_degradations,
            active_geometries,
        )

    def _run_conditions(
        self,
        experiment_type: str,
        images: list[np.ndarray],
        ground_truths: list[list[RecognizedText]],
        configs: dict[str, list[BasePreprocessor]],
        degradations: dict[str, DegradationFn],
        geometries: dict[str, GeometryFn],
    ) -> list[AblationExperimentResult]:
        self._validate_inputs(images, ground_truths)
        results: list[AblationExperimentResult] = []
        for condition_name, transform in degradations.items():
            degraded_images = [transform(image) for image in images]
            geometry = geometries.get(condition_name)
            degradation_transforms = [
                None if geometry is None else geometry(image.shape[:2])
                for image in images
            ]
            for variant_name, preprocessors in configs.items():
                results.append(
                    self._evaluate_variant(
                        experiment_type=experiment_type,
                        variant_name=variant_name,
                        condition_name=condition_name,
                        preprocessors=preprocessors,
                        images=degraded_images,
                        ground_truths=ground_truths,
                        degradation_transforms=degradation_transforms,
                    )
                )
        return results

    def export_csv(
        self,
        results: list[AblationExperimentResult],
        output_path: Path,
    ) -> Path:
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(self._CSV_HEADERS)
            for item in results:
                metrics = item.metrics
                writer.writerow(
                    [
                        item.experiment_type,
                        item.variant_name,
                        item.condition_name,
                        f"{metrics.precision:.4f}",
                        f"{metrics.recall:.4f}",
                        f"{metrics.f1_score:.4f}",
                        f"{metrics.mean_iou:.4f}",
                        f"{metrics.mean_average_precision:.4f}",
                        f"{metrics.word_accuracy:.4f}",
                        f"{metrics.character_error_rate:.4f}",
                        f"{metrics.word_error_rate:.4f}",
                        f"{metrics.end_to_end_cer:.4f}",
                        f"{metrics.map_at_75:.4f}",
                        f"{metrics.map_50_95:.4f}",
                        f"{metrics.fps:.2f}",
                        f"{item.avg_latency_ms:.2f}",
                    ]
                )
        return target

    def _validate_inputs(
        self,
        images: list[np.ndarray],
        ground_truths: list[list[RecognizedText]],
    ) -> None:
        if not images:
            raise ValueError("images must not be empty")
        if len(images) != len(ground_truths):
            raise ValueError(
                "images and ground_truths must have identical lengths, "
                f"got {len(images)} and {len(ground_truths)}"
            )
        for image in images:
            validate_image(image)

    def _evaluate_variant(
        self,
        experiment_type: str,
        variant_name: str,
        condition_name: str,
        preprocessors: list[BasePreprocessor],
        images: list[np.ndarray],
        ground_truths: list[list[RecognizedText]],
        degradation_transforms: list[np.ndarray | None],
    ) -> AblationExperimentResult:
        pipeline = TextDetectionOCRPipeline(
            preprocessors=preprocessors,
            detector=self._detector,
            recognizer=self._recognizer,
            roi_preprocessors=self._roi_preprocessors,
            roi_padding_px=self._roi_padding_px,
            ocr_skip_stages=DEFAULT_OCR_SKIP_STAGES,
        )
        predictions: list[list[RecognizedText]] = []
        latencies_ms: list[float] = []
        for image, degradation_transform in zip(
            images, degradation_transforms, strict=True
        ):
            result = pipeline.run(image)
            source_transform = compose_transforms(
                degradation_transform, result.source_to_preprocessed
            )
            predictions.append(
                merge_into_text_lines(
                    map_detections_to_source_frame(
                        result.detections,
                        source_transform,
                        (image.shape[1], image.shape[0]),
                    )
                )
            )
            latencies_ms.append(result.elapsed_ms)

        line_ground_truths = [merge_into_text_lines(items) for items in ground_truths]
        metrics = self._evaluator.evaluate(
            predictions, line_ground_truths, latencies_ms
        )
        avg_latency = float(sum(latencies_ms) / len(latencies_ms))
        return AblationExperimentResult(
            experiment_type=experiment_type,
            variant_name=variant_name,
            condition_name=condition_name,
            metrics=metrics,
            avg_latency_ms=avg_latency,
        )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run DIP ablation and degradation robustness experiments"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument(
        "--cnn-weights", type=Path, default=Path("outputs/best_text_cnn.pth")
    )
    parser.add_argument("--tesseract-cmd", type=str, default=None)
    parser.add_argument("--language", type=str, default="eng")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ablation"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=CONDITION_NAMES,
        default=None,
        help="Degradations for both experiments; "
        "by default ablation uses clean images and robustness uses all",
    )
    parser.add_argument(
        "--detection-only",
        action="store_true",
        help="Skip OCR and measure detection only",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    from src.app.worker import resolve_tesseract_cmd
    from src.detection import HybridCNNTextDetector, build_text_proposal_detector
    from src.evaluation.benchmark import DetectionOnlyRecognizer
    from src.evaluation.dataset import (
        ICDAR2015DatasetLoader,
        annotations_to_ground_truths,
    )
    from src.evaluation.metrics import OCREvaluator
    from src.recognition import TesseractTextRecognizer, resolve_ocr_language

    args = build_arg_parser().parse_args(argv)
    if not args.dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")

    loader = ICDAR2015DatasetLoader()
    samples = loader.load_multiple([(args.dataset_dir.name, args.dataset_dir)])
    if args.max_samples is not None:
        samples = samples[: args.max_samples]
    if not samples:
        raise ValueError(f"No samples found in {args.dataset_dir}")

    images: list[np.ndarray] = []
    ground_truths: list[list[RecognizedText]] = []
    for sample in samples:
        image = cv2.imread(str(sample.image_path))
        if image is None:
            continue
        images.append(image)
        ground_truths.append(annotations_to_ground_truths(sample.annotations))

    proposal_detector = build_text_proposal_detector()
    detector: BaseTextDetector = (
        HybridCNNTextDetector(
            proposal_detector=proposal_detector,
            weights_path=args.cnn_weights,
            confidence_threshold=0.45,
        )
        if args.cnn_weights is not None and args.cnn_weights.is_file()
        else proposal_detector
    )
    recognizer: BaseTextRecognizer = DetectionOnlyRecognizer()
    if not args.detection_only:
        tesseract_cmd = args.tesseract_cmd or resolve_tesseract_cmd()
        recognizer = TesseractTextRecognizer(
            language=resolve_ocr_language(args.language, tesseract_cmd=tesseract_cmd),
            tesseract_cmd=tesseract_cmd,
            disable_dawg=True,
        )
    runner = AblationRunner(
        detector=detector,
        recognizer=recognizer,
        evaluator=OCREvaluator(iou_threshold=0.5),
    )

    degradations = runner.build_default_degradations(seed=args.seed)
    geometries = runner.build_default_degradation_geometries()
    ablation_results = runner.run_ablation(
        images,
        ground_truths,
        degradations={
            name: degradations[name] for name in args.conditions or ["clean"]
        },
        geometries=geometries,
    )
    robustness_results = runner.run_robustness(
        images,
        ground_truths,
        degradations={
            name: degradations[name] for name in args.conditions or degradations
        },
        geometries=geometries,
    )
    ablation_csv = runner.export_csv(
        ablation_results, args.output_dir / "ablation_results.csv"
    )
    robustness_csv = runner.export_csv(
        robustness_results, args.output_dir / "robustness_results.csv"
    )
    print(f"Exported {ablation_csv} ({len(ablation_results)} rows)")
    print(f"Exported {robustness_csv} ({len(robustness_results)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
