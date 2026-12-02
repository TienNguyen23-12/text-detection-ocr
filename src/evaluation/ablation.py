import csv
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np

from src.core.image_utils import validate_image
from src.core.interfaces import (
    BaseEvaluator,
    BasePreprocessor,
    BaseTextDetector,
    BaseTextRecognizer,
)
from src.core.models import EvaluationMetrics, RecognizedText
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline
from src.preprocessing import (
    AdaptiveMedianDenoisePreprocessor,
    ClaheContrastPreprocessor,
    DeskewPreprocessor,
    DocumentAugmentor,
    HomomorphicIlluminationPreprocessor,
    UnsharpMaskPreprocessor,
    WienerDeblurPreprocessor,
)

DegradationFn = Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True)
class AblationExperimentResult:
    experiment_type: str
    variant_name: str
    condition_name: str
    metrics: EvaluationMetrics
    avg_latency_ms: float


class AblationRunner:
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
        denoise = AdaptiveMedianDenoisePreprocessor(max_kernel_size=7)
        contrast = ClaheContrastPreprocessor(clip_limit=2.0, tile_grid_size=(8, 8))
        homomorphic = HomomorphicIlluminationPreprocessor(
            gamma_low=0.5,
            gamma_high=1.5,
            cutoff=30.0,
        )
        unsharp = UnsharpMaskPreprocessor(sigma=1.0, weight_k=1.0)
        deskew = DeskewPreprocessor(min_angle_deg=0.5, max_angle_deg=45.0)
        return {
            "no_preprocessing": [],
            "denoise_only": [denoise],
            "contrast_clahe_only": [contrast],
            "homomorphic_only": [homomorphic],
            "unsharp_only": [unsharp],
            "deskew_only": [deskew],
            "full_dip": [denoise, contrast, unsharp, deskew],
            "full_dip_without_denoise": [contrast, unsharp, deskew],
            "full_dip_without_contrast": [denoise, unsharp, deskew],
            "full_dip_without_unsharp": [denoise, contrast, deskew],
            "full_dip_without_deskew": [denoise, contrast, unsharp],
        }

    def build_default_robustness_configs(self) -> dict[str, list[BasePreprocessor]]:
        denoise = AdaptiveMedianDenoisePreprocessor(max_kernel_size=7)
        contrast = ClaheContrastPreprocessor(clip_limit=2.0, tile_grid_size=(8, 8))
        unsharp = UnsharpMaskPreprocessor(sigma=1.0, weight_k=1.0)
        deskew = DeskewPreprocessor(min_angle_deg=0.5, max_angle_deg=45.0)
        wiener = WienerDeblurPreprocessor(
            kernel_size=7,
            angle_deg=0.0,
            noise_ratio_k=0.01,
        )
        return {
            "no_preprocessing": [],
            "full_dip": [denoise, contrast, unsharp, deskew],
            "wiener_dip": [wiener, contrast, unsharp, deskew],
        }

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
            "rotated": lambda image: self._augmentor.rotate(image, angle_deg=8.0),
        }

    def run_ablation(
        self,
        images: list[np.ndarray],
        ground_truths: list[list[RecognizedText]],
        configs: dict[str, list[BasePreprocessor]] | None = None,
    ) -> list[AblationExperimentResult]:
        self._validate_inputs(images, ground_truths)
        active_configs = (
            self.build_default_ablation_configs() if configs is None else configs
        )
        results: list[AblationExperimentResult] = []
        for variant_name, preprocessors in active_configs.items():
            results.append(
                self._evaluate_variant(
                    experiment_type="ablation",
                    variant_name=variant_name,
                    condition_name="clean",
                    preprocessors=preprocessors,
                    images=images,
                    ground_truths=ground_truths,
                )
            )
        return results

    def run_robustness(
        self,
        images: list[np.ndarray],
        ground_truths: list[list[RecognizedText]],
        configs: dict[str, list[BasePreprocessor]] | None = None,
        degradations: dict[str, DegradationFn] | None = None,
        seed: int = 42,
    ) -> list[AblationExperimentResult]:
        self._validate_inputs(images, ground_truths)
        active_configs = (
            self.build_default_robustness_configs() if configs is None else configs
        )
        active_degradations = (
            self.build_default_degradations(seed=seed)
            if degradations is None
            else degradations
        )

        results: list[AblationExperimentResult] = []
        for condition_name, transform in active_degradations.items():
            degraded_images = [transform(image) for image in images]
            for variant_name, preprocessors in active_configs.items():
                results.append(
                    self._evaluate_variant(
                        experiment_type="robustness",
                        variant_name=variant_name,
                        condition_name=condition_name,
                        preprocessors=preprocessors,
                        images=degraded_images,
                        ground_truths=ground_truths,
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
    ) -> AblationExperimentResult:
        pipeline = TextDetectionOCRPipeline(
            preprocessors=preprocessors,
            detector=self._detector,
            recognizer=self._recognizer,
            roi_preprocessors=self._roi_preprocessors,
            roi_padding_px=self._roi_padding_px,
        )
        predictions: list[list[RecognizedText]] = []
        latencies_ms: list[float] = []
        for image in images:
            result = pipeline.run(image)
            predictions.append(result.detections)
            latencies_ms.append(result.elapsed_ms)

        metrics = self._evaluator.evaluate(predictions, ground_truths, latencies_ms)
        avg_latency = float(sum(latencies_ms) / len(latencies_ms))
        return AblationExperimentResult(
            experiment_type=experiment_type,
            variant_name=variant_name,
            condition_name=condition_name,
            metrics=metrics,
            avg_latency_ms=avg_latency,
        )
