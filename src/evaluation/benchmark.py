import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.core.image_utils import draw_ocr_overlay, map_detections_to_source_frame
from src.core.interfaces import BasePreprocessor, BaseTextRecognizer
from src.core.models import EvaluationMetrics, RecognizedText
from src.detection import (
    ClassicalMorphologyTextDetector,
    OpenCVEastTextDetector,
    build_text_proposal_detector,
)
from src.evaluation.dataset import (
    DatasetSample,
    ICDAR2015DatasetLoader,
    annotations_to_ground_truths,
)
from src.evaluation.metrics import (
    OCREvaluator,
    is_illegible,
    merge_into_text_lines,
)
from src.pipeline.config_loader import load_merged_config
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline
from src.preprocessing.presets import (
    DEFAULT_OCR_SKIP_STAGES,
    build_default_dip_preprocessors,
)
from src.recognition import TesseractTextRecognizer, resolve_ocr_language

EAST_INPUT_SIZE = 1280
FULL_TEST_SET_SPLIT = {
    "split_mode": "direct",
    "train_ratio": 0.0,
    "val_ratio": 0.0,
    "test_ratio": 1.0,
}


@dataclass(frozen=True)
class SampleEvaluationRecord:
    image_path: Path
    source: str
    f1_score: float
    mean_iou: float
    word_accuracy: float
    character_error_rate: float
    elapsed_ms: float
    prediction_count: int
    ground_truth_count: int
    predictions: list[RecognizedText]
    ground_truths: list[RecognizedText]


@dataclass(frozen=True)
class BenchmarkRunResult:
    config_name: str
    sample_count: int
    metrics: EvaluationMetrics
    sample_records: list[SampleEvaluationRecord]


def build_default_benchmark_pipelines(
    cnn_weights_path: Path | None = None,
    east_model_path: Path | None = None,
    tesseract_cmd: str | None = None,
    language: str = "eng",
) -> dict[str, TextDetectionOCRPipeline]:
    resolved_language = resolve_ocr_language(
        preferred=language,
        tesseract_cmd=tesseract_cmd,
    )
    recognizer = TesseractTextRecognizer(
        language=resolved_language,
        tesseract_cmd=tesseract_cmd,
        disable_dawg=True,
    )
    roi_enhancers: list[BasePreprocessor] = []

    pipelines: dict[str, TextDetectionOCRPipeline] = {
        "1_classical_baseline": TextDetectionOCRPipeline(
            preprocessors=[],
            detector=ClassicalMorphologyTextDetector(),
            recognizer=recognizer,
        ),
        "2_dip_classical": TextDetectionOCRPipeline(
            preprocessors=build_default_dip_preprocessors(),
            detector=ClassicalMorphologyTextDetector(),
            recognizer=recognizer,
            roi_padding_x=6,
            roi_padding_y=4,
            ocr_skip_stages=DEFAULT_OCR_SKIP_STAGES,
        ),
    }

    if cnn_weights_path is not None and Path(cnn_weights_path).is_file():
        from src.detection import HybridCNNTextDetector

        proposal_detector = build_text_proposal_detector()
        pipelines["3_dip_hybrid_cnn"] = TextDetectionOCRPipeline(
            preprocessors=build_default_dip_preprocessors(),
            detector=HybridCNNTextDetector(
                proposal_detector=proposal_detector,
                weights_path=cnn_weights_path,
                confidence_threshold=0.45,
            ),
            recognizer=recognizer,
            roi_preprocessors=roi_enhancers,
            roi_padding_x=6,
            roi_padding_y=4,
            ocr_skip_stages=DEFAULT_OCR_SKIP_STAGES,
        )

    if east_model_path is not None and Path(east_model_path).is_file():
        pipelines["4_dip_east_pretrained"] = TextDetectionOCRPipeline(
            preprocessors=build_default_dip_preprocessors(),
            detector=OpenCVEastTextDetector(
                model_path=east_model_path,
                input_width=EAST_INPUT_SIZE,
                input_height=EAST_INPUT_SIZE,
            ),
            recognizer=recognizer,
            roi_preprocessors=roi_enhancers,
            roi_padding_x=6,
            roi_padding_y=4,
            ocr_skip_stages=DEFAULT_OCR_SKIP_STAGES,
        )

    return pipelines


class DetectionOnlyRecognizer(BaseTextRecognizer):
    @property
    def name(self) -> str:
        return "detection_only"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        return ("", 0.0)


def build_classical_detector_pipelines() -> dict[str, TextDetectionOCRPipeline]:
    detectors = {
        "sobel_otsu": ClassicalMorphologyTextDetector(edge_method="sobel"),
        "sobel_isodata": ClassicalMorphologyTextDetector(
            edge_method="sobel", threshold_method="isodata"
        ),
        "canny": ClassicalMorphologyTextDetector(edge_method="canny"),
        "morph_gradient_otsu": ClassicalMorphologyTextDetector(
            edge_method="morph_gradient"
        ),
        "morph_gradient_isodata": ClassicalMorphologyTextDetector(
            edge_method="morph_gradient", threshold_method="isodata"
        ),
    }
    return {
        config_name: TextDetectionOCRPipeline(
            preprocessors=[],
            detector=detector,
            recognizer=DetectionOnlyRecognizer(),
        )
        for config_name, detector in detectors.items()
    }


class BenchmarkRunner:
    def __init__(
        self,
        evaluator: OCREvaluator | None = None,
        ignore_illegible: bool = True,
    ) -> None:
        self._evaluator = (
            evaluator
            if evaluator is not None
            else OCREvaluator(iou_threshold=0.5, ignore_illegible=ignore_illegible)
        )

    def evaluate_pipeline(
        self,
        config_name: str,
        pipeline: TextDetectionOCRPipeline,
        samples: list[DatasetSample],
        max_samples: int | None = None,
    ) -> BenchmarkRunResult:
        selected = samples[:max_samples] if max_samples is not None else list(samples)
        if not selected:
            raise ValueError("Cannot evaluate benchmark on empty sample list")

        all_predictions: list[list[RecognizedText]] = []
        all_ground_truths: list[list[RecognizedText]] = []
        latencies_ms: list[float] = []
        records: list[SampleEvaluationRecord] = []

        for sample in selected:
            image = cv2.imread(str(sample.image_path))
            if image is None:
                raise FileNotFoundError(
                    f"Unable to read benchmark image: {sample.image_path}"
                )
            gt_items = merge_into_text_lines(
                annotations_to_ground_truths(sample.annotations)
            )
            result = pipeline.run(image)
            detections = merge_into_text_lines(
                map_detections_to_source_frame(
                    result.detections,
                    result.source_to_preprocessed,
                    (image.shape[1], image.shape[0]),
                )
            )

            sample_metrics = self._evaluator.evaluate(
                [detections], [gt_items], [result.elapsed_ms]
            )
            all_predictions.append(detections)
            all_ground_truths.append(gt_items)
            latencies_ms.append(result.elapsed_ms)
            records.append(
                SampleEvaluationRecord(
                    image_path=sample.image_path,
                    source=sample.source,
                    f1_score=sample_metrics.f1_score,
                    mean_iou=sample_metrics.mean_iou,
                    word_accuracy=sample_metrics.word_accuracy,
                    character_error_rate=sample_metrics.character_error_rate,
                    elapsed_ms=result.elapsed_ms,
                    prediction_count=len(detections),
                    ground_truth_count=sum(not is_illegible(item) for item in gt_items),
                    predictions=detections,
                    ground_truths=gt_items,
                )
            )

        overall_metrics = self._evaluator.evaluate(
            all_predictions, all_ground_truths, latencies_ms
        )
        return BenchmarkRunResult(
            config_name=config_name,
            sample_count=len(selected),
            metrics=overall_metrics,
            sample_records=records,
        )

    def run_suite(
        self,
        pipelines: dict[str, TextDetectionOCRPipeline],
        samples: list[DatasetSample],
        output_dir: Path,
        max_samples: int | None = None,
        num_visual_cases: int = 3,
    ) -> list[BenchmarkRunResult]:
        if not pipelines:
            raise ValueError("pipelines mapping must not be empty")

        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        results: list[BenchmarkRunResult] = []

        for config_name, pipeline in pipelines.items():
            run_result = self.evaluate_pipeline(
                config_name=config_name,
                pipeline=pipeline,
                samples=samples,
                max_samples=max_samples,
            )
            results.append(run_result)
            if num_visual_cases > 0:
                self.save_case_visualizations(
                    run_result=run_result,
                    output_dir=out_dir / "cases",
                    num_cases=num_visual_cases,
                )

        self.save_comparison_csv(results, out_dir / "benchmark_comparison.csv")
        return results

    def compare_detectors(
        self,
        pipelines: dict[str, TextDetectionOCRPipeline],
        samples: list[DatasetSample],
        output_dir: Path,
        max_samples: int | None = None,
    ) -> list[BenchmarkRunResult]:
        results = [
            self.evaluate_pipeline(config_name, pipeline, samples, max_samples)
            for config_name, pipeline in pipelines.items()
        ]
        self.save_detector_csv(results, Path(output_dir) / "detector_comparison.csv")
        return results

    def save_detector_csv(
        self, results: list[BenchmarkRunResult], output_path: Path
    ) -> Path:
        csv_path = Path(output_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "config_name",
                    "sample_count",
                    "precision",
                    "recall",
                    "f1_score",
                    "mean_iou",
                    "mAP",
                    "fps",
                ]
            )
            for item in results:
                m = item.metrics
                writer.writerow(
                    [
                        item.config_name,
                        item.sample_count,
                        f"{m.precision:.6f}",
                        f"{m.recall:.6f}",
                        f"{m.f1_score:.6f}",
                        f"{m.mean_iou:.6f}",
                        f"{m.mean_average_precision:.6f}",
                        f"{m.fps:.4f}",
                    ]
                )
        return csv_path

    def save_comparison_csv(
        self, results: list[BenchmarkRunResult], output_path: Path
    ) -> Path:
        csv_path = Path(output_path)
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "config_name",
                    "sample_count",
                    "precision",
                    "recall",
                    "f1_score",
                    "mean_iou",
                    "mAP",
                    "word_accuracy",
                    "cer",
                    "wer",
                    "end_to_end_cer",
                    "mAP_75",
                    "mAP_50_95",
                    "fps",
                ]
            )
            for item in results:
                m = item.metrics
                writer.writerow(
                    [
                        item.config_name,
                        item.sample_count,
                        f"{m.precision:.6f}",
                        f"{m.recall:.6f}",
                        f"{m.f1_score:.6f}",
                        f"{m.mean_iou:.6f}",
                        f"{m.mean_average_precision:.6f}",
                        f"{m.word_accuracy:.6f}",
                        f"{m.character_error_rate:.6f}",
                        f"{m.word_error_rate:.6f}",
                        f"{m.end_to_end_cer:.6f}",
                        f"{m.map_at_75:.6f}",
                        f"{m.map_50_95:.6f}",
                        f"{m.fps:.4f}",
                    ]
                )
        return csv_path

    def save_case_visualizations(
        self,
        run_result: BenchmarkRunResult,
        output_dir: Path,
        num_cases: int = 3,
    ) -> list[Path]:
        if num_cases <= 0 or not run_result.sample_records:
            return []

        cases_dir = Path(output_dir)
        cases_dir.mkdir(parents=True, exist_ok=True)
        ranked = sorted(
            run_result.sample_records,
            key=lambda item: (
                item.f1_score,
                item.word_accuracy,
                -item.character_error_rate,
            ),
            reverse=True,
        )
        success_records = ranked[:num_cases]
        failure_records = list(reversed(ranked[-num_cases:]))

        saved: list[Path] = []
        for idx, record in enumerate(success_records, start=1):
            path = cases_dir / (
                f"success_{run_result.config_name}_{idx:02d}_{record.image_path.stem}.png"
            )
            saved.append(
                self._render_side_by_side(record, run_result.config_name, path)
            )

        for idx, record in enumerate(failure_records, start=1):
            path = cases_dir / (
                f"failure_{run_result.config_name}_{idx:02d}_{record.image_path.stem}.png"
            )
            saved.append(
                self._render_side_by_side(record, run_result.config_name, path)
            )

        return saved

    def _render_side_by_side(
        self,
        record: SampleEvaluationRecord,
        config_name: str,
        output_path: Path,
    ) -> Path:
        image = cv2.imread(str(record.image_path))
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {record.image_path}")

        gt_canvas = draw_ocr_overlay(image, record.ground_truths)
        pred_canvas = draw_ocr_overlay(image, record.predictions)
        combined = np.hstack([gt_canvas, pred_canvas])

        banner_height = 34
        width = combined.shape[1]
        banner = np.full((banner_height, width, 3), 245, dtype=np.uint8)
        cv2.putText(
            banner,
            f"GT ({record.ground_truth_count} boxes)",
            (10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 130, 0),
            2,
        )
        right_label = (
            f"{config_name} | F1={record.f1_score:.2f} "
            f"| CER={record.character_error_rate:.2f}"
        )
        cv2.putText(
            banner,
            right_label,
            (width // 2 + 10, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (180, 0, 0),
            2,
        )
        stacked = np.vstack([banner, combined])
        cv2.imwrite(str(output_path), stacked)
        return output_path


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark 4 OCR pipeline configurations on test split"
    )
    parser.add_argument(
        "--base-config", type=Path, default=Path("configs/default.yaml")
    )
    parser.add_argument(
        "--override-config", type=Path, default=Path("configs/kaggle.yaml")
    )
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument(
        "--full-test-set",
        action="store_true",
        help="Score every image in --dataset-dir instead of a 20%% split",
    )
    parser.add_argument(
        "--cnn-weights", type=Path, default=Path("outputs/best_text_cnn.pth")
    )
    parser.add_argument(
        "--east-model",
        type=Path,
        default=Path("data/models/frozen_east_text_detection.pb"),
    )
    parser.add_argument("--tesseract-cmd", type=str, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-visual-cases", type=int, default=3)
    parser.add_argument(
        "--compare-detectors",
        action="store_true",
        help="Compare classical edge and threshold methods without OCR",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.full_test_set and args.dataset_dir is None:
        raise ValueError("--full-test-set requires --dataset-dir")
    override_cfg = args.override_config if args.override_config.is_file() else None
    config = load_merged_config(args.base_config, override_config_path=override_cfg)

    loader = ICDAR2015DatasetLoader()
    if args.dataset_dir is not None:
        if not args.dataset_dir.exists():
            raise FileNotFoundError(f"Dataset directory not found: {args.dataset_dir}")
        dataset_entry = {"name": args.dataset_dir.name, "root": str(args.dataset_dir)}
        config = {**config, "datasets": [dataset_entry]}
        if args.full_test_set:
            split_config = {**config.get("dataset", {}), **FULL_TEST_SET_SPLIT}
            config = {**config, "dataset": split_config}

    _, _, test_samples = loader.load_splits_from_config(config)

    if not test_samples:
        raise ValueError(
            "Test split is empty; refusing to benchmark on train/val data. "
            "Add data or adjust dataset split ratios."
        )

    iou_threshold = float(config.get("evaluation", {}).get("iou_threshold", 0.5))
    runner = BenchmarkRunner(evaluator=OCREvaluator(iou_threshold=iou_threshold))
    if args.compare_detectors:
        comparison = runner.compare_detectors(
            pipelines=build_classical_detector_pipelines(),
            samples=test_samples,
            output_dir=args.output_dir,
            max_samples=args.max_samples,
        )
        for res in comparison:
            print(
                f"{res.config_name}: P={res.metrics.precision:.4f}, "
                f"R={res.metrics.recall:.4f}, F1={res.metrics.f1_score:.4f}, "
                f"IoU={res.metrics.mean_iou:.4f}, FPS={res.metrics.fps:.2f}"
            )
        return 0

    from src.app.worker import resolve_tesseract_cmd

    language = str(config.get("recognition", {}).get("language", "eng"))
    tesseract_cmd = args.tesseract_cmd or resolve_tesseract_cmd()
    pipelines = build_default_benchmark_pipelines(
        cnn_weights_path=args.cnn_weights,
        east_model_path=args.east_model,
        tesseract_cmd=tesseract_cmd,
        language=language,
    )
    results = runner.run_suite(
        pipelines=pipelines,
        samples=test_samples,
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        num_visual_cases=args.num_visual_cases,
    )
    for res in results:
        print(
            f"{res.config_name}: F1={res.metrics.f1_score:.4f}, "
            f"mAP={res.metrics.mean_average_precision:.4f}, "
            f"mAP@[.5:.95]={res.metrics.map_50_95:.4f}, "
            f"CER={res.metrics.character_error_rate:.4f}, "
            f"E2E-CER={res.metrics.end_to_end_cer:.4f}, "
            f"FPS={res.metrics.fps:.2f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
