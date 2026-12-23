import csv
import importlib.util
import tempfile
import unittest
from itertools import permutations
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.core.interfaces import BaseTextDetector, BaseTextRecognizer
from src.core.models import BoundingBox, EvaluationMetrics, RecognizedText
from src.evaluation.benchmark import (
    BenchmarkRunner,
    build_classical_detector_pipelines,
    build_default_benchmark_pipelines,
)
from src.evaluation.benchmark import (
    main as benchmark_main,
)
from src.evaluation.dataset import (
    DatasetSample,
    TextAnnotation,
    annotations_to_ground_truths,
)
from src.evaluation.metrics import (
    OCREvaluator,
    compute_box_iou,
    compute_cer,
    compute_wer,
    levenshtein_distance,
    merge_into_text_lines,
)
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline
from src.preprocessing.presets import (
    DEFAULT_OCR_SKIP_STAGES,
    build_default_dip_preprocessors,
)
from tests.test_core import ShiftPreprocessor

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _StubDetector(BaseTextDetector):
    def __init__(self, detector_name: str, boxes: list[BoundingBox]) -> None:
        self._name = detector_name
        self._boxes = boxes

    @property
    def name(self) -> str:
        return self._name

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        return list(self._boxes)


class _StubRecognizer(BaseTextRecognizer):
    def __init__(self, mapping: dict[int, tuple[str, float]]) -> None:
        self._mapping = mapping
        self._calls = 0

    @property
    def name(self) -> str:
        return "stub_ocr"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        result = self._mapping.get(self._calls, ("", 0.0))
        self._calls += 1
        return result


def _make_sample(
    root: Path, stem: str, annotations: list[TextAnnotation]
) -> DatasetSample:
    image = np.full((120, 240, 3), 240, dtype=np.uint8)
    for ann in annotations:
        cv2.rectangle(
            image,
            (ann.box.x_min, ann.box.y_min),
            (ann.box.x_max, ann.box.y_max),
            (20, 20, 20),
            2,
        )
    image_path = root / f"{stem}.png"
    cv2.imwrite(str(image_path), image)
    return DatasetSample(
        image_path=image_path,
        gt_path=None,
        split="test",
        width=240,
        height=120,
        extension=".png",
        annotations=annotations,
        source="icdar2015",
    )


class OCREvaluatorTests(unittest.TestCase):
    def test_edit_distance_cer_and_wer_calculations(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertAlmostEqual(compute_cer("HELLO", "hello"), 0.0, places=5)
        self.assertAlmostEqual(compute_cer("helo", "hello"), 0.2, places=5)
        self.assertAlmostEqual(
            compute_wer("good morning", "good evening"), 0.5, places=5
        )
        self.assertAlmostEqual(compute_cer("", ""), 0.0, places=5)
        self.assertAlmostEqual(compute_wer("extra", ""), 1.0, places=5)

    def test_evaluate_perfect_predictions_returns_unit_scores(self) -> None:
        evaluator = OCREvaluator(iou_threshold=0.5)
        box = BoundingBox(x_min=10, y_min=10, x_max=80, y_max=40, confidence=0.95)
        gt = [[RecognizedText(box=box, text="HCMUTE", confidence=1.0)]]
        pred = [[RecognizedText(box=box, text="hcmute", confidence=0.95)]]

        metrics = evaluator.evaluate(pred, gt, latencies_ms=[20.0])

        self.assertIsInstance(metrics, EvaluationMetrics)
        self.assertAlmostEqual(metrics.precision, 1.0, places=5)
        self.assertAlmostEqual(metrics.recall, 1.0, places=5)
        self.assertAlmostEqual(metrics.f1_score, 1.0, places=5)
        self.assertAlmostEqual(metrics.mean_iou, 1.0, places=5)
        self.assertAlmostEqual(metrics.mean_average_precision, 1.0, places=5)
        self.assertAlmostEqual(metrics.word_accuracy, 1.0, places=5)
        self.assertAlmostEqual(metrics.character_error_rate, 0.0, places=5)
        self.assertAlmostEqual(metrics.word_error_rate, 0.0, places=5)
        self.assertAlmostEqual(metrics.fps, 50.0, places=5)

    def test_evaluate_handles_false_positives_misses_and_illegible_gt(self) -> None:
        evaluator = OCREvaluator(iou_threshold=0.5, ignore_illegible=True)
        gt_box_1 = BoundingBox(x_min=10, y_min=10, x_max=60, y_max=40)
        gt_box_2 = BoundingBox(x_min=80, y_min=10, x_max=140, y_max=40)
        gt_illegible = BoundingBox(x_min=150, y_min=10, x_max=190, y_max=40)
        pred_tp = BoundingBox(x_min=12, y_min=10, x_max=60, y_max=40, confidence=0.9)
        pred_fp = BoundingBox(x_min=10, y_min=70, x_max=60, y_max=100, confidence=0.6)

        gt = [
            [
                RecognizedText(box=gt_box_1, text="HELLO", confidence=1.0),
                RecognizedText(box=gt_box_2, text="WORLD", confidence=1.0),
                RecognizedText(box=gt_illegible, text="###", confidence=1.0),
            ]
        ]
        pred = [
            [
                RecognizedText(box=pred_tp, text="HELO", confidence=0.9),
                RecognizedText(box=pred_fp, text="NOISE", confidence=0.6),
            ]
        ]

        metrics = evaluator.evaluate(pred, gt, latencies_ms=[100.0])

        self.assertAlmostEqual(metrics.precision, 0.5, places=5)
        self.assertAlmostEqual(metrics.recall, 0.5, places=5)
        self.assertAlmostEqual(metrics.f1_score, 0.5, places=5)
        self.assertGreater(metrics.mean_iou, 0.8)
        self.assertAlmostEqual(metrics.word_accuracy, 0.0, places=5)
        self.assertAlmostEqual(metrics.character_error_rate, 0.2, places=5)
        self.assertAlmostEqual(metrics.word_error_rate, 1.0, places=5)
        self.assertAlmostEqual(compute_box_iou(gt_box_1, pred_fp), 0.0, places=5)

    def test_end_to_end_cer_counts_missed_and_spurious_text(self) -> None:
        evaluator = OCREvaluator(iou_threshold=0.5)
        gt_box_1 = BoundingBox(x_min=10, y_min=10, x_max=60, y_max=40)
        gt_box_2 = BoundingBox(x_min=80, y_min=10, x_max=140, y_max=40)
        pred_tp = BoundingBox(x_min=12, y_min=10, x_max=60, y_max=40, confidence=0.9)
        pred_fp = BoundingBox(x_min=10, y_min=70, x_max=60, y_max=100, confidence=0.6)
        gt = [
            [
                RecognizedText(box=gt_box_1, text="HELLO", confidence=1.0),
                RecognizedText(box=gt_box_2, text="WORLD", confidence=1.0),
            ]
        ]
        pred = [
            [
                RecognizedText(box=pred_tp, text="HELO", confidence=0.9),
                RecognizedText(box=pred_fp, text="NOISE", confidence=0.6),
            ]
        ]

        metrics = evaluator.evaluate(pred, gt, latencies_ms=[100.0])

        self.assertAlmostEqual(metrics.character_error_rate, 0.2, places=5)
        self.assertAlmostEqual(metrics.end_to_end_cer, 1.1, places=5)

    def test_end_to_end_cer_is_zero_for_perfect_predictions(self) -> None:
        box = BoundingBox(x_min=10, y_min=10, x_max=80, y_max=40, confidence=0.9)
        gt = [[RecognizedText(box=box, text="HCMUTE", confidence=1.0)]]
        pred = [[RecognizedText(box=box, text="hcmute", confidence=0.9)]]

        metrics = OCREvaluator().evaluate(pred, gt, latencies_ms=[10.0])

        self.assertAlmostEqual(metrics.end_to_end_cer, 0.0, places=5)

    def test_map_sweep_penalises_loose_boxes(self) -> None:
        gt_box = BoundingBox(x_min=0, y_min=0, x_max=100, y_max=10)
        loose_box = BoundingBox(x_min=0, y_min=0, x_max=68, y_max=10, confidence=0.9)
        gt = [[RecognizedText(box=gt_box, text="A", confidence=1.0)]]
        pred = [[RecognizedText(box=loose_box, text="A", confidence=0.9)]]

        metrics = OCREvaluator(iou_threshold=0.5).evaluate(pred, gt, [10.0])

        self.assertAlmostEqual(metrics.mean_average_precision, 1.0, places=5)
        self.assertAlmostEqual(metrics.map_at_75, 0.0, places=5)
        self.assertAlmostEqual(metrics.map_50_95, 0.4, places=5)

    def _map_of_single_box_images(
        self, scored_hits: list[tuple[float, bool]]
    ) -> tuple[float, float, float]:
        gt_box = BoundingBox(x_min=0, y_min=0, x_max=50, y_max=20)
        gt = [[RecognizedText(box=gt_box, text="A", confidence=1.0)]] * len(scored_hits)
        pred = []
        for confidence, is_hit in scored_hits:
            y_min = 0 if is_hit else 60
            box = BoundingBox(
                x_min=0, y_min=y_min, x_max=50, y_max=y_min + 20, confidence=confidence
            )
            pred.append([RecognizedText(box=box, text="A", confidence=confidence)])
        metrics = OCREvaluator().evaluate(pred, gt, [])
        return metrics.mean_average_precision, metrics.map_at_75, metrics.map_50_95

    def test_map_ignores_image_order_when_confidences_tie(self) -> None:
        images = [(1.0, True), (1.0, False), (1.0, True)]

        for order in permutations(images):
            with self.subTest(order=order):
                for value in self._map_of_single_box_images(list(order)):
                    self.assertAlmostEqual(value, 4 / 9)

    def test_map_without_ties_scores_every_box_separately(self) -> None:
        images = [(0.9, True), (0.8, False), (0.7, True)]

        for value in self._map_of_single_box_images(images):
            self.assertAlmostEqual(value, 5 / 9)

    def test_prediction_on_illegible_region_is_not_a_false_positive(self) -> None:
        legible = BoundingBox(x_min=0, y_min=0, x_max=50, y_max=20, confidence=0.9)
        illegible = BoundingBox(x_min=100, y_min=0, x_max=150, y_max=20, confidence=0.8)
        gt = [
            [
                RecognizedText(box=legible, text="HELLO", confidence=1.0),
                RecognizedText(box=illegible, text="###", confidence=1.0),
            ]
        ]
        pred = [
            [
                RecognizedText(box=legible, text="HELLO", confidence=0.9),
                RecognizedText(box=illegible, text="SMUDGE", confidence=0.8),
            ]
        ]

        ignoring = OCREvaluator().evaluate(pred, gt, [10.0])
        strict = OCREvaluator(ignore_illegible=False).evaluate(pred, gt, [10.0])

        self.assertAlmostEqual(ignoring.precision, 1.0)
        self.assertAlmostEqual(ignoring.recall, 1.0)
        self.assertAlmostEqual(ignoring.map_50_95, 1.0)
        self.assertAlmostEqual(ignoring.end_to_end_cer, 0.0)
        self.assertGreater(strict.end_to_end_cer, 0.0)

    def test_box_without_transcription_counts_for_detection_only(self) -> None:
        with_text = BoundingBox(x_min=0, y_min=0, x_max=50, y_max=20, confidence=0.9)
        without_text = BoundingBox(
            x_min=100, y_min=0, x_max=150, y_max=20, confidence=0.8
        )
        gt = [
            [
                RecognizedText(box=with_text, text="HELLO", confidence=1.0),
                RecognizedText(box=without_text, text="", confidence=1.0),
            ]
        ]
        pred = [
            [
                RecognizedText(box=with_text, text="HELLO", confidence=0.9),
                RecognizedText(box=without_text, text="WORLD", confidence=0.8),
            ]
        ]

        metrics = OCREvaluator().evaluate(pred, gt, [10.0])

        self.assertAlmostEqual(metrics.precision, 1.0)
        self.assertAlmostEqual(metrics.recall, 1.0)
        self.assertAlmostEqual(metrics.word_accuracy, 1.0)
        self.assertAlmostEqual(metrics.character_error_rate, 0.0)
        self.assertAlmostEqual(metrics.end_to_end_cer, 0.0)

    def _run_benchmark_main_on_ten_images(
        self, extra_args: list[str]
    ) -> list[DatasetSample]:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            (root / "images").mkdir()
            (root / "gt").mkdir()
            for index in range(10):
                image = np.full((40, 80, 3), 200, dtype=np.uint8)
                cv2.imwrite(str(root / "images" / f"img_{index}.png"), image)
                (root / "gt" / f"gt_img_{index}.txt").write_text(
                    "5,5,60,5,60,25,5,25,WORD\n", encoding="utf-8"
                )
            with (
                patch(
                    "src.evaluation.benchmark.build_default_benchmark_pipelines",
                    return_value={},
                ),
                patch(
                    "src.evaluation.benchmark.BenchmarkRunner.run_suite",
                    return_value=[],
                ) as run_suite,
            ):
                exit_code = benchmark_main(["--dataset-dir", str(root), *extra_args])

        self.assertEqual(exit_code, 0)
        return run_suite.call_args.kwargs["samples"]

    def test_benchmark_main_splits_dataset_dir_with_project_configs(self) -> None:
        evaluated = self._run_benchmark_main_on_ten_images([])

        self.assertEqual(len(evaluated), 2)
        self.assertEqual({sample.split for sample in evaluated}, {"test"})

    def test_benchmark_main_scores_every_image_of_a_held_out_folder(self) -> None:
        evaluated = self._run_benchmark_main_on_ten_images(["--full-test-set"])

        self.assertEqual(
            {sample.image_path.name for sample in evaluated},
            {f"img_{index}.png" for index in range(10)},
        )
        self.assertEqual({sample.split for sample in evaluated}, {"test"})

    def test_benchmark_main_rejects_full_test_set_without_dataset_dir(self) -> None:
        with self.assertRaises(ValueError):
            benchmark_main(["--full-test-set"])

    def test_benchmark_main_refuses_empty_test_split(self) -> None:
        with (
            patch("src.evaluation.benchmark.load_merged_config", return_value={}),
            patch(
                "src.evaluation.benchmark.ICDAR2015DatasetLoader.load_splits_from_config",
                return_value=([object()], [object()], []),
            ),
            self.assertRaises(ValueError),
        ):
            benchmark_main([])

    def test_evaluate_rejects_mismatched_lengths(self) -> None:
        evaluator = OCREvaluator()
        with self.assertRaises(ValueError):
            evaluator.evaluate([], [[]], [])


class TextLineMergingTests(unittest.TestCase):
    def _item(self, text: str, x_min: int, y_min: int, width: int) -> RecognizedText:
        box = BoundingBox(
            x_min=x_min, y_min=y_min, x_max=x_min + width, y_max=y_min + 20
        )
        return RecognizedText(box=box, text=text, confidence=0.5)

    def test_neighbouring_words_become_one_line_in_reading_order(self) -> None:
        merged = merge_into_text_lines(
            [self._item("WORLD", 60, 2, 50), self._item("HELLO", 0, 0, 50)]
        )

        self.assertEqual([item.text for item in merged], ["HELLO WORLD"])
        self.assertEqual(merged[0].box.as_xyxy(), (0, 0, 110, 22))

    def test_separate_columns_and_rows_stay_apart(self) -> None:
        items = [
            self._item("LEFT", 0, 0, 50),
            self._item("RIGHT", 71, 0, 50),
            self._item("BELOW", 0, 22, 50),
        ]

        merged = merge_into_text_lines(items)

        self.assertCountEqual(
            [item.text for item in merged], ["LEFT", "RIGHT", "BELOW"]
        )

    def test_illegible_words_merge_only_with_each_other(self) -> None:
        merged = merge_into_text_lines(
            [
                self._item("NAME", 0, 0, 50),
                self._item("###", 55, 0, 50),
                self._item("###", 110, 0, 50),
            ]
        )

        self.assertEqual([item.text for item in merged], ["NAME", "###"])
        self.assertEqual(merged[1].box.as_xyxy(), (55, 0, 160, 20))

    def test_annotations_marked_illegible_become_ignored_regions(self) -> None:
        box = BoundingBox(x_min=0, y_min=0, x_max=50, y_max=20)
        items = annotations_to_ground_truths(
            [
                TextAnnotation(box=box, transcription="OK", legible=True),
                TextAnnotation(box=box, transcription="", legible=True),
                TextAnnotation(box=box, transcription="", legible=False),
            ]
        )

        self.assertEqual([item.text for item in items], ["OK", "", "###"])


class BenchmarkRunnerTests(unittest.TestCase):
    def test_line_detection_is_scored_against_word_level_annotations(self) -> None:
        words = [
            TextAnnotation(
                box=BoundingBox(x_min=x_min, y_min=20, x_max=x_min + 50, y_max=45),
                transcription=text,
                legible=text != "###",
            )
            for text, x_min in (("HCM", 10), ("UTE", 70), ("###", 170))
        ]
        line_box = BoundingBox(x_min=10, y_min=20, x_max=120, y_max=45, confidence=0.9)
        with tempfile.TemporaryDirectory() as tmp_dir:
            pipeline = TextDetectionOCRPipeline(
                preprocessors=[],
                detector=_StubDetector("line_det", [line_box, words[2].box]),
                recognizer=_StubRecognizer({0: ("HCM UTE", 0.9), 1: ("X", 0.2)}),
            )
            result = BenchmarkRunner().evaluate_pipeline(
                "line", pipeline, [_make_sample(Path(tmp_dir), "words", words)]
            )

        self.assertAlmostEqual(result.metrics.f1_score, 1.0)
        self.assertAlmostEqual(result.metrics.end_to_end_cer, 0.0)
        self.assertEqual(result.sample_records[0].ground_truth_count, 1)

    def test_east_benchmark_runs_at_document_resolution(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            model_path = Path(tmp_dir) / "east.pb"
            model_path.write_bytes(b"stub")
            with patch("src.detection.east_pretrained.cv2.dnn.readNet"):
                pipelines = build_default_benchmark_pipelines(
                    east_model_path=model_path
                )

        detector = pipelines["4_dip_east_pretrained"]._detector
        self.assertGreaterEqual(detector._input_width, 960)
        self.assertEqual(detector._input_width, detector._input_height)

    def test_benchmark_runner_exports_comparison_csv_and_case_visuals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            box_1 = BoundingBox(x_min=15, y_min=20, x_max=95, y_max=55)
            box_2 = BoundingBox(x_min=110, y_min=20, x_max=200, y_max=55)
            samples = [
                _make_sample(
                    root,
                    "sample_good",
                    [TextAnnotation(box=box_1, transcription="HCMUTE", legible=True)],
                ),
                _make_sample(
                    root,
                    "sample_hard",
                    [TextAnnotation(box=box_2, transcription="DIP2026", legible=True)],
                ),
            ]

            strong_pipeline = TextDetectionOCRPipeline(
                preprocessors=[],
                detector=_StubDetector("strong_det", [box_1]),
                recognizer=_StubRecognizer({0: ("HCMUTE", 0.96), 1: ("WRONG", 0.55)}),
            )
            weak_pipeline = TextDetectionOCRPipeline(
                preprocessors=[],
                detector=_StubDetector("weak_det", []),
                recognizer=_StubRecognizer({}),
            )

            runner = BenchmarkRunner(evaluator=OCREvaluator(iou_threshold=0.5))
            output_dir = root / "benchmark_out"
            results = runner.run_suite(
                pipelines={
                    "strong_cfg": strong_pipeline,
                    "weak_cfg": weak_pipeline,
                },
                samples=samples,
                output_dir=output_dir,
                num_visual_cases=1,
            )

            self.assertEqual(len(results), 2)
            csv_path = output_dir / "benchmark_comparison.csv"
            self.assertTrue(csv_path.is_file())
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]["config_name"], "strong_cfg")
            self.assertGreater(float(rows[0]["f1_score"]), float(rows[1]["f1_score"]))
            visual_files = list((output_dir / "cases").glob("*.png"))
            self.assertGreaterEqual(len(visual_files), 2)

    def test_build_default_benchmark_pipelines_includes_baseline_and_dip_classical(
        self,
    ) -> None:
        pipelines = build_default_benchmark_pipelines()
        self.assertIn("1_classical_baseline", pipelines)
        self.assertIn("2_dip_classical", pipelines)
        self.assertEqual(len(pipelines), 2)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_benchmark_pipelines_report_missing_cnn_weights(self) -> None:
        with self.assertRaises(FileNotFoundError):
            build_default_benchmark_pipelines(cnn_weights_path=Path("missing.pth"))

    def test_benchmark_pipelines_report_missing_east_model(self) -> None:
        with self.assertRaises(FileNotFoundError):
            build_default_benchmark_pipelines(east_model_path=Path("missing.pb"))

    def test_classical_detector_comparison_varies_only_the_detector(self) -> None:
        pipelines = build_classical_detector_pipelines()
        self.assertEqual(
            list(pipelines),
            [
                "sobel_otsu",
                "sobel_isodata",
                "canny",
                "morph_gradient_otsu",
                "morph_gradient_isodata",
            ],
        )
        detector_names = {item._detector.name for item in pipelines.values()}
        self.assertEqual(len(detector_names), len(pipelines))
        for pipeline in pipelines.values():
            self.assertEqual(pipeline._preprocessors, [])

    def test_detector_comparison_csv_reports_only_detection_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            box = BoundingBox(x_min=15, y_min=20, x_max=95, y_max=55)
            sample = _make_sample(
                root,
                "sample",
                [TextAnnotation(box=box, transcription="HCMUTE", legible=True)],
            )
            results = BenchmarkRunner().compare_detectors(
                build_classical_detector_pipelines(), [sample], root / "out"
            )
            csv_path = root / "out" / "detector_comparison.csv"
            with csv_path.open("r", encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))

        self.assertEqual(len(results), 5)
        self.assertEqual(
            [row["config_name"] for row in rows],
            list(build_classical_detector_pipelines()),
        )
        self.assertIn("f1_score", rows[0])
        self.assertNotIn("cer", rows[0])

    def test_benchmark_main_compares_detectors_without_ocr(self) -> None:
        with (
            patch("src.evaluation.benchmark.load_merged_config", return_value={}),
            patch(
                "src.evaluation.benchmark.ICDAR2015DatasetLoader.load_splits_from_config",
                return_value=([], [], [object()]),
            ),
            patch(
                "src.evaluation.benchmark.BenchmarkRunner.compare_detectors",
                return_value=[],
            ) as compare_detectors,
            patch("src.evaluation.benchmark.BenchmarkRunner.run_suite") as run_suite,
        ):
            exit_code = benchmark_main(["--compare-detectors"])

        self.assertEqual(exit_code, 0)
        compare_detectors.assert_called_once()
        run_suite.assert_not_called()

    def test_dip_benchmark_pipeline_uses_same_chain_as_demo_app(self) -> None:
        pipeline = build_default_benchmark_pipelines()["2_dip_classical"]

        self.assertEqual(
            [step.name for step in pipeline._preprocessors],
            [step.name for step in build_default_dip_preprocessors()],
        )
        self.assertEqual(pipeline._ocr_skip_stages, frozenset(DEFAULT_OCR_SKIP_STAGES))

    def test_benchmark_scores_detections_in_source_frame_after_geometry_steps(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            gt_box = BoundingBox(x_min=15, y_min=20, x_max=95, y_max=55)
            sample = _make_sample(
                Path(tmp_dir),
                "shifted",
                [TextAnnotation(box=gt_box, transcription="HCMUTE", legible=True)],
            )
            shifted_box = BoundingBox(x_min=35, y_min=20, x_max=115, y_max=55)
            pipeline = TextDetectionOCRPipeline(
                preprocessors=[ShiftPreprocessor(20)],
                detector=_StubDetector("shift_det", [shifted_box]),
                recognizer=_StubRecognizer({0: ("HCMUTE", 0.9)}),
            )

            result = BenchmarkRunner(
                evaluator=OCREvaluator(iou_threshold=0.5)
            ).evaluate_pipeline("shifted", pipeline, [sample])

            record = result.sample_records[0]
            self.assertAlmostEqual(record.f1_score, 1.0)
            self.assertEqual(record.predictions[0].box.as_xyxy(), gt_box.as_xyxy())
