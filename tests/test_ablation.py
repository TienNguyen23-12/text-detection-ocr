import csv
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.core.interfaces import BaseEvaluator, BaseTextDetector, BaseTextRecognizer
from src.core.models import BoundingBox, EvaluationMetrics, RecognizedText
from src.detection import TextRegionCNN
from src.evaluation.ablation import (
    CONDITION_NAMES,
    AblationExperimentResult,
    AblationRunner,
)
from src.evaluation.ablation import main as ablation_main
from src.evaluation.metrics import OCREvaluator
from src.preprocessing import (
    ClaheContrastPreprocessor,
    DocumentAugmentor,
    MedianDenoisePreprocessor,
)
from src.preprocessing.presets import build_default_dip_preprocessors
from tests.test_core import ShiftPreprocessor

HAS_TORCH = importlib.util.find_spec("torch") is not None


class StubTextDetector(BaseTextDetector):
    @property
    def name(self) -> str:
        return "stub_detector"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        height, width = image.shape[:2]
        return [
            BoundingBox(
                x_min=10,
                y_min=10,
                x_max=max(20, width - 10),
                y_max=max(20, height - 10),
                confidence=0.95,
            )
        ]


class StubTextRecognizer(BaseTextRecognizer):
    @property
    def name(self) -> str:
        return "stub_recognizer"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        return (
            ("HCMUTE", 0.92)
            if roi_image.size > 0 and roi_image.dtype == np.uint8
            else ("", 0.1)
        )


class StubEvaluator(BaseEvaluator):
    @property
    def name(self) -> str:
        return "stub_evaluator"

    def evaluate(
        self,
        predictions: list[list[RecognizedText]],
        ground_truths: list[list[RecognizedText]],
        latencies_ms: list[float],
    ) -> EvaluationMetrics:
        matched = sum(
            1
            for pred_list, gt_list in zip(predictions, ground_truths, strict=True)
            if pred_list and gt_list and pred_list[0].text == gt_list[0].text
        )
        total = max(1, len(ground_truths))
        ratio = matched / total
        avg_ms = max(0.001, sum(latencies_ms) / max(1, len(latencies_ms)))
        return EvaluationMetrics(
            precision=ratio,
            recall=ratio,
            f1_score=ratio,
            mean_iou=0.85,
            word_accuracy=ratio,
            character_error_rate=1.0 - ratio,
            fps=1000.0 / avg_ms,
            mean_average_precision=ratio,
            word_error_rate=1.0 - ratio,
        )


class AblationRunnerTests(unittest.TestCase):
    def _create_sample_batch(
        self,
    ) -> tuple[list[np.ndarray], list[list[RecognizedText]]]:
        image = np.full((64, 160, 3), 230, dtype=np.uint8)
        cv2.putText(
            image,
            "HCMUTE",
            (16, 44),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (25, 25, 25),
            2,
        )
        gt = [
            RecognizedText(
                box=BoundingBox(x_min=10, y_min=10, x_max=150, y_max=54),
                text="HCMUTE",
                confidence=1.0,
            )
        ]
        return [image], [gt]

    def _create_runner(self) -> AblationRunner:
        return AblationRunner(
            detector=StubTextDetector(),
            recognizer=StubTextRecognizer(),
            evaluator=StubEvaluator(),
        )

    def test_run_ablation_covers_default_dip_variants(self) -> None:
        runner = self._create_runner()
        images, ground_truths = self._create_sample_batch()

        results = runner.run_ablation(images, ground_truths)
        expected_variants = set(runner.build_default_ablation_configs().keys())

        self.assertEqual(len(results), len(expected_variants))
        self.assertEqual({item.variant_name for item in results}, expected_variants)
        for item in results:
            self.assertIsInstance(item, AblationExperimentResult)
            self.assertEqual(item.experiment_type, "ablation")
            self.assertEqual(item.condition_name, "clean")
            self.assertGreaterEqual(item.avg_latency_ms, 0.0)
            self.assertAlmostEqual(item.metrics.f1_score, 1.0)

    def test_run_robustness_evaluates_all_degradation_conditions(self) -> None:
        runner = self._create_runner()
        images, ground_truths = self._create_sample_batch()
        custom_configs = {
            "no_preprocessing": [],
            "median_clahe": [
                MedianDenoisePreprocessor(kernel_size=3),
                ClaheContrastPreprocessor(clip_limit=2.0, tile_grid_size=(4, 4)),
            ],
        }

        results = runner.run_robustness(
            images,
            ground_truths,
            configs=custom_configs,
            seed=7,
        )
        expected_conditions = {
            "clean",
            "salt_pepper",
            "gaussian_noise",
            "motion_blur",
            "low_light",
            "uneven_illumination",
            "rotated",
        }
        self.assertEqual(len(results), len(expected_conditions) * len(custom_configs))
        self.assertEqual({item.condition_name for item in results}, expected_conditions)
        self.assertTrue(all(item.experiment_type == "robustness" for item in results))

    def test_ablation_configs_run_under_requested_degradations(self) -> None:
        class MarkDetector(BaseTextDetector):
            @property
            def name(self) -> str:
                return "mark_detector"

            def detect(self, image: np.ndarray) -> list[BoundingBox]:
                rows, columns = np.nonzero(image[:, :, 0] < 128)
                return [
                    BoundingBox(
                        x_min=int(columns.min()),
                        y_min=int(rows.min()),
                        x_max=int(columns.max()) + 1,
                        y_max=int(rows.max()) + 1,
                    )
                ]

        runner = AblationRunner(
            detector=MarkDetector(),
            recognizer=StubTextRecognizer(),
            evaluator=OCREvaluator(iou_threshold=0.5),
        )
        image = np.full((200, 300, 3), 255, dtype=np.uint8)
        image[40:80, 200:240] = 0
        mark = RecognizedText(
            box=BoundingBox(x_min=200, y_min=40, x_max=240, y_max=80),
            text="HCMUTE",
            confidence=1.0,
        )
        degradations = runner.build_default_degradations()

        results = runner.run_ablation(
            [image],
            [[mark]],
            configs={"no_preprocessing": []},
            degradations={name: degradations[name] for name in ("clean", "rotated")},
            geometries=runner.build_default_degradation_geometries(),
        )

        self.assertEqual(
            [(item.experiment_type, item.condition_name) for item in results],
            [("ablation", "clean"), ("ablation", "rotated")],
        )
        for item in results:
            self.assertAlmostEqual(item.metrics.f1_score, 1.0)

    def _run_ablation_main(self, extra_args: list[str]) -> dict[str, set[str]]:
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "images").mkdir()
            (root / "gt").mkdir()
            images, _ = self._create_sample_batch()
            cv2.imwrite(str(root / "images" / "img_0.png"), images[0])
            (root / "gt" / "gt_img_0.txt").write_text(
                "10,10,150,10,150,54,10,54,HCMUTE\n", encoding="utf-8"
            )
            weights_path = root / "weights.pth"
            torch.save(TextRegionCNN(input_size=(32, 64)).state_dict(), weights_path)
            args = ["--dataset-dir", str(root), "--output-dir", str(root / "out")]
            args += ["--cnn-weights", str(weights_path), "--detection-only"]
            with patch(
                "src.recognition.TesseractTextRecognizer",
                side_effect=AssertionError("OCR must stay off"),
            ):
                self.assertEqual(ablation_main([*args, *extra_args]), 0)
            conditions: dict[str, set[str]] = {}
            for name in ("ablation", "robustness"):
                csv_path = root / "out" / f"{name}_results.csv"
                with csv_path.open(encoding="utf-8", newline="") as handle:
                    conditions[name] = {
                        row["condition_name"] for row in csv.DictReader(handle)
                    }
            return conditions

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_main_measures_ablation_on_clean_images_by_default(self) -> None:
        conditions = self._run_ablation_main([])

        self.assertEqual(conditions["ablation"], {"clean"})
        self.assertEqual(len(conditions["robustness"]), 7)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_main_limits_both_experiments_to_selected_conditions(self) -> None:
        conditions = self._run_ablation_main(["--conditions", "clean", "rotated"])

        self.assertEqual(conditions["ablation"], {"clean", "rotated"})
        self.assertEqual(conditions["robustness"], {"clean", "rotated"})

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_main_reports_missing_cnn_weights(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self._run_ablation_main(["--cnn-weights", "missing_weights.pth"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_main_rejects_unknown_condition_name(self) -> None:
        with self.assertRaises(SystemExit):
            self._run_ablation_main(["--conditions", "foggy"])

    def test_condition_names_match_default_degradations(self) -> None:
        self.assertEqual(
            tuple(self._create_runner().build_default_degradations()), CONDITION_NAMES
        )

    def test_default_configs_reuse_demo_chain_stages(self) -> None:
        runner = self._create_runner()
        ablation = runner.build_default_ablation_configs()
        robustness = runner.build_default_robustness_configs()

        def stage_names(chain: list) -> list[str]:
            return [step.name for step in chain]

        demo_names = [step.name for step in build_default_dip_preprocessors()]
        self.assertEqual(demo_names[0], "resize")
        self.assertEqual(stage_names(ablation["full_dip"]), demo_names)
        self.assertEqual(stage_names(robustness["full_dip"]), demo_names)
        self.assertEqual(
            stage_names(ablation["full_dip_without_contrast"]),
            ["resize", "deskew", "flat_field", "adaptive_restore"],
        )
        self.assertEqual(
            stage_names(ablation["full_dip_without_flat_field"]),
            ["resize", "deskew", "adaptive_restore", "clahe"],
        )
        self.assertEqual(
            stage_names(ablation["full_dip_with_homomorphic"]),
            ["resize", "deskew", "homomorphic", "adaptive_restore", "clahe"],
        )
        self.assertEqual(stage_names(ablation["resize_only"]), ["resize"])
        self.assertEqual(
            stage_names(ablation["full_dip_without_resize"]), demo_names[1:]
        )
        self.assertIn("full_dip_with_homomorphic", robustness)
        for chain in (*ablation.values(), *robustness.values()):
            self.assertTrue(
                {"unsharp_mask", "highboost"}.isdisjoint(stage_names(chain))
            )
            self.assertFalse(
                any(name.startswith("adaptive_median") for name in stage_names(chain))
            )

    def test_uneven_illumination_rejects_invalid_strength(self) -> None:
        image = np.full((8, 8), 100, dtype=np.uint8)
        augmentor = DocumentAugmentor()
        with self.assertRaises(ValueError):
            augmentor.add_uneven_illumination(image, strength=0.0)
        with self.assertRaises(ValueError):
            augmentor.add_uneven_illumination(image, strength=1.0)

    def test_uneven_illumination_degradation_shades_gradually(self) -> None:
        runner = self._create_runner()
        image = np.full((60, 120, 3), 200, dtype=np.uint8)

        shaded = runner.build_default_degradations()["uneven_illumination"](image)

        self.assertEqual(shaded.dtype, np.uint8)
        self.assertEqual(shaded.shape, image.shape)
        self.assertEqual(int(shaded[0, 0, 0]), 200)
        self.assertLess(int(shaded[-1, -1, 0]), 100)
        self.assertGreater(int(shaded[30, 60, 0]), int(shaded[-1, -1, 0]))

    def test_ablation_scores_boxes_in_source_frame_after_geometry_steps(self) -> None:
        class ShiftedDetector(BaseTextDetector):
            @property
            def name(self) -> str:
                return "shifted_detector"

            def detect(self, image: np.ndarray) -> list[BoundingBox]:
                return [BoundingBox(x_min=15, y_min=10, x_max=155, y_max=54)]

        runner = AblationRunner(
            detector=ShiftedDetector(),
            recognizer=StubTextRecognizer(),
            evaluator=OCREvaluator(iou_threshold=0.5),
        )
        images, ground_truths = self._create_sample_batch()

        results = runner.run_ablation(
            images, ground_truths, configs={"shift": [ShiftPreprocessor(5)]}
        )

        self.assertAlmostEqual(results[0].metrics.f1_score, 1.0)

    def test_ablation_scores_line_detection_against_word_annotations(self) -> None:
        runner = AblationRunner(
            detector=StubTextDetector(),
            recognizer=StubTextRecognizer(),
            evaluator=OCREvaluator(iou_threshold=0.5),
        )
        images, _ = self._create_sample_batch()
        words = [
            RecognizedText(
                box=BoundingBox(x_min=x_min, y_min=10, x_max=x_min + 60, y_max=54),
                text=text,
                confidence=1.0,
            )
            for text, x_min in (("HCM", 10), ("UTE", 90))
        ]

        results = runner.run_ablation(images, [words], configs={"none": []})

        self.assertAlmostEqual(results[0].metrics.f1_score, 1.0)

    def test_default_rotation_geometry_matches_rotated_degradation(self) -> None:
        runner = self._create_runner()
        image = np.full((120, 200, 3), 255, dtype=np.uint8)
        image[29:35, 149:155] = 0

        rotated = runner.build_default_degradations()["rotated"](image)
        transform = runner.build_default_degradation_geometries()["rotated"](
            image.shape[:2]
        )
        mapped = transform @ np.array([152.0, 32.0, 1.0])

        self.assertLess(int(rotated[round(mapped[1]), round(mapped[0]), 0]), 128)

    def test_export_csv_writes_expected_headers_and_rows(self) -> None:
        runner = self._create_runner()
        images, ground_truths = self._create_sample_batch()
        results = runner.run_ablation(
            images,
            ground_truths,
            configs={"no_preprocessing": []},
        )

        with tempfile.TemporaryDirectory() as tmp:
            csv_path = runner.export_csv(results, Path(tmp) / "ablation.csv")
            self.assertTrue(csv_path.is_file())
            with csv_path.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.reader(handle))

        self.assertEqual(len(rows), 2)
        self.assertEqual(
            rows[0][0:3], ["experiment_type", "variant_name", "condition_name"]
        )
        self.assertEqual(rows[1][0:3], ["ablation", "no_preprocessing", "clean"])

    def test_rejects_empty_or_mismatched_inputs(self) -> None:
        runner = self._create_runner()
        images, ground_truths = self._create_sample_batch()

        with self.assertRaises(ValueError):
            runner.run_ablation([], [])
        with self.assertRaises(ValueError):
            runner.run_ablation(images, [])
        with self.assertRaises(ValueError):
            runner.run_robustness([np.array([], dtype=np.uint8)], ground_truths)


if __name__ == "__main__":
    unittest.main()
