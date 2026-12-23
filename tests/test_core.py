import unittest

import cv2
import numpy as np

from src.core.image_utils import (
    bgr_to_hsi,
    bgr_to_rgb,
    compose_transforms,
    crop_bounding_box,
    draw_ocr_overlay,
    ensure_bgr,
    ensure_uint8,
    hsi_to_bgr,
    map_detections_to_source_frame,
    sort_boxes_reading_order,
    to_float32,
    to_grayscale,
    to_homogeneous,
)
from src.core.interfaces import (
    BaseEvaluator,
    BasePreprocessor,
    BaseTextDetector,
    BaseTextRecognizer,
)
from src.core.models import (
    BoundingBox,
    EvaluationMetrics,
    PipelineResult,
    RecognizedText,
)
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline


class InvertPreprocessor(BasePreprocessor):
    @property
    def name(self) -> str:
        return "invert"

    def process(self, image: np.ndarray) -> np.ndarray:
        float_image = to_float32(image)
        return ensure_uint8(255.0 - float_image)


class IdentityPreprocessor(BasePreprocessor):
    @property
    def name(self) -> str:
        return "identity"

    def process(self, image: np.ndarray) -> np.ndarray:
        return image.copy()


class ShiftPreprocessor(BasePreprocessor):
    def __init__(self, shift_x: int) -> None:
        self._shift_x = shift_x

    @property
    def name(self) -> str:
        return "shift"

    def process(self, image: np.ndarray) -> np.ndarray:
        return self.process_with_transform(image)[0]

    def process_with_transform(
        self, image: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray | None]:
        matrix = np.array(
            [[1.0, 0.0, float(self._shift_x)], [0.0, 1.0, 0.0]], dtype=np.float64
        )
        height, width = image.shape[:2]
        shifted = cv2.warpAffine(
            image, matrix, (width, height), borderMode=cv2.BORDER_REPLICATE
        )
        return shifted, to_homogeneous(matrix)


class StubDetector(BaseTextDetector):
    @property
    def name(self) -> str:
        return "stub_detector"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        return [
            BoundingBox(x_min=10, y_min=10, x_max=50, y_max=30, confidence=0.95),
            BoundingBox(x_min=200, y_min=200, x_max=220, y_max=220, confidence=0.80),
        ]


class EmptyDetector(BaseTextDetector):
    @property
    def name(self) -> str:
        return "empty_detector"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        return []


class StubRecognizer(BaseTextRecognizer):
    @property
    def name(self) -> str:
        return "stub_recognizer"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        mean_value = int(np.mean(roi_image))
        return f"VAL_{mean_value}", 0.9


class DummyEvaluator(BaseEvaluator):
    @property
    def name(self) -> str:
        return "dummy_evaluator"

    def evaluate(
        self,
        predictions: list[list[RecognizedText]],
        ground_truths: list[list[RecognizedText]],
        latencies_ms: list[float],
    ) -> EvaluationMetrics:
        return EvaluationMetrics(
            precision=0.8,
            recall=0.75,
            f1_score=0.774,
            mean_iou=0.7,
            word_accuracy=0.85,
            character_error_rate=0.05,
            fps=12.5,
        )


class ImageUtilsTests(unittest.TestCase):
    def test_to_float32_and_ensure_uint8_clamp_bounds(self) -> None:
        raw = np.array([[-10.5, 0.0, 127.6, 300.2]], dtype=np.float64)
        float_img = to_float32(raw)
        self.assertEqual(float_img.dtype, np.float32)

        clamped = ensure_uint8(float_img)
        self.assertEqual(clamped.dtype, np.uint8)
        np.testing.assert_array_equal(
            clamped,
            np.array([[0, 0, 128, 255]], dtype=np.uint8),
        )

    def test_to_grayscale_and_bgr_to_rgb_preserve_shapes(self) -> None:
        bgr = np.zeros((16, 24, 3), dtype=np.uint8)
        bgr[:, :, 0] = 50
        bgr[:, :, 2] = 200

        gray = to_grayscale(bgr)
        self.assertEqual(gray.shape, (16, 24))
        self.assertEqual(gray.dtype, np.uint8)

        already_gray = to_grayscale(gray)
        np.testing.assert_array_equal(already_gray, gray)

        rgb = bgr_to_rgb(bgr)
        self.assertEqual(rgb.shape, (16, 24, 3))
        self.assertEqual(int(rgb[0, 0, 0]), 200)
        self.assertEqual(int(rgb[0, 0, 2]), 50)

        gray_to_rgb = bgr_to_rgb(gray)
        self.assertEqual(gray_to_rgb.shape, (16, 24, 3))

        bgra = np.zeros((16, 24, 4), dtype=np.uint8)
        bgra[:, :, 0] = 30
        bgra[:, :, 3] = 255
        self.assertEqual(ensure_bgr(bgra).shape, (16, 24, 3))
        self.assertEqual(to_grayscale(bgra).shape, (16, 24))
        self.assertEqual(bgr_to_rgb(bgra).shape, (16, 24, 3))

    def test_bgr_hsi_round_trip_preserves_colors_and_extremes(self) -> None:
        sample = np.array(
            [
                [[0, 0, 0], [255, 255, 255], [128, 128, 128]],
                [[0, 0, 255], [0, 255, 0], [255, 0, 0]],
                [[40, 120, 210], [190, 80, 30], [70, 200, 150]],
            ],
            dtype=np.uint8,
        )
        hue, saturation, intensity = bgr_to_hsi(sample)
        reconstructed = hsi_to_bgr(hue, saturation, intensity)

        self.assertEqual(reconstructed.shape, sample.shape)
        self.assertEqual(reconstructed.dtype, np.uint8)
        self.assertLessEqual(
            int(
                np.max(np.abs(reconstructed.astype(np.int16) - sample.astype(np.int16)))
            ),
            1,
        )

    def test_crop_bounding_box_clamps_and_handles_out_of_bounds(self) -> None:
        image = np.arange(100 * 80 * 3, dtype=np.uint8).reshape((100, 80, 3))
        valid_box = BoundingBox(x_min=-5, y_min=10, x_max=30, y_max=40, confidence=0.9)
        cropped = crop_bounding_box(image, valid_box, padding=2)
        self.assertIsNotNone(cropped)
        self.assertEqual(cropped.shape, (34, 32, 3))

        outside_box = BoundingBox(
            x_min=200, y_min=200, x_max=220, y_max=220, confidence=0.5
        )
        self.assertIsNone(crop_bounding_box(image, outside_box))

        asym_box = BoundingBox(x_min=20, y_min=20, x_max=40, y_max=30, confidence=0.9)
        asym_crop = crop_bounding_box(image, asym_box, padding_x=4, padding_y=2)
        self.assertIsNotNone(asym_crop)
        self.assertEqual(asym_crop.shape, (14, 28, 3))

    def test_draw_ocr_overlay_does_not_mutate_source(self) -> None:
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        items = [
            RecognizedText(
                box=BoundingBox(x_min=5, y_min=15, x_max=40, y_max=35, confidence=0.92),
                text="TEST",
                confidence=0.92,
            )
        ]
        rendered = draw_ocr_overlay(image, items)
        rendered_index = draw_ocr_overlay(image, items, label_mode="index")
        rendered_none = draw_ocr_overlay(image, items, label_mode="none")
        self.assertEqual(rendered.shape, image.shape)
        self.assertEqual(rendered_index.shape, image.shape)
        self.assertEqual(rendered_none.shape, image.shape)
        self.assertEqual(int(image.sum()), 0)
        self.assertGreater(int(rendered.sum()), 0)
        self.assertGreater(int(rendered_index.sum()), 0)
        with self.assertRaises(ValueError):
            draw_ocr_overlay(image, items, label_mode="invalid")

    def test_sort_boxes_reading_order_handles_row_jitter_left_to_right(self) -> None:
        boxes = [
            BoundingBox(x_min=260, y_min=28, x_max=340, y_max=58, confidence=0.9),
            BoundingBox(x_min=40, y_min=95, x_max=140, y_max=125, confidence=0.8),
            BoundingBox(x_min=40, y_min=33, x_max=110, y_max=63, confidence=0.95),
            BoundingBox(x_min=220, y_min=90, x_max=310, y_max=122, confidence=0.85),
            BoundingBox(x_min=135, y_min=30, x_max=215, y_max=60, confidence=0.92),
        ]
        ordered = sort_boxes_reading_order(boxes)
        self.assertEqual(
            [(box.x_min, box.y_min) for box in ordered],
            [(40, 33), (135, 30), (260, 28), (40, 95), (220, 90)],
        )


class FrameTransformTests(unittest.TestCase):
    def test_compose_transforms_chains_in_application_order_and_skips_none(
        self,
    ) -> None:
        first = to_homogeneous(np.array([[1.0, 0.0, 5.0], [0.0, 1.0, 0.0]]))
        second = to_homogeneous(np.array([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]))

        self.assertIsNone(compose_transforms(None, None))
        np.testing.assert_allclose(compose_transforms(first, None), first)
        np.testing.assert_allclose(compose_transforms(None, second), second)
        np.testing.assert_allclose(
            compose_transforms(first, second) @ np.array([1.0, 1.0, 1.0]),
            np.array([12.0, 2.0, 1.0]),
        )

    def test_map_detections_to_source_frame_inverts_translation_and_clips(
        self,
    ) -> None:
        transform = to_homogeneous(np.array([[1.0, 0.0, 10.0], [0.0, 1.0, 5.0]]))
        detections = [
            RecognizedText(
                box=BoundingBox(x_min=30, y_min=25, x_max=70, y_max=45),
                text="A",
                confidence=0.9,
            ),
            RecognizedText(
                box=BoundingBox(x_min=0, y_min=0, x_max=8, y_max=4),
                text="OUT",
                confidence=0.8,
            ),
        ]

        mapped = map_detections_to_source_frame(detections, transform, (100, 80))

        self.assertEqual([item.text for item in mapped], ["A"])
        self.assertEqual(mapped[0].box.as_xyxy(), (20, 20, 60, 40))
        self.assertAlmostEqual(mapped[0].confidence, 0.9)
        self.assertEqual(
            map_detections_to_source_frame(detections, None, (100, 80)), detections
        )

    def test_map_detections_to_source_frame_inverts_quarter_turn_rotation(
        self,
    ) -> None:
        forward = to_homogeneous(cv2.getRotationMatrix2D((100.0, 100.0), 90.0, 1.0))
        source_box = BoundingBox(x_min=40, y_min=30, x_max=120, y_max=50)
        corners = np.array(
            [[40.0, 30.0, 1.0], [120.0, 30.0, 1.0], [120.0, 50.0, 1.0]]
        ).T
        rotated = (forward @ corners)[:2]
        rotated_box = BoundingBox(
            x_min=round(float(rotated[0].min())),
            y_min=round(float(rotated[1].min())),
            x_max=round(float(rotated[0].max())),
            y_max=round(float(rotated[1].max())),
        )
        detection = RecognizedText(box=rotated_box, text="R", confidence=1.0)

        mapped = map_detections_to_source_frame([detection], forward, (200, 200))

        self.assertEqual(mapped[0].box.as_xyxy(), source_box.as_xyxy())


class CoreContractsAndPipelineTests(unittest.TestCase):
    def test_bounding_box_validation_and_derived_properties(self) -> None:
        box = BoundingBox(x_min=10, y_min=20, x_max=50, y_max=40, confidence=0.88)
        self.assertEqual(box.width, 40)
        self.assertEqual(box.height, 20)
        self.assertEqual(box.area, 800)
        self.assertEqual(box.as_xyxy(), (10, 20, 50, 40))

        with self.assertRaises(ValueError):
            BoundingBox(x_min=50, y_min=20, x_max=10, y_max=40, confidence=0.5)

        with self.assertRaises(ValueError):
            BoundingBox(x_min=10, y_min=20, x_max=50, y_max=40, confidence=1.5)

    def test_pipeline_runs_end_to_end_with_artifacts_and_skips_oob_roi(self) -> None:
        image = np.full((60, 80, 3), 100, dtype=np.uint8)
        pipeline = TextDetectionOCRPipeline(
            preprocessors=[InvertPreprocessor()],
            detector=StubDetector(),
            recognizer=StubRecognizer(),
            roi_preprocessors=[InvertPreprocessor()],
            roi_padding_px=2,
        )
        result = pipeline.run(image)

        self.assertIsInstance(result, PipelineResult)
        self.assertEqual(len(result.artifacts), 3)
        self.assertEqual(result.artifacts[0].stage_name, "preprocess:invert")
        self.assertEqual(result.artifacts[1].stage_name, "roi_0:invert")
        self.assertEqual(result.artifacts[2].stage_name, "detection:stub_detector")
        self.assertEqual(len(result.detections), 1)
        self.assertEqual(result.detections[0].text, "VAL_100")
        self.assertEqual(int(result.artifacts[2].image[0, 0, 0]), 155)
        self.assertGreaterEqual(result.elapsed_ms, 0.0)

    def test_pipeline_marks_preprocess_stages_that_leave_image_unchanged(
        self,
    ) -> None:
        image = np.full((40, 40, 3), 100, dtype=np.uint8)
        for skip_stages in ((), ("invert",)):
            pipeline = TextDetectionOCRPipeline(
                preprocessors=[InvertPreprocessor(), IdentityPreprocessor()],
                detector=EmptyDetector(),
                recognizer=StubRecognizer(),
                ocr_skip_stages=skip_stages,
            )
            artifacts = {
                artifact.stage_name: artifact
                for artifact in pipeline.run(image).artifacts
            }

            self.assertEqual(artifacts["preprocess:invert"].metadata["unchanged"], 0)
            self.assertEqual(artifacts["preprocess:identity"].metadata["unchanged"], 1)

    def test_pipeline_returns_empty_detections_when_none_found(self) -> None:
        image = np.zeros((40, 40, 3), dtype=np.uint8)
        pipeline = TextDetectionOCRPipeline(
            preprocessors=[],
            detector=EmptyDetector(),
            recognizer=StubRecognizer(),
        )
        result = pipeline.run(image)
        self.assertEqual(result.detections, [])
        self.assertEqual(len(result.artifacts), 1)

    def test_pipeline_rejects_empty_image(self) -> None:
        pipeline = TextDetectionOCRPipeline(
            preprocessors=[],
            detector=EmptyDetector(),
            recognizer=StubRecognizer(),
        )
        with self.assertRaises(ValueError):
            pipeline.run(np.array([], dtype=np.uint8))

    def test_evaluator_returns_metrics(self) -> None:
        evaluator = DummyEvaluator()
        metrics = evaluator.evaluate([], [], [])
        self.assertAlmostEqual(metrics.f1_score, 0.774)
        self.assertAlmostEqual(metrics.fps, 12.5)
        self.assertAlmostEqual(metrics.mean_average_precision, 0.0)
        self.assertAlmostEqual(metrics.word_error_rate, 0.0)

    def test_pipeline_ocr_skip_stages_keeps_geometry_but_skips_contrast_for_ocr(
        self,
    ) -> None:
        class AddTenPreprocessor(BasePreprocessor):
            def __init__(self, stage_name: str, delta: int) -> None:
                self._stage_name = stage_name
                self._delta = delta

            @property
            def name(self) -> str:
                return self._stage_name

            def process(self, image: np.ndarray) -> np.ndarray:
                return ensure_uint8(to_float32(image) + self._delta)

        image = np.full((60, 80, 3), 100, dtype=np.uint8)
        pipeline = TextDetectionOCRPipeline(
            preprocessors=[
                AddTenPreprocessor("deskew", 10),
                AddTenPreprocessor("adaptive_restore", 20),
                AddTenPreprocessor("clahe", 30),
            ],
            detector=StubDetector(),
            recognizer=StubRecognizer(),
            ocr_skip_stages=("adaptive_restore", "clahe"),
        )
        result = pipeline.run(image)
        self.assertEqual(int(result.preprocessed_image[0, 0, 0]), 160)
        self.assertEqual(result.detections[0].text, "VAL_110")

    def test_pipeline_composes_geometry_transforms_from_preprocessors(self) -> None:
        image = np.full((60, 80, 3), 100, dtype=np.uint8)
        expected = to_homogeneous(np.array([[1.0, 0.0, 12.0], [0.0, 1.0, 0.0]]))

        for skip_stages in ((), ("invert",)):
            pipeline = TextDetectionOCRPipeline(
                preprocessors=[
                    ShiftPreprocessor(5),
                    InvertPreprocessor(),
                    ShiftPreprocessor(7),
                ],
                detector=EmptyDetector(),
                recognizer=StubRecognizer(),
                ocr_skip_stages=skip_stages,
            )
            result = pipeline.run(image)
            np.testing.assert_allclose(result.source_to_preprocessed, expected)

    def test_pipeline_reports_no_transform_without_geometric_preprocessors(
        self,
    ) -> None:
        pipeline = TextDetectionOCRPipeline(
            preprocessors=[InvertPreprocessor()],
            detector=EmptyDetector(),
            recognizer=StubRecognizer(),
        )
        result = pipeline.run(np.full((40, 40, 3), 100, dtype=np.uint8))
        self.assertIsNone(result.source_to_preprocessed)


if __name__ == "__main__":
    unittest.main()
