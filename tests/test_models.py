import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src.core.interfaces import BaseTextDetector
from src.core.models import BoundingBox
from src.detection import (
    ClassicalMorphologyTextDetector,
    HybridCNNTextDetector,
    OpenCVEastTextDetector,
    TextRegionCNN,
    build_text_proposal_detector,
)
from src.detection.machine_codes import remove_matrix_codes
from src.evaluation.metrics import compute_box_iou
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline
from src.recognition import (
    CharacterCNNNet,
    CharacterCNNRecognizer,
    HuMomentsCharacterClassifier,
    TesseractTextRecognizer,
)

HAS_TORCH = importlib.util.find_spec("torch") is not None


class _FakeEastNet:
    def __init__(self, scores: np.ndarray, geometry: np.ndarray) -> None:
        self._scores = scores
        self._geometry = geometry
        self.last_blob_shape: tuple[int, ...] | None = None

    def setInput(self, blob: np.ndarray) -> None:
        self.last_blob_shape = blob.shape

    def forward(self, output_layers: list[str]) -> tuple[np.ndarray, np.ndarray]:
        return self._scores, self._geometry


class ClassicalAndEastDetectorTests(unittest.TestCase):
    def _build_text_scene(self) -> np.ndarray:
        canvas = np.full((160, 320, 3), 245, dtype=np.uint8)
        cv2.putText(
            canvas,
            "HCMUTE",
            (25, 65),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (15, 15, 15),
            3,
        )
        cv2.putText(
            canvas,
            "DIP OCR",
            (40, 125),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (20, 20, 20),
            2,
        )
        return canvas

    def test_classical_detector_finds_text_lines_with_sobel_and_canny(self) -> None:
        scene = self._build_text_scene()
        for edge_method in ("sobel", "canny"):
            detector = ClassicalMorphologyTextDetector(edge_method=edge_method)
            boxes = detector.detect(scene)
            self.assertGreaterEqual(len(boxes), 2)
            for box in boxes:
                self.assertIsInstance(box, BoundingBox)
                self.assertGreater(box.confidence, 0.0)
                self.assertLessEqual(box.confidence, 1.0)

        blank = np.full((120, 240, 3), 255, dtype=np.uint8)
        self.assertEqual(ClassicalMorphologyTextDetector().detect(blank), [])

    def test_default_and_proposal_detectors_keep_long_text_lines(self) -> None:
        canvas = np.full((120, 1190, 3), 245, dtype=np.uint8)
        cv2.putText(
            canvas,
            "PLEASE RETURN ONE SIGNED COPY OF THIS LETTER TO THE OFFICE BY NEXT WEEK",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            1,
        )
        detectors = {
            "default": ClassicalMorphologyTextDetector(),
            "proposal": build_text_proposal_detector(min_letter_height=0),
        }
        for label, detector in detectors.items():
            with self.subTest(detector=label):
                widest = max(
                    (box.width / box.height for box in detector.detect(canvas)),
                    default=0.0,
                )
                self.assertGreater(widest, 42.0)

    def test_proposal_detector_keeps_only_the_line_attached_to_a_paper_edge(
        self,
    ) -> None:
        canvas = np.full((640, 480, 3), 245, dtype=np.uint8)
        cv2.line(canvas, (60, 30), (120, 600), (40, 40, 40), 3)
        cv2.putText(
            canvas,
            "Cashier Nguyen",
            (75, 150),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (20, 20, 20),
            2,
        )

        boxes = build_text_proposal_detector().detect(canvas)

        self.assertEqual(len(boxes), 1)
        self.assertLess(boxes[0].height, 40)
        self.assertTrue(boxes[0].y_min < 145 < boxes[0].y_max)

    def test_proposal_detector_separates_lines_joined_by_thin_strokes(self) -> None:
        canvas = np.full((400, 520, 3), 245, dtype=np.uint8)
        lines = (
            "PLEASE RETURN ONE SIGNED COPY OF THIS FORM",
            "TODAY",
            "PLEASE KEEP THE OTHER COPY FOR YOUR FILES",
            "THANKS",
        )
        baselines = [60 + index * 24 for index in range(len(lines))]
        for text, baseline in zip(lines, baselines, strict=True):
            cv2.putText(
                canvas,
                text,
                (20, baseline),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (20, 20, 20),
                1,
            )
        for baseline in baselines[:-1]:
            for stroke_x in (34, 60):
                cv2.line(
                    canvas,
                    (stroke_x, baseline - 2),
                    (stroke_x + 1, baseline + 14),
                    (20, 20, 20),
                    1,
                )

        boxes = build_text_proposal_detector(min_letter_height=0).detect(canvas)
        lines_per_box = [
            sum(box.y_min < baseline - 5 < box.y_max for baseline in baselines)
            for box in boxes
        ]
        self.assertEqual(lines_per_box, [1, 1, 1, 1])

    def _draw_line(
        self,
        canvas: np.ndarray,
        text: str,
        origin: tuple[int, int],
        scale: float = 0.5,
        thickness: int = 1,
    ) -> None:
        cv2.putText(
            canvas,
            text,
            origin,
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (20, 20, 20),
            thickness,
        )

    def _build_matrix_code(self, module_size: int) -> np.ndarray:
        modules = cv2.QRCodeEncoder.create().encode(
            "https://example.com/invoice/0016100926"
        )
        enlarged = np.kron(modules, np.ones((module_size, module_size)))
        return np.where(enlarged < 128, 20, 245).astype(np.uint8)

    def test_proposal_detector_separates_lines_from_a_matrix_code(self) -> None:
        for module_size in (3, 4):
            with self.subTest(module_size=module_size):
                code = self._build_matrix_code(module_size)
                size = code.shape[0]
                canvas = np.full((size + 80, size + 320, 3), 245, dtype=np.uint8)
                canvas[40 : 40 + size, 40 : 40 + size] = code[..., None]
                baselines = list(range(60, 30 + size, 24))
                for baseline in baselines:
                    self._draw_line(
                        canvas, "PLEASE KEEP THIS COPY", (48 + size, baseline)
                    )
                ink = canvas[:, 41 + size :, 0] < 200
                text_start = 41 + size + int(np.argmax(ink.any(axis=0)))

                boxes = build_text_proposal_detector(min_letter_height=0).detect(canvas)

                lines_per_box = [
                    sum(box.y_min < baseline - 5 < box.y_max for baseline in baselines)
                    for box in boxes
                ]
                self.assertEqual(lines_per_box, [1] * len(baselines))
                for box in boxes:
                    self.assertAlmostEqual(box.x_min, text_start, delta=2)

    def test_proposal_detector_ignores_barcode_and_keeps_its_caption(self) -> None:
        canvas = np.full((300, 520, 3), 245, dtype=np.uint8)
        widths = np.random.default_rng(3).integers(2, 6, size=80)
        edges = 60 + np.concatenate(([0], np.cumsum(widths)))
        for start, end in zip(edges[:-1:2], edges[1::2], strict=True):
            canvas[60:110, start:end] = 20
        self._draw_line(canvas, "0016100926122328936", (110, 150))

        for label, scene in (("dark bars", canvas), ("light bars", 255 - canvas)):
            with self.subTest(polarity=label):
                boxes = build_text_proposal_detector(min_letter_height=0).detect(scene)
                self.assertEqual(len(boxes), 1)
                self.assertTrue(boxes[0].y_min < 145 < boxes[0].y_max)

    def test_proposal_detector_keeps_a_line_of_vertical_letters(self) -> None:
        canvas = np.full((120, 520, 3), 245, dtype=np.uint8)
        self._draw_line(canvas, "1111 1111 1111 IIII 1111", (30, 70), 1.0, 2)

        for label, scene in (("dark text", canvas), ("light text", 255 - canvas)):
            with self.subTest(polarity=label):
                boxes = build_text_proposal_detector(min_letter_height=0).detect(scene)
                self.assertEqual(len(boxes), 1)

    def test_matrix_code_removal_skips_thin_frame_but_not_thin_letters(self) -> None:
        code = self._build_matrix_code(3)[6:-6, 6:-6]
        size = code.shape[0]
        code_end = 40 + size
        text_start = code_end + 10
        scene = np.full((size + 80, size + 200), 245, dtype=np.uint8)
        scene[40:code_end, 40:code_end] = code
        scene[60:70, text_start : text_start + 2] = 170
        scene[60:70, text_start + 5 : text_start + 80] = 170
        framed_scene = scene.copy()
        framed_scene[36 : code_end + 4, code_end + 2 : code_end + 4] = 60
        framed_scene[36 : code_end + 4 : 4, code_end + 2 : code_end + 4] = 245
        text_mask = np.zeros_like(scene)
        text_mask[40:code_end, 40:text_start] = 255
        text_mask[60:70, text_start : text_start + 80] = 255

        scenes = {
            "plain": scene,
            "framed": framed_scene,
            "framed light on dark": 255 - framed_scene,
        }
        for label, gray in scenes.items():
            with self.subTest(scene=label):
                cleaned = remove_matrix_codes(text_mask, gray)
                self.assertFalse(cleaned[60:70, :text_start].any())
                self.assertTrue(cleaned[60:70, text_start : text_start + 80].all())

    def test_matrix_code_removal_keeps_large_heading(self) -> None:
        gray = np.full((200, 900), 245, dtype=np.uint8)
        self._draw_line(gray, "EEEE BBBB", (30, 140), 3.0, 14)
        heading_mask = np.zeros_like(gray)
        heading_mask[60:155, 20:700] = 255

        cleaned = remove_matrix_codes(heading_mask, gray)

        np.testing.assert_array_equal(cleaned, heading_mask)

    def test_morph_gradient_and_isodata_variants_find_text_lines(self) -> None:
        scene = self._build_text_scene()
        variants = (
            ("sobel", "isodata"),
            ("morph_gradient", "otsu"),
            ("morph_gradient", "isodata"),
        )
        for edge_method, threshold_method in variants:
            with self.subTest(edge=edge_method, threshold=threshold_method):
                detector = ClassicalMorphologyTextDetector(
                    edge_method=edge_method, threshold_method=threshold_method
                )
                boxes = detector.detect(scene)
                rows = {round((box.y_min + box.y_max) / 2) // 60 for box in boxes}
                self.assertEqual(rows, {0, 1})

    def test_morph_gradient_responds_to_horizontal_edges_unlike_sobel_x(self) -> None:
        image = np.full((60, 120), 240, dtype=np.uint8)
        image[30:, :] = 20
        gradient = ClassicalMorphologyTextDetector(edge_method="morph_gradient")
        sobel = ClassicalMorphologyTextDetector(edge_method="sobel")
        self.assertGreater(np.count_nonzero(gradient._extract_edge_mask(image)), 0)
        self.assertEqual(np.count_nonzero(sobel._extract_edge_mask(image)), 0)

    def test_classical_detector_name_identifies_threshold_method(self) -> None:
        self.assertEqual(ClassicalMorphologyTextDetector().name, "classical_sobel")
        self.assertEqual(
            ClassicalMorphologyTextDetector(threshold_method="isodata").name,
            "classical_sobel_isodata",
        )

    def test_classical_detector_rejects_unusable_threshold_method(self) -> None:
        with self.assertRaises(ValueError):
            ClassicalMorphologyTextDetector(threshold_method="triangle")
        with self.assertRaises(ValueError):
            ClassicalMorphologyTextDetector(
                edge_method="canny", threshold_method="isodata"
            )

    def _build_receipt_like_scene(self, scale: float) -> np.ndarray:
        canvas = np.full((1000, 640, 3), 245, dtype=np.uint8)
        lines = (
            "SUPERMARKET 189C CONG QUYNH",
            "DT 38325239 FAX 39253859",
            "HOA DON THANH TOAN",
            "BANH QUY BO 2 x 12500 25000",
            "SUA TUOI KHONG DUONG 1 x 31000",
            "NUOC SUOI 500ML 6 x 4500 27000",
            "TONG CONG 83000",
            "TIEN KHACH DUA 100000",
            "TIEN THOI LAI 17000",
            "CAM ON QUY KHACH",
        )
        for index, text in enumerate(lines):
            cv2.putText(
                canvas,
                text,
                (20, 60 + index * 90),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (20, 20, 20),
                2,
            )
        if scale == 1.0:
            return canvas
        return cv2.resize(
            canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

    def _build_blackhat_detector(
        self, **overrides: object
    ) -> ClassicalMorphologyTextDetector:
        return ClassicalMorphologyTextDetector(
            edge_method="blackhat_sobel",
            morph_kernel_size=(15, 1),
            open_kernel_size=(2, 2),
            min_width=5,
            min_height=8,
            min_area=45,
            max_area_ratio=0.35,
            min_aspect_ratio=0.18,
            max_aspect_ratio=40.0,
            suppress_border_lines=True,
            **overrides,
        )

    def test_classical_detector_is_stable_when_image_is_enlarged(self) -> None:
        detector = self._build_blackhat_detector()
        base_scene = self._build_receipt_like_scene(1.0)
        base_boxes = detector.detect(base_scene)
        for scale in (1.5, 2.2):
            scene = self._build_receipt_like_scene(scale)
            boxes = detector.detect(scene)
            self.assertEqual(len(boxes), len(base_boxes))
            for box in boxes:
                self.assertGreaterEqual(box.x_min, 0)
                self.assertGreaterEqual(box.y_min, 0)
                self.assertLessEqual(box.x_max, scene.shape[1])
                self.assertLessEqual(box.y_max, scene.shape[0])
            for expected in base_boxes:
                self.assertTrue(
                    any(
                        abs(box.y_min - expected.y_min * scale) <= 6 * scale
                        and abs(box.x_min - expected.x_min * scale) <= 6 * scale
                        for box in boxes
                    )
                )

    def test_classical_detector_leaves_images_within_reference_size_unscaled(
        self,
    ) -> None:
        scene = self._build_receipt_like_scene(1.0)
        default_boxes = self._build_blackhat_detector().detect(scene)
        unbounded_boxes = self._build_blackhat_detector(
            reference_long_side=10000
        ).detect(scene)
        self.assertEqual(default_boxes, unbounded_boxes)

    def _build_dense_text_scene(self, underlined: bool = False) -> np.ndarray:
        scene = np.full((180, 640), 245, dtype=np.uint8)
        for baseline in range(40, 160, 15):
            cv2.putText(
                scene,
                "INVOICE TOTAL 1250",
                (40, baseline),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                30,
                1,
                cv2.LINE_AA,
            )
            if underlined and baseline < 145:
                cv2.line(scene, (45, baseline + 2), (105, baseline + 2), 30, 1)
        return scene

    def test_proposal_detector_finds_same_lines_for_light_text_on_dark(self) -> None:
        detector = build_text_proposal_detector()
        dark_on_light = self._build_dense_text_scene()
        expected = detector.detect(dark_on_light)
        actual = detector.detect(255 - dark_on_light)
        self.assertEqual(len(expected), 8)
        self.assertEqual(len(actual), 8)
        for box in expected:
            best_iou = max(compute_box_iou(box, other) for other in actual)
            self.assertGreater(best_iou, 0.8)

    def test_proposal_detector_excludes_short_underlines_from_lines(self) -> None:
        boxes = build_text_proposal_detector().detect(
            self._build_dense_text_scene(underlined=True)
        )
        self.assertEqual(len(boxes), 8)
        self.assertLessEqual(max(box.height for box in boxes), 12)

    def test_proposal_detector_enlarges_images_with_tiny_letters(self) -> None:
        base_boxes = build_text_proposal_detector().detect(
            self._build_receipt_like_scene(1.0)
        )
        tiny_scene = self._build_receipt_like_scene(0.3)
        boxes = build_text_proposal_detector().detect(tiny_scene)
        matched = [
            expected
            for expected in base_boxes
            if any(
                compute_box_iou(
                    BoundingBox(
                        x_min=int(expected.x_min * 0.3),
                        y_min=int(expected.y_min * 0.3),
                        x_max=int(expected.x_max * 0.3) + 1,
                        y_max=int(expected.y_max * 0.3) + 1,
                    ),
                    box,
                )
                >= 0.5
                for box in boxes
            )
        ]
        self.assertGreaterEqual(len(matched), len(base_boxes) - 1)
        self.assertTrue(all(box.x_max <= tiny_scene.shape[1] for box in boxes))
        self.assertTrue(all(box.y_max <= tiny_scene.shape[0] for box in boxes))

    def test_proposal_detector_keeps_scale_of_small_image_with_large_letters(
        self,
    ) -> None:
        crop = self._build_receipt_like_scene(1.0)[:400]
        self.assertEqual(
            build_text_proposal_detector().detect(crop),
            build_text_proposal_detector(min_letter_height=0).detect(crop),
        )

    def test_classical_detector_rejects_negative_min_letter_height(self) -> None:
        with self.assertRaises(ValueError):
            ClassicalMorphologyTextDetector(min_letter_height=-1)

    def test_classical_detector_rejects_invalid_reference_long_side(self) -> None:
        with self.assertRaises(ValueError):
            ClassicalMorphologyTextDetector(reference_long_side=0)

    def test_classical_detector_rejects_invalid_params(self) -> None:
        with self.assertRaises(ValueError):
            ClassicalMorphologyTextDetector(edge_method="laplacian")
        with self.assertRaises(ValueError):
            ClassicalMorphologyTextDetector(canny_low=100, canny_high=50)

    def test_classical_detector_suppresses_form_borders_to_isolate_text(self) -> None:
        canvas = np.full((200, 340, 3), 230, dtype=np.uint8)
        cv2.rectangle(canvas, (30, 30), (260, 150), (40, 40, 40), 2)
        cv2.putText(
            canvas,
            "079206016519",
            (36, 66),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
        )
        cv2.putText(
            canvas,
            "Name",
            (36, 118),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            2,
        )
        detector = ClassicalMorphologyTextDetector(
            edge_method="sobel",
            morph_kernel_size=(15, 1),
            open_kernel_size=(2, 2),
            max_aspect_ratio=40.0,
            suppress_border_lines=True,
        )
        boxes = detector.detect(canvas)
        self.assertGreaterEqual(len(boxes), 2)
        self.assertTrue(all(box.height < 60 for box in boxes))

    def test_classical_detector_suppresses_slanted_border_line(self) -> None:
        canvas = np.full((360, 420, 3), 220, dtype=np.uint8)
        cv2.line(canvas, (76, 30), (68, 330), (40, 40, 40), 2)
        cv2.putText(
            canvas,
            "079206016519",
            (84, 110),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            2,
        )
        cv2.putText(
            canvas,
            "2025/10/05",
            (82, 240),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (20, 20, 20),
            2,
        )
        detector = ClassicalMorphologyTextDetector(
            edge_method="sobel",
            morph_kernel_size=(15, 1),
            open_kernel_size=(2, 2),
            max_aspect_ratio=40.0,
            suppress_border_lines=True,
        )
        boxes = detector.detect(canvas)
        self.assertGreaterEqual(len(boxes), 2)
        self.assertTrue(all(box.height < 60 for box in boxes))

    def test_tophat_sobel_detects_both_bold_banner_and_faint_body_text(self) -> None:
        canvas = np.full((360, 480, 3), 255, dtype=np.uint8)
        canvas[:110, :] = (135, 125, 20)
        cv2.putText(
            canvas,
            "Invoice",
            (24, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3,
        )
        cv2.putText(
            canvas,
            "DESCRIPTION",
            (40, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (150, 150, 150),
            2,
        )
        cv2.putText(
            canvas,
            "Item 1",
            (40, 280),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (145, 145, 145),
            2,
        )
        detector = ClassicalMorphologyTextDetector(
            edge_method="tophat_sobel",
            morph_kernel_size=(15, 1),
            open_kernel_size=(2, 2),
            min_width=16,
            min_height=8,
            min_area=100,
            max_aspect_ratio=40.0,
            suppress_border_lines=True,
        )
        boxes = detector.detect(canvas)
        self.assertTrue(any(box.y_min < 110 for box in boxes))
        self.assertTrue(any(box.y_min > 150 for box in boxes))

    def test_sobel_stretched_handles_two_tone_invoice_and_horizontal_rules(
        self,
    ) -> None:
        invoice = np.full((360, 480, 3), 255, dtype=np.uint8)
        invoice[:110, :] = (135, 125, 20)
        cv2.putText(
            invoice,
            "Invoice",
            (24, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (255, 255, 255),
            3,
        )
        cv2.putText(
            invoice,
            "DESCRIPTION",
            (40, 210),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (150, 150, 150),
            2,
        )
        detector = ClassicalMorphologyTextDetector(
            edge_method="sobel_stretched",
            morph_kernel_size=(15, 1),
            open_kernel_size=(2, 2),
            min_width=16,
            min_height=8,
            min_area=100,
            max_aspect_ratio=40.0,
            suppress_border_lines=True,
        )
        inv_boxes = detector.detect(invoice)
        self.assertTrue(any(box.y_min < 110 for box in inv_boxes))
        self.assertTrue(any(box.y_min > 150 for box in inv_boxes))

        ruled = np.full((360, 640, 3), 215, dtype=np.uint8)
        cv2.line(ruled, (40, 120), (600, 120), (40, 40, 40), 2)
        cv2.rectangle(ruled, (260, 130), (500, 144), (30, 30, 30), -1)
        cv2.putText(
            ruled,
            "079206016519",
            (50, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
        )
        cv2.putText(
            ruled,
            "2025/10/05",
            (50, 220),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (20, 20, 20),
            2,
        )
        ruled_boxes = detector.detect(ruled)
        self.assertGreaterEqual(len(ruled_boxes), 2)
        self.assertTrue(all(box.height < 60 for box in ruled_boxes))

    def test_blackhat_sobel_detects_single_digits_and_faint_bottom_text(self) -> None:
        receipt = np.full((180, 320, 3), 220, dtype=np.uint8)
        cv2.putText(
            receipt,
            "1",
            (40, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (40, 40, 40),
            2,
        )
        cv2.putText(
            receipt,
            "6",
            (240, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (40, 40, 40),
            2,
        )
        cv2.putText(
            receipt,
            "THONG TIN KHACH HANG",
            (20, 168),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (130, 130, 130),
            1,
        )
        detector = ClassicalMorphologyTextDetector(
            edge_method="blackhat_sobel",
            morph_kernel_size=(15, 1),
            open_kernel_size=(2, 2),
            min_width=5,
            min_height=8,
            min_area=45,
            min_aspect_ratio=0.18,
            max_aspect_ratio=40.0,
            suppress_border_lines=True,
        )
        boxes = detector.detect(receipt)
        self.assertTrue(any(box.x_min < 60 and box.y_min < 70 for box in boxes))
        self.assertTrue(any(box.x_min > 220 and box.y_min < 70 for box in boxes))
        self.assertTrue(any(box.y_min > 140 for box in boxes))

    def test_proposal_detector_handles_dark_margins_faint_text_and_line_splitting(
        self,
    ) -> None:
        receipt = np.full((360, 480, 3), 210, dtype=np.uint8)
        receipt[:, :28] = 35
        receipt[:, -28:] = 35
        cv2.line(receipt, (3, 18), (3, 210), (15, 15, 15), 4)
        cv2.putText(
            receipt,
            "COOP",
            (130, 62),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (20, 20, 20),
            4,
        )
        cv2.putText(
            receipt,
            "Duong ven Kenh Nhieu Loc",
            (60, 145),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (172, 172, 172),
            1,
        )
        cv2.putText(
            receipt,
            "Quay: 14 Ngay: 1/08/2016",
            (60, 232),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (55, 55, 55),
            2,
        )
        cv2.putText(
            receipt,
            "Nhan vien: THI DOAN",
            (60, 254),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (55, 55, 55),
            2,
        )
        cv2.line(receipt, (200, 233), (200, 240), (95, 95, 95), 2)

        detector = build_text_proposal_detector()
        boxes = detector.detect(receipt)
        self.assertTrue(
            any(120 <= box.y_min <= 155 and box.x_min >= 40 for box in boxes)
        )
        bottom_boxes = [box for box in boxes if box.y_min >= 205]
        self.assertGreaterEqual(len(bottom_boxes), 2)
        self.assertTrue(all(box.height < 36 for box in bottom_boxes))
        self.assertFalse(any(box.x_min <= 2 and box.height > 40 for box in boxes))

    def test_proposal_detector_resists_paper_grain_noise_on_faint_receipt(
        self,
    ) -> None:
        receipt = np.full((600, 640, 3), 185, dtype=np.uint8)
        receipt[:, :70] = 40
        receipt[:, -70:] = 40
        cv2.putText(
            receipt,
            "co.op mart",
            (160, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (45, 45, 45),
            4,
        )
        for idx, line in enumerate(
            (
                "Duong ven Kenh Nhieu Loc P.12 Q.3",
                "Hotline: 1900555568",
                "Email: chamsockhachhang@coopmart.vn",
            )
        ):
            cv2.putText(
                receipt,
                line,
                (110, 210 + idx * 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (158, 158, 158),
                1,
            )
        cv2.putText(
            receipt,
            "Quay: 14",
            (110, 380),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (70, 70, 70),
            2,
        )
        cv2.putText(
            receipt,
            "Nhan vien: THI DOAN",
            (110, 408),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (70, 70, 70),
            2,
        )
        rng = np.random.default_rng(7)
        noise = rng.normal(0.0, 4.0, receipt.shape).astype(np.float32)
        noisy_receipt = np.clip(
            cv2.GaussianBlur(receipt, (3, 3), 0.85).astype(np.float32) + noise,
            0.0,
            255.0,
        ).astype(np.uint8)

        from src.preprocessing import ClaheContrastPreprocessor

        clahe_receipt = ClaheContrastPreprocessor(clip_limit=1.5).process(noisy_receipt)
        detector = build_text_proposal_detector()
        boxes = detector.detect(clahe_receipt)
        mid_boxes = [box for box in boxes if 185 <= box.y_min <= 290]
        bottom_boxes = [box for box in boxes if 355 <= box.y_min <= 425]
        self.assertGreaterEqual(len(mid_boxes), 3)
        self.assertGreaterEqual(len(bottom_boxes), 2)
        self.assertTrue(all(box.height < 36 for box in mid_boxes + bottom_boxes))

    def test_classical_nms_suppresses_nested_and_overlapping_same_line_boxes(
        self,
    ) -> None:
        detector = ClassicalMorphologyTextDetector()
        candidates = [
            BoundingBox(x_min=575, y_min=298, x_max=858, y_max=328, confidence=0.70),
            BoundingBox(x_min=725, y_min=299, x_max=813, y_max=331, confidence=0.85),
            BoundingBox(x_min=240, y_min=381, x_max=1011, y_max=406, confidence=0.65),
            BoundingBox(x_min=177, y_min=380, x_max=555, y_max=405, confidence=0.80),
            BoundingBox(x_min=123, y_min=459, x_max=1050, y_max=498, confidence=0.72),
            BoundingBox(x_min=441, y_min=473, x_max=471, y_max=483, confidence=0.88),
            BoundingBox(x_min=201, y_min=507, x_max=1046, y_max=541, confidence=0.75),
            BoundingBox(x_min=449, y_min=505, x_max=468, y_max=514, confidence=0.82),
            BoundingBox(x_min=120, y_min=545, x_max=275, y_max=579, confidence=0.80),
            BoundingBox(x_min=205, y_min=547, x_max=980, y_max=581, confidence=0.76),
        ]
        filtered = detector._apply_nms(candidates)
        self.assertEqual(len(filtered), 5)
        self.assertTrue(any(box.x_min == 575 and box.x_max == 858 for box in filtered))
        self.assertTrue(any(box.x_min == 177 and box.x_max == 1011 for box in filtered))
        self.assertTrue(any(box.x_min == 123 and box.x_max == 1050 for box in filtered))
        self.assertTrue(any(box.x_min == 201 and box.x_max == 1046 for box in filtered))
        self.assertTrue(any(box.x_min == 120 and box.x_max == 980 for box in filtered))

    def test_classical_splits_narrow_second_line_and_drops_tiny_dash_fragments(
        self,
    ) -> None:
        receipt = np.full((620, 560, 3), 210, dtype=np.uint8)
        for row_idx in range(8):
            cv2.putText(
                receipt,
                f"ITEM {row_idx} 112,600.00",
                (40, 48 + row_idx * 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.95,
                (40, 40, 40),
                2,
            )
        cv2.putText(
            receipt,
            "1/08/2016",
            (220, 442),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.95,
            (40, 40, 40),
            2,
        )
        cv2.putText(
            receipt,
            "So",
            (315, 476),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.85,
            (40, 40, 40),
            2,
        )
        cv2.line(receipt, (335, 444), (335, 452), (80, 80, 80), 2)
        for dash_x in range(60, 140, 14):
            cv2.line(receipt, (dash_x, 535), (dash_x + 8, 535), (60, 60, 60), 2)
        cv2.rectangle(receipt, (240, 530), (252, 540), (60, 60, 60), -1)

        detector = ClassicalMorphologyTextDetector(
            edge_method="blackhat_sobel",
            morph_kernel_size=(15, 1),
            open_kernel_size=(2, 2),
            min_width=5,
            min_height=8,
            min_area=45,
            max_area_ratio=0.35,
            min_aspect_ratio=0.18,
            max_aspect_ratio=40.0,
            suppress_border_lines=True,
        )
        boxes = detector.detect(receipt)
        date_and_so = [box for box in boxes if 410 <= box.y_min <= 490]
        self.assertGreaterEqual(len(date_and_so), 2)
        self.assertTrue(all(box.height < 42 for box in date_and_so))
        self.assertFalse(any(520 <= box.y_min <= 550 for box in boxes))

    def test_east_detector_decodes_mock_outputs_and_scales_boxes(self) -> None:
        scores = np.zeros((1, 1, 80, 80), dtype=np.float32)
        geometry = np.zeros((1, 5, 80, 80), dtype=np.float32)
        scores[0, 0, 10, 15] = 0.92
        geometry[0, 0, 10, 15] = 12.0
        geometry[0, 1, 10, 15] = 28.0
        geometry[0, 2, 10, 15] = 12.0
        geometry[0, 3, 10, 15] = 24.0
        geometry[0, 4, 10, 15] = 0.0

        fake_net = _FakeEastNet(scores=scores, geometry=geometry)
        detector = OpenCVEastTextDetector(
            model_path=Path("frozen_east_text_detection.pb"),
            input_width=320,
            input_height=320,
            confidence_threshold=0.5,
            net=fake_net,
        )
        image = np.zeros((640, 640, 3), dtype=np.uint8)
        boxes = detector.detect(image)

        self.assertEqual(fake_net.last_blob_shape, (1, 3, 320, 320))
        self.assertEqual(len(boxes), 1)
        box = boxes[0]
        self.assertAlmostEqual(box.confidence, 0.92, places=4)
        self.assertGreater(box.width, 0)
        self.assertGreater(box.height, 0)
        self.assertLessEqual(box.x_max, 640)
        self.assertLessEqual(box.y_max, 640)

    def test_east_detector_changes_input_size_and_keeps_loaded_network(self) -> None:
        fake_net = _FakeEastNet(
            scores=np.zeros((1, 1, 8, 8), dtype=np.float32),
            geometry=np.zeros((1, 5, 8, 8), dtype=np.float32),
        )
        detector = OpenCVEastTextDetector(
            model_path="unused.pb",
            input_width=1280,
            input_height=1280,
            confidence_threshold=0.6,
            nms_threshold=0.3,
            net=fake_net,
        )
        smaller = detector.with_input_size(320)
        image = np.zeros((64, 64, 3), dtype=np.uint8)

        smaller.detect(image)
        self.assertEqual(fake_net.last_blob_shape, (1, 3, 320, 320))
        detector.detect(image)
        self.assertEqual(fake_net.last_blob_shape, (1, 3, 1280, 1280))
        self.assertEqual(smaller._confidence_threshold, 0.6)
        self.assertEqual(smaller._nms_threshold, 0.3)

    def test_east_detector_validates_dimensions_and_missing_model(self) -> None:
        with self.assertRaises(ValueError):
            OpenCVEastTextDetector(
                model_path="missing.pb",
                input_width=300,
                input_height=320,
            )
        with self.assertRaises(FileNotFoundError):
            OpenCVEastTextDetector(model_path="nonexistent_east.pb")


class RecognizerAndClassifierTests(unittest.TestCase):
    def test_tesseract_recognizer_parses_mock_output_and_handles_empty(self) -> None:
        fake_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=lambda *args, **kwargs: {
                "text": ["", "HCM", "  ", "UTE", ""],
                "conf": ["-1", "92", "80", "88", "-1"],
            },
        )
        recognizer = TesseractTextRecognizer(language="eng", ocr_backend=fake_backend)
        roi = np.full((40, 120, 3), 240, dtype=np.uint8)
        text, confidence = recognizer.recognize(roi)

        self.assertEqual(text, "HCM UTE")
        self.assertAlmostEqual(confidence, 0.90, places=4)

        empty_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=lambda *args, **kwargs: {
                "text": ["", " "],
                "conf": ["-1", "-1"],
            },
        )
        empty_recognizer = TesseractTextRecognizer(ocr_backend=empty_backend)
        self.assertEqual(empty_recognizer.recognize(roi), ("", 0.0))

    def test_tesseract_adaptive_psm_falls_back_and_upscales_small_roi(self) -> None:
        recorded_configs: list[str] = []
        recorded_shapes: list[tuple[int, ...]] = []

        def _mock_image_to_data(
            image: np.ndarray, **kwargs: object
        ) -> dict[str, list[str]]:
            recorded_shapes.append(image.shape)
            config = str(kwargs.get("config", ""))
            recorded_configs.append(config)
            if "--psm 6" in config:
                return {"text": ["", ""], "conf": ["-1", "-1"]}
            return {"text": ["675"], "conf": ["91"]}

        fake_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=_mock_image_to_data,
        )
        recognizer = TesseractTextRecognizer(
            language="eng",
            ocr_backend=fake_backend,
            min_ocr_height=48,
            border_pad_px=8,
        )
        small_square = np.full((36, 40, 3), 240, dtype=np.uint8)
        text, confidence = recognizer.recognize(small_square)

        self.assertEqual(text, "675")
        self.assertAlmostEqual(confidence, 0.91, places=4)
        self.assertEqual(len(recorded_configs), 2)
        self.assertIn("--oem 3 --psm 6", recorded_configs[0])
        self.assertIn("user_defined_dpi=300", recorded_configs[0])
        self.assertIn("preserve_interword_spaces=1", recorded_configs[0])
        self.assertIn("--oem 3 --psm 11", recorded_configs[1])
        self.assertGreaterEqual(recorded_shapes[0][0], 48 + 16)
        self.assertGreaterEqual(recorded_shapes[0][1], 40 + 16)

    def test_tesseract_inner_crop_fallback_recovers_circled_square_roi(self) -> None:
        recorded_shapes: list[tuple[int, ...]] = []

        def _mock_image_to_data(
            image: np.ndarray, **kwargs: object
        ) -> dict[str, list[str]]:
            recorded_shapes.append(image.shape)
            if len(recorded_shapes) <= 3:
                return {"text": [""], "conf": ["-1"]}
            return {"text": ["675"], "conf": ["95"]}

        fake_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=_mock_image_to_data,
        )
        recognizer = TesseractTextRecognizer(
            language="eng",
            ocr_backend=fake_backend,
            min_ocr_height=0,
            border_pad_px=0,
        )
        square_roi = np.full((80, 80, 3), 240, dtype=np.uint8)
        text, confidence = recognizer.recognize(square_roi)

        self.assertEqual(text, "675")
        self.assertAlmostEqual(confidence, 0.95, places=4)
        self.assertEqual(len(recorded_shapes), 4)
        self.assertLess(recorded_shapes[-1][0], 80)
        self.assertLess(recorded_shapes[-1][1], 80)

    def test_tesseract_selects_highest_confidence_and_enhanced_otsu_polarity(
        self,
    ) -> None:
        recorded_configs: list[str] = []

        def _mock_image_to_data(
            image: np.ndarray, **kwargs: object
        ) -> dict[str, list[str]]:
            config = str(kwargs.get("config", ""))
            recorded_configs.append(config)
            if "load_system_dawg=0" in config:
                return {"text": ["The", "Ngan", "Hang"], "conf": ["95", "93", "94"]}
            if "--psm 7" in config:
                return {"text": ["ea"], "conf": ["42"]}
            if "--psm 6" in config:
                return {"text": ["The", "Nean"], "conf": ["68", "66"]}
            return {"text": [""], "conf": ["-1"]}

        fake_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=_mock_image_to_data,
        )
        recognizer = TesseractTextRecognizer(
            language="eng",
            ocr_backend=fake_backend,
        )
        dark_underlined = np.full((34, 240), 70, dtype=np.uint8)
        cv2.putText(
            dark_underlined,
            "The Ngan Hang",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            235,
            2,
        )
        cv2.line(dark_underlined, (4, 32), (236, 32), 235, 2)

        text, confidence = recognizer.recognize(dark_underlined)
        self.assertEqual(text, "The Ngan Hang")
        self.assertAlmostEqual(confidence, 0.94, places=4)
        self.assertTrue(any("load_system_dawg=0" in cfg for cfg in recorded_configs))

        enhanced = recognizer._build_enhanced_roi(dark_underlined)
        self.assertGreater(float(np.median(enhanced[0, :])), 200.0)
        self.assertGreater(float(np.mean(enhanced[-2:, :])), 200.0)
        self.assertEqual(
            recognizer._select_psm_candidates(height=28, width=240),
            (7, 6),
        )

    def test_hu_moments_classifier_separates_distinct_shapes(self) -> None:
        circle_a = np.zeros((48, 48), dtype=np.uint8)
        cv2.circle(circle_a, (24, 24), 14, 255, -1)
        circle_b = np.zeros((48, 48), dtype=np.uint8)
        cv2.circle(circle_b, (22, 26), 11, 255, -1)

        rect_a = np.zeros((48, 48), dtype=np.uint8)
        cv2.rectangle(rect_a, (6, 16), (42, 32), 255, -1)
        rect_b = np.zeros((48, 48), dtype=np.uint8)
        cv2.rectangle(rect_b, (8, 18), (40, 30), 255, -1)

        classifier = HuMomentsCharacterClassifier()
        classifier.fit({"O": [circle_a], "I": [rect_a]})

        pred_o, conf_o = classifier.predict(circle_b)
        pred_i, conf_i = classifier.predict(rect_b)
        self.assertEqual(pred_o, "O")
        self.assertEqual(pred_i, "I")
        self.assertGreater(conf_o, 0.0)
        self.assertGreater(conf_i, 0.0)


@unittest.skipUnless(HAS_TORCH, "torch is not installed")
class DeepCNNModelTests(unittest.TestCase):
    def test_loading_weights_zeroes_only_negligible_values(self) -> None:
        import torch

        source = TextRegionCNN()
        with torch.no_grad():
            source.classifier[1].weight[0, 0] = 1e-40
            source.classifier[1].weight[0, 1] = 0.25
            source.classifier[1].weight[0, 2] = -1e-6
        with tempfile.TemporaryDirectory() as tmp_dir:
            weights_path = Path(tmp_dir) / "weights.pth"
            torch.save({"model_state_dict": source.state_dict()}, weights_path)
            detector = HybridCNNTextDetector(weights_path=weights_path)

        loaded = detector._model.classifier[1].weight.detach()
        self.assertEqual(float(loaded[0, 0]), 0.0)
        self.assertEqual(float(loaded[0, 1]), 0.25)
        self.assertAlmostEqual(float(loaded[0, 2]), -1e-6, places=12)

    def test_text_region_cnn_forward_and_hybrid_detector_pipeline(self) -> None:
        import torch

        torch.manual_seed(0)
        net = TextRegionCNN(
            input_size=(32, 64), in_channels=1, num_classes=2, dropout=0.3
        )
        state_keys = set(net.state_dict().keys())
        self.assertEqual(
            state_keys,
            {
                "features.0.weight",
                "features.0.bias",
                "features.3.weight",
                "features.3.bias",
                "features.6.weight",
                "features.6.bias",
                "classifier.1.weight",
                "classifier.1.bias",
                "classifier.3.weight",
                "classifier.3.bias",
            },
        )
        with self.assertRaises(ValueError):
            TextRegionCNN(dropout=1.0)
        batch = torch.randn(3, 1, 32, 64)
        logits = net(batch)
        self.assertEqual(tuple(logits.shape), (3, 2))

        scene = np.full((120, 240, 3), 245, dtype=np.uint8)
        cv2.putText(
            scene,
            "TEXT",
            (30, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (10, 10, 10),
            3,
        )
        hybrid = HybridCNNTextDetector(
            proposal_detector=ClassicalMorphologyTextDetector(),
            model=net,
            confidence_threshold=0.0,
        )
        boxes = hybrid.detect(scene)
        self.assertGreaterEqual(len(boxes), 1)

        fake_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=lambda *args, **kwargs: {"text": ["TEXT"], "conf": ["95"]},
        )
        pipeline = TextDetectionOCRPipeline(
            preprocessors=[],
            detector=hybrid,
            recognizer=TesseractTextRecognizer(ocr_backend=fake_backend),
        )
        result = pipeline.run(scene)
        self.assertGreaterEqual(len(result.detections), 1)
        self.assertEqual(result.detections[0].text, "TEXT")

    def test_character_cnn_forward_and_recognizer_reads_roi(self) -> None:
        import torch

        torch.manual_seed(0)
        charset = "ABC"
        net = CharacterCNNNet(
            num_classes=len(charset), input_size=(28, 28), in_channels=1
        )
        batch = torch.randn(2, 1, 28, 28)
        logits = net(batch)
        self.assertEqual(tuple(logits.shape), (2, len(charset)))

        roi = np.full((60, 180, 3), 255, dtype=np.uint8)
        cv2.putText(
            roi,
            "AB",
            (15, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 0, 0),
            3,
        )
        recognizer = CharacterCNNRecognizer(model=net, charset=charset)
        text, confidence = recognizer.recognize(roi)
        self.assertGreaterEqual(len(text), 2)
        self.assertTrue(all(ch in charset for ch in text))
        self.assertGreater(confidence, 0.0)
        self.assertLessEqual(confidence, 1.0)

    def test_hybrid_detector_loads_weights_and_handles_missing_checkpoint(
        self,
    ) -> None:
        with self.assertRaises(FileNotFoundError):
            HybridCNNTextDetector(weights_path="missing_weights.pth")
        with self.assertRaises(FileNotFoundError):
            HybridCNNTextDetector()

        with patch("pathlib.Path.is_file", return_value=True):
            net = TextRegionCNN(input_size=(32, 64))
            checkpoint = {"model_state_dict": net.state_dict()}
            with patch("torch.load", return_value=checkpoint):
                detector = HybridCNNTextDetector(weights_path="fake.pth")
                self.assertEqual(detector.name, "hybrid_cnn")

    def test_tesseract_normalizes_polarity_and_cleans_edge_artifacts(self) -> None:
        recorded_border_medians: list[float] = []

        def _mock_image_to_data(
            image: np.ndarray, **kwargs: object
        ) -> dict[str, list[str]]:
            border_pixels = np.concatenate(
                [image[0, :], image[-1, :], image[:, 0], image[:, -1]]
            )
            recorded_border_medians.append(float(np.median(border_pixels)))
            return {"text": ["|", "INVOICE", "_"], "conf": ["95", "92", "90"]}

        fake_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=_mock_image_to_data,
        )
        recognizer = TesseractTextRecognizer(
            language="eng",
            ocr_backend=fake_backend,
            border_pad_px=6,
        )
        dark_banner = np.full((48, 220), 30, dtype=np.uint8)
        cv2.putText(
            dark_banner,
            "INVOICE",
            (20, 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            245,
            2,
        )
        text, confidence = recognizer.recognize(dark_banner)
        self.assertEqual(text, "INVOICE")
        self.assertGreater(confidence, 0.9)
        self.assertGreater(recorded_border_medians[0], 200.0)

        uneven_roi = np.tile(np.linspace(70, 230, 160, dtype=np.uint8), (40, 1))
        cv2.putText(
            uneven_roi,
            "TOTAL",
            (18, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            20,
            2,
        )
        adaptive_binary = recognizer._build_adaptive_enhanced_roi(uneven_roi)
        self.assertEqual(adaptive_binary.shape, uneven_roi.shape)
        self.assertEqual(adaptive_binary.dtype, np.uint8)
        self.assertSetEqual(set(np.unique(adaptive_binary).tolist()), {0, 255})

    def test_resolve_ocr_language_and_disable_dawg_flag(self) -> None:
        from src.recognition import resolve_ocr_language

        recorded_configs: list[str] = []

        def fake_image_to_data(*args, **kwargs):
            recorded_configs.append(str(kwargs.get("config", "")))
            return {"text": ["invoice"], "conf": ["91"]}

        eng_only_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            get_languages=lambda config="": ["eng", "osd"],
            image_to_data=fake_image_to_data,
        )
        multi_lang_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            get_languages=lambda config="": ["eng", "fra", "osd"],
            image_to_data=fake_image_to_data,
        )
        self.assertEqual(
            resolve_ocr_language("auto", ocr_backend=eng_only_backend), "eng"
        )
        self.assertEqual(
            resolve_ocr_language("auto", ocr_backend=multi_lang_backend), "eng"
        )
        self.assertEqual(
            resolve_ocr_language("eng", ocr_backend=eng_only_backend), "eng"
        )
        self.assertEqual(
            resolve_ocr_language("vie+eng", ocr_backend=multi_lang_backend), "eng"
        )

        recognizer = TesseractTextRecognizer(
            language="auto",
            ocr_backend=eng_only_backend,
            disable_dawg=True,
        )
        text, conf = recognizer.recognize(np.full((32, 64), 200, dtype=np.uint8))
        self.assertEqual(text, "invoice")
        self.assertGreater(conf, 0.8)
        self.assertTrue(
            any(
                "load_system_dawg=0" in cfg
                and "load_freq_dawg=0" in cfg
                and "user_defined_dpi=300" in cfg
                for cfg in recorded_configs
            )
        )

    def test_tesseract_early_accepts_multichar_alnum_at_moderate_confidence(
        self,
    ) -> None:
        calls = 0

        def _mock_image_to_data(
            *args: object, **kwargs: object
        ) -> dict[str, list[str]]:
            nonlocal calls
            calls += 1
            return {"text": ["Hotline:", "1900555568"], "conf": ["82", "80"]}

        fake_backend = SimpleNamespace(
            Output=SimpleNamespace(DICT="dict"),
            image_to_data=_mock_image_to_data,
        )
        recognizer = TesseractTextRecognizer(language="eng", ocr_backend=fake_backend)
        text, conf = recognizer.recognize(np.full((30, 220), 220, dtype=np.uint8))
        self.assertEqual(text, "Hotline: 1900555568")
        self.assertAlmostEqual(conf, 0.81, places=4)
        self.assertEqual(calls, 1)

    def test_hybrid_cnn_uses_sliding_windows_for_wide_line_boxes(self) -> None:
        import torch

        class _RecordingModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.batch_sizes: list[int] = []

            def forward(self, inputs: torch.Tensor) -> torch.Tensor:
                self.batch_sizes.append(int(inputs.shape[0]))
                logits = torch.zeros((inputs.shape[0], 2), dtype=torch.float32)
                logits[:, 1] = 2.0
                return logits

        class _WideProposalDetector(BaseTextDetector):
            @property
            def name(self) -> str:
                return "wide_stub"

            def detect(self, image: np.ndarray) -> list[BoundingBox]:
                return [
                    BoundingBox(x_min=10, y_min=20, x_max=410, y_max=48, confidence=0.8)
                ]

        model = _RecordingModel()
        detector = HybridCNNTextDetector(
            proposal_detector=_WideProposalDetector(),
            model=model,
            confidence_threshold=0.5,
        )
        boxes = detector.detect(np.full((80, 440, 3), 240, dtype=np.uint8))
        self.assertEqual(len(boxes), 1)
        self.assertGreater(model.batch_sizes[0], 1)

    def test_tesseract_postprocesses_numeric_and_domain_artifacts_and_bridges_dots(
        self,
    ) -> None:
        recognizer = TesseractTextRecognizer(
            language="eng",
            ocr_backend=SimpleNamespace(
                Output=SimpleNamespace(DICT="dict"),
                image_to_data=lambda *args, **kwargs: {
                    "text": ["123,", "100.00"],
                    "conf": ["91", "90"],
                },
            ),
        )
        self.assertEqual(recognizer._postprocess_ocr_text("123, 100.00"), "123,100.00")
        self.assertEqual(recognizer._postprocess_ocr_text("8, 700, 00"), "8,700.00")
        self.assertEqual(recognizer._postprocess_ocr_text("VATOOX"), "VAT00%")
        self.assertEqual(recognizer._postprocess_ocr_text("VATIO%"), "VAT10%")
        self.assertEqual(
            recognizer._postprocess_ocr_text("www. co-opmart .com. vn"),
            "www.co-opmart.com.vn",
        )
        self.assertEqual(
            recognizer._postprocess_ocr_text("The Ngan Hang"), "The Ngan Hang"
        )

        dotted = np.full((24, 60), 255, dtype=np.uint8)
        dotted[10:12, 10:12] = 20
        dotted[10:12, 13:15] = 20
        bridged = recognizer._build_dot_bridged_roi(dotted)
        self.assertEqual(bridged.dtype, np.uint8)
        self.assertSetEqual(set(np.unique(bridged).tolist()), {0, 255})
        self.assertEqual(int(bridged[bridged.shape[0] // 2, 0]), 255)

    def test_tesseract_tessdata_dir_resolution_and_override(self) -> None:
        import tempfile

        from src.recognition.tesseract_ocr import resolve_default_tessdata_dir

        with tempfile.TemporaryDirectory() as tmp_dir:
            root = Path(tmp_dir)
            self.assertIsNone(
                resolve_default_tessdata_dir(
                    "eng", candidates=(root / "missing_tessdata",)
                )
            )
            tess_dir = root / "tessdata"
            tess_dir.mkdir()
            (tess_dir / "eng.traineddata").write_bytes(b"stub")
            found = resolve_default_tessdata_dir(
                "eng", candidates=(root / "other", tess_dir)
            )
            self.assertEqual(found, tess_dir)

            rec = TesseractTextRecognizer(
                language="eng",
                tessdata_dir=tess_dir,
                ocr_backend=SimpleNamespace(
                    Output=SimpleNamespace(DICT="dict"),
                    image_to_data=lambda *args, **kwargs: {
                        "text": ["OK"],
                        "conf": ["95"],
                    },
                ),
            )
            self.assertEqual(rec.tessdata_dir, tess_dir.resolve())


if __name__ == "__main__":
    unittest.main()
