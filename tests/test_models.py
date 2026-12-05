import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

from src.core.models import BoundingBox
from src.detection import (
    ClassicalMorphologyTextDetector,
    HybridCNNTextDetector,
    OpenCVEastTextDetector,
    TextRegionCNN,
)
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


if __name__ == "__main__":
    unittest.main()
