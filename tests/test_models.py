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
        net = TextRegionCNN(input_size=(32, 64), in_channels=1, num_classes=2)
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


if __name__ == "__main__":
    unittest.main()
