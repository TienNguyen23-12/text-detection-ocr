import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image

from src.app.qt_app import MainWindow, load_image_bgr, ndarray_to_qimage
from src.app.worker import (
    PipelineFactory,
    PipelineWorker,
    SafeRecognizerWrapper,
    TopKDetectorWrapper,
    extract_display_artifacts,
    resize_frame_for_stream,
)
from src.core.interfaces import BaseTextDetector, BaseTextRecognizer
from src.core.models import (
    BoundingBox,
    PipelineResult,
    PipelineStageArtifact,
    RecognizedText,
)

HAS_PYQT6 = importlib.util.find_spec("PyQt6") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


class FailingRecognizer(BaseTextRecognizer):
    @property
    def name(self) -> str:
        return "failing"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        raise RuntimeError("backend unavailable")


class ConstantRecognizer(BaseTextRecognizer):
    @property
    def name(self) -> str:
        return "constant"

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        return ("FALLBACK", 0.77)


class MockEastNet:
    def setInput(self, blob: np.ndarray) -> None:
        self._blob = blob

    def forward(self, output_layers: list[str]) -> tuple[np.ndarray, np.ndarray]:
        scores = np.zeros((1, 1, 8, 8), dtype=np.float32)
        geometry = np.zeros((1, 5, 8, 8), dtype=np.float32)
        return scores, geometry


class ManyBoxDetector(BaseTextDetector):
    @property
    def name(self) -> str:
        return "many_boxes"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        return [
            BoundingBox(
                x_min=idx * 10,
                y_min=10,
                x_max=idx * 10 + 8,
                y_max=25,
                confidence=min(1.0, 0.1 * (idx + 1)),
            )
            for idx in range(10)
        ]


class PipelineFactoryAndHelperTests(unittest.TestCase):
    def test_load_image_bgr_supports_unicode_path_and_max_side(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            unicode_path = Path(tmp) / "hóa_đơn_mẫu.jpg"
            Image.new("RGB", (2400, 1200), color=(20, 120, 220)).save(unicode_path)

            loaded = load_image_bgr(unicode_path, max_side=1600)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, (800, 1600, 3))
            self.assertEqual(loaded.dtype, np.uint8)
            self.assertIsNone(load_image_bgr(Path(tmp) / "missing.jpg"))

    def test_resize_frame_for_stream_and_top_k_detector_limit(self) -> None:
        wide = np.zeros((720, 1280, 3), dtype=np.uint8)
        resized = resize_frame_for_stream(wide, max_width=640)
        self.assertEqual(resized.shape, (360, 640, 3))

        small = np.zeros((240, 320, 3), dtype=np.uint8)
        self.assertEqual(
            resize_frame_for_stream(small, max_width=640).shape, (240, 320, 3)
        )

        limited = TopKDetectorWrapper(ManyBoxDetector(), max_boxes=3).detect(small)
        self.assertEqual(len(limited), 3)
        self.assertGreaterEqual(min(box.confidence for box in limited), 0.8)

    def test_build_classical_and_east_presets_and_validate_keys(self) -> None:
        factory = PipelineFactory()
        baseline = factory.build_pipeline("baseline_classical")
        dip_classical = factory.build_pipeline("dip_classical")
        dip_east = factory.build_pipeline("dip_opencv_east", east_net=MockEastNet())

        self.assertIsNotNone(baseline)
        self.assertIsNotNone(dip_classical)
        self.assertIsNotNone(dip_east)

        with self.assertRaises(ValueError):
            factory.build_pipeline("unknown_preset")
        with self.assertRaises(FileNotFoundError):
            factory.build_pipeline("dip_opencv_east")

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_build_hybrid_cnn_preset(self) -> None:
        factory = PipelineFactory()
        pipeline = factory.build_pipeline(
            "dip_deep_cnn",
            recognizer_kind="character_cnn",
        )
        self.assertIsNotNone(pipeline)

    def test_safe_recognizer_wrapper_falls_back_gracefully(self) -> None:
        wrapped = SafeRecognizerWrapper(
            primary=FailingRecognizer(),
            fallback=ConstantRecognizer(),
        )
        text, conf = wrapped.recognize(np.zeros((16, 32), dtype=np.uint8))
        self.assertEqual(text, "FALLBACK")
        self.assertAlmostEqual(conf, 0.77)
        self.assertIsNotNone(wrapped.last_error)

    def test_extract_display_artifacts_filters_roi_stages(self) -> None:
        blank = np.zeros((32, 64, 3), dtype=np.uint8)
        result = PipelineResult(
            source_image=blank,
            preprocessed_image=blank,
            detections=[
                RecognizedText(
                    box=BoundingBox(x_min=2, y_min=2, x_max=20, y_max=18),
                    text="OK",
                    confidence=0.9,
                )
            ],
            artifacts=[
                PipelineStageArtifact(stage_name="preprocess:clahe", image=blank),
                PipelineStageArtifact(stage_name="roi_0:otsu", image=blank),
                PipelineStageArtifact(stage_name="roi_1:otsu", image=blank),
                PipelineStageArtifact(
                    stage_name="detection:classical_sobel",
                    image=blank,
                ),
            ],
            elapsed_ms=10.0,
        )
        stages = extract_display_artifacts(result)
        self.assertEqual(
            [item.stage_name for item in stages],
            ["original", "preprocess:clahe", "detection:classical_sobel"],
        )


@unittest.skipUnless(HAS_PYQT6, "PyQt6 is not installed")
class PyQt6AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from PyQt6.QtWidgets import QApplication

        cls._app = QApplication.instance() or QApplication([])

    def _build_document_image(self) -> np.ndarray:
        canvas = np.full((81, 183, 3), 240, dtype=np.uint8)
        cv2.putText(
            canvas,
            "HCMUTE OCR",
            (10, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (20, 20, 20),
            2,
        )
        return canvas

    def test_ndarray_to_qimage_handles_odd_width_color_and_grayscale(self) -> None:
        color = self._build_document_image()
        gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)

        q_color = ndarray_to_qimage(color)
        q_gray = ndarray_to_qimage(gray)

        self.assertEqual((q_color.width(), q_color.height()), (183, 81))
        self.assertEqual((q_gray.width(), q_gray.height()), (183, 81))

    def test_pipeline_worker_processes_single_image_and_emits_result(self) -> None:
        factory = PipelineFactory()
        pipeline = factory.build_pipeline("baseline_classical")
        worker = PipelineWorker(pipeline=pipeline)
        captured: list[tuple[PipelineResult, float]] = []

        worker.result_ready.connect(lambda res, fps: captured.append((res, fps)))
        worker.set_image_source(self._build_document_image())
        worker.start()
        self.assertTrue(worker.wait(5000))
        self._app.processEvents()

        self.assertEqual(len(captured), 1)
        result, fps = captured[0]
        self.assertIsInstance(result, PipelineResult)
        self.assertGreater(fps, 0.0)

    def test_main_window_renders_result_table_and_dip_strip(self) -> None:
        window = MainWindow()
        image = self._build_document_image()
        window._current_image = image
        pipeline = PipelineFactory().build_pipeline("dip_classical")
        result = pipeline.run(image)

        window._on_result_ready(result, 24.5)
        self._app.processEvents()

        self.assertEqual(window.results_table.rowCount(), len(result.detections))
        self.assertIn("24.5", window.fps_label.text())
        self.assertIsNotNone(window.preview_label.pixmap())
        self.assertGreaterEqual(window._stages_layout.count(), 3)
        window.close()


if __name__ == "__main__":
    unittest.main()
