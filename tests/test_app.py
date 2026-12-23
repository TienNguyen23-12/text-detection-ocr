import importlib.util
import os
import tempfile
import threading
import unittest
from pathlib import Path
from time import monotonic
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PIL import Image

from src.app.qt_app import (
    MainWindow,
    ZoomableImageView,
    load_image_bgr,
    ndarray_to_qimage,
)
from src.app.worker import (
    FeedbackSyncWorker,
    PipelineFactory,
    PipelineWorker,
    SafeRecognizerWrapper,
    TopKDetectorWrapper,
    extract_display_artifacts,
    format_stage_caption,
    resize_frame_for_stream,
)
from src.core.interfaces import BaseTextDetector, BaseTextRecognizer
from src.core.models import (
    BoundingBox,
    PipelineResult,
    PipelineStageArtifact,
    RecognizedText,
)
from src.pipeline.feedback_sync import (
    CommandResult,
    FeedbackDatasetStore,
    FeedbackRetrainWorkflow,
    KaggleSyncClient,
    KaggleSyncConfig,
    SyncActionResult,
)
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline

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


class ReloadableStubDetector(BaseTextDetector):
    def __init__(self) -> None:
        self.reloaded_paths: list[Path] = []

    @property
    def name(self) -> str:
        return "reloadable_stub"

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        return []

    def reload_weights(self, weights_path: str | Path) -> None:
        self.reloaded_paths.append(Path(weights_path))


class GatedPipeline:
    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()
        self.seen_values: list[int] = []

    def run(self, image: np.ndarray) -> PipelineResult:
        self.seen_values.append(int(image[0, 0, 0]))
        self.entered.set()
        self.release.wait(5.0)
        return PipelineResult(
            source_image=image,
            preprocessed_image=image,
            detections=[],
            artifacts=[],
            elapsed_ms=1.0,
        )


class FakeSyncRunner:
    def __init__(self) -> None:
        self.commands: list[list[str]] = []

    def run(self, command: list[str], cwd: Path | None = None) -> CommandResult:
        self.commands.append(list(command))
        return CommandResult(returncode=0, stdout="ok", stderr="")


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

            small_path = Path(tmp) / "small_invoice.jpg"
            Image.new("RGB", (510, 660), color=(255, 255, 255)).save(small_path)
            upscaled = load_image_bgr(small_path, max_side=1600, min_side=1200)
            self.assertIsNotNone(upscaled)
            self.assertEqual(max(upscaled.shape[:2]), 1200)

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
        with (
            patch.object(PipelineFactory, "DEFAULT_EAST_MODELS", ()),
            self.assertRaises(FileNotFoundError),
        ):
            factory.build_pipeline("dip_opencv_east")

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_build_hybrid_cnn_preset(self) -> None:
        factory = PipelineFactory()
        preprocessors = factory.build_dip_preprocessors()
        self.assertEqual(
            [item.name for item in preprocessors],
            ["resize", "deskew", "adaptive_restore", "clahe"],
        )
        import torch

        from src.recognition import CharacterCNNNet

        with tempfile.TemporaryDirectory() as tmp_dir:
            weights_path = Path(tmp_dir) / "best_character_cnn.pth"
            torch.save(CharacterCNNNet().state_dict(), weights_path)

            class WeightedFactory(PipelineFactory):
                DEFAULT_CHARACTER_CNN_WEIGHTS = (weights_path,)

            pipeline = WeightedFactory().build_pipeline(
                "dip_deep_cnn",
                recognizer_kind="character_cnn",
            )
        self.assertIsNotNone(pipeline)

        wide_banner = np.full((180, 960, 3), 230, dtype=np.uint8)
        cv2.putText(
            wide_banner,
            "OFFICIAL SCORE CERTIFICATE",
            (180, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (20, 20, 20),
            3,
        )
        boxes = pipeline._detector.detect(wide_banner)
        self.assertEqual(len(boxes), 1)
        self.assertGreater(boxes[0].width, 350)

    def test_character_cnn_recognizer_requires_trained_weights(self) -> None:
        class WeightlessFactory(PipelineFactory):
            DEFAULT_CHARACTER_CNN_WEIGHTS = (Path("missing/best_character_cnn.pth"),)

        factory = WeightlessFactory()
        self.assertIsNone(factory.find_default_character_cnn_weights())
        with self.assertRaises(FileNotFoundError):
            factory.build_recognizer(recognizer_kind="character_cnn")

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

    def test_format_stage_caption_flags_unchanged_preprocess_stage(self) -> None:
        blank = np.zeros((8, 8, 3), dtype=np.uint8)
        unchanged = PipelineStageArtifact(
            stage_name="preprocess:clahe", image=blank, metadata={"unchanged": 1}
        )
        changed = PipelineStageArtifact(
            stage_name="preprocess:deskew", image=blank, metadata={"unchanged": 0}
        )
        original = PipelineStageArtifact(stage_name="original", image=blank)

        self.assertEqual(
            format_stage_caption(unchanged), "preprocess:clahe (không đổi)"
        )
        self.assertEqual(format_stage_caption(changed), "preprocess:deskew")
        self.assertEqual(format_stage_caption(original), "original")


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
        self.assertEqual(window.language_combo.count(), 1)
        self.assertEqual(window.language_combo.currentData(), "eng")
        self.assertNotIn("vie", window.language_combo.currentText().lower())
        window.close()

    def _process_events_until_idle(self, window: MainWindow) -> None:
        deadline = monotonic() + 5.0
        while monotonic() < deadline:
            self._app.processEvents()
            if window._worker.isFinished() and window._pending_launch is None:
                self._app.processEvents()
                return
            window._worker.wait(10)

    def test_latest_image_is_processed_after_busy_worker_finishes(self) -> None:
        window = MainWindow()
        pipeline = GatedPipeline()
        with patch.object(window, "_try_build_active_pipeline", return_value=pipeline):
            window.run_on_image(np.full((20, 20, 3), 10, dtype=np.uint8))
            self.assertTrue(pipeline.entered.wait(5.0))
            window.run_on_image(np.full((20, 20, 3), 20, dtype=np.uint8))
            window.run_on_image(np.full((20, 20, 3), 30, dtype=np.uint8))
            pipeline.release.set()
            self._process_events_until_idle(window)

        self.assertEqual(pipeline.seen_values, [10, 30])
        self.assertIsNotNone(window._last_result)
        self.assertEqual(int(window._last_result.source_image[0, 0, 0]), 30)
        window.close()

    def test_stop_button_discards_image_waiting_for_busy_worker(self) -> None:
        window = MainWindow()
        pipeline = GatedPipeline()
        with patch.object(window, "_try_build_active_pipeline", return_value=pipeline):
            window.run_on_image(np.full((20, 20, 3), 10, dtype=np.uint8))
            self.assertTrue(pipeline.entered.wait(5.0))
            window.run_on_image(np.full((20, 20, 3), 20, dtype=np.uint8))
            pipeline.release.set()
            window._stop_worker()
            self._process_events_until_idle(window)

        self.assertEqual(pipeline.seen_values, [10])
        self.assertIsNone(window._last_result)
        window.close()

    def test_main_window_saves_edited_feedback_and_flushes_on_close(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = FakeSyncRunner()
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback",
                dataset_slug="owner/ocr-feedback",
                batch_sync_threshold=10,
                auto_push_dataset=True,
                auto_trigger_training=False,
            )
            store = FeedbackDatasetStore(config.dataset_dir)
            client = KaggleSyncClient(config=config, runner=runner)
            workflow = FeedbackRetrainWorkflow(
                config=config,
                store=store,
                kaggle_client=client,
            )

            window = MainWindow(feedback_workflow=workflow)
            image = self._build_document_image()
            sample_result = PipelineResult(
                source_image=image,
                preprocessed_image=image,
                detections=[
                    RecognizedText(
                        box=BoundingBox(x_min=8, y_min=10, x_max=150, y_max=60),
                        text="WRONG",
                        confidence=0.35,
                    )
                ],
                artifacts=[],
                elapsed_ms=12.0,
            )
            window._current_image = image
            window._on_result_ready(sample_result, 30.0)
            window.results_table.item(0, 1).setText("HCMUTE OCR")

            window._save_feedback_sample()
            self.assertIsNotNone(window._feedback_worker)
            self.assertTrue(window._feedback_worker.wait(5000))
            self._app.processEvents()

            self.assertEqual(store.count_samples(), 1)
            self.assertIn("1/10", window.feedback_status_label.text())
            gt_files = list((config.dataset_dir / "gt").glob("gt_*.txt"))
            self.assertEqual(len(gt_files), 1)
            self.assertIn("HCMUTE OCR", gt_files[0].read_text(encoding="utf-8"))

            window.close()
            self.assertGreaterEqual(len(runner.commands), 1)

    def test_weights_ready_hot_reloads_detector_weights(self) -> None:
        detector = ReloadableStubDetector()
        pipeline = TextDetectionOCRPipeline(
            preprocessors=[],
            detector=detector,
            recognizer=ConstantRecognizer(),
        )
        window = MainWindow(feedback_workflow=None)
        window._worker.set_pipeline(pipeline)

        weights_file = Path("outputs/best_text_cnn.pth")
        window._on_weights_ready(
            SyncActionResult(
                action="pull_weights",
                succeeded=True,
                message="ok",
                artifact_path=weights_file,
            )
        )
        self.assertEqual(detector.reloaded_paths, [weights_file])
        self.assertEqual(window._cnn_weights_path, weights_file)
        window.close()

    def test_closing_window_cancels_running_wait_pull_worker(self) -> None:
        class _RunningStatusRunner:
            def run(self, command: list[str], cwd: Path | None = None) -> CommandResult:
                return CommandResult(
                    returncode=0,
                    stdout='owner/kernel has status "KernelWorkerStatus.RUNNING"',
                    stderr="",
                )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = KaggleSyncConfig(
                dataset_dir=root / "feedback",
                kernel_slug="owner/kernel",
            )
            workflow = FeedbackRetrainWorkflow(
                config=config,
                kaggle_client=KaggleSyncClient(
                    config=config, runner=_RunningStatusRunner()
                ),
            )
            window = MainWindow(feedback_workflow=workflow)
            worker = FeedbackSyncWorker(
                workflow=workflow,
                action="wait_pull",
                poll_interval_seconds=30.0,
                timeout_seconds=300.0,
                parent=window,
            )
            window._start_feedback_worker(worker)
            self._app.processEvents()
            window.close()
            self.assertFalse(worker.isRunning())

    def test_zoomable_image_view_supports_touchpad_gestures_and_reset(self) -> None:
        from PyQt6.QtCore import QEvent, QPoint, QPointF, Qt
        from PyQt6.QtGui import (
            QMouseEvent,
            QNativeGestureEvent,
            QPixmap,
            QPointingDevice,
            QWheelEvent,
        )

        view = ZoomableImageView("Empty")
        view.resize(640, 420)
        self.assertIsNone(view.pixmap())

        image = self._build_document_image()
        pixmap = QPixmap.fromImage(ndarray_to_qimage(image))
        view.set_pixmap(pixmap, reset_zoom=True)
        self.assertIsNotNone(view.pixmap())
        self.assertAlmostEqual(view.zoom_factor, 1.0, places=4)

        native_zoom = QNativeGestureEvent(
            Qt.NativeGestureType.ZoomNativeGesture,
            QPointingDevice.primaryPointingDevice(),
            2,
            QPointF(100.0, 100.0),
            QPointF(100.0, 100.0),
            QPointF(100.0, 100.0),
            0.5,
            QPointF(0.0, 0.0),
        )
        view.viewportEvent(native_zoom)
        self.assertAlmostEqual(view.zoom_factor, 1.5, places=3)

        wheel_zoom = QWheelEvent(
            QPointF(100.0, 100.0),
            QPointF(100.0, 100.0),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.ControlModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        view.wheelEvent(wheel_zoom)
        self.assertGreater(view.zoom_factor, 1.5)

        zoomed_level = view.zoom_factor
        view.set_pixmap(pixmap, reset_zoom=False)
        self.assertAlmostEqual(view.zoom_factor, zoomed_level, places=4)

        view.apply_zoom_factor(100.0)
        self.assertAlmostEqual(view.zoom_factor, view.MAX_ZOOM_FACTOR, places=4)
        view.apply_zoom_factor(0.001)
        self.assertAlmostEqual(view.zoom_factor, view.MIN_ZOOM_FACTOR, places=4)

        dbl_click = QMouseEvent(
            QEvent.Type.MouseButtonDblClick,
            QPointF(50.0, 50.0),
            QPointF(50.0, 50.0),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        view.mouseDoubleClickEvent(dbl_click)
        self.assertAlmostEqual(view.zoom_factor, 1.0, places=4)
        view.close()

    def test_main_window_zoom_label_updates_on_preview_zoom(self) -> None:
        window = MainWindow(feedback_workflow=None)
        image = self._build_document_image()
        window._display_main_image(image, "preview", reset_zoom=True)
        self.assertEqual(window.zoom_label.text(), "Zoom: 100%")

        window.preview_view.apply_zoom_factor(2.0)
        self._app.processEvents()
        self.assertEqual(window.zoom_label.text(), "Zoom: 200%")

        window.preview_view.reset_zoom()
        self._app.processEvents()
        self.assertEqual(window.zoom_label.text(), "Zoom: 100%")
        window.close()

    def test_pipeline_worker_live_stream_keeps_full_res_raw_frame_for_capture(
        self,
    ) -> None:
        full_frame = np.full((720, 1280, 3), 235, dtype=np.uint8)
        cv2.putText(
            full_frame,
            "CAPTURE TEST",
            (120, 360),
            cv2.FONT_HERSHEY_SIMPLEX,
            2.0,
            (20, 20, 20),
            4,
        )

        class FakeVideoCapture:
            def __init__(self, _source: object) -> None:
                self._remaining = 3

            def isOpened(self) -> bool:
                return True

            def read(self) -> tuple[bool, np.ndarray | None]:
                if self._remaining <= 0:
                    return False, None
                self._remaining -= 1
                return True, full_frame.copy()

            def release(self) -> None:
                return None

        factory = PipelineFactory()
        pipeline = factory.build_pipeline("baseline_classical")
        worker = PipelineWorker(pipeline=pipeline, ocr_interval_s=0.05)
        previews: list[np.ndarray] = []
        worker.preview_ready.connect(lambda frame, _fps: previews.append(frame))

        with patch("src.app.worker.cv2.VideoCapture", FakeVideoCapture):
            worker.set_stream_source(0)
            worker.start()
            self.assertTrue(worker.wait(5000))
            self._app.processEvents()

        self.assertEqual(len(previews), 3)
        self.assertEqual(previews[0].shape[1], 640)
        latest = worker.get_latest_raw_frame()
        self.assertIsNotNone(latest)
        assert latest is not None
        self.assertEqual(latest.shape, (720, 1280, 3))

    def test_main_window_camera_capture_button_runs_ocr_on_captured_frame(self) -> None:
        window = MainWindow(feedback_workflow=None)
        self.assertFalse(window.capture_btn.isEnabled())

        captured_frame = self._build_document_image()
        assert window._worker is not None
        with window._worker._lock:
            window._worker._latest_raw_frame = captured_frame.copy()
        window._camera_active = True
        window.capture_btn.setEnabled(True)

        seen_images: list[np.ndarray] = []
        with patch.object(
            window,
            "run_on_image",
            side_effect=lambda img: seen_images.append(img.copy()),
        ):
            window._capture_camera_frame()

        self.assertFalse(window.capture_btn.isEnabled())
        self.assertFalse(window._camera_active)
        self.assertEqual(len(seen_images), 1)
        np.testing.assert_array_equal(seen_images[0], captured_frame)
        window.close()


if __name__ == "__main__":
    unittest.main()
