import importlib.util
import json
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from time import monotonic, sleep
from types import SimpleNamespace
from typing import Any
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
    EAST_LIVE_INPUT_SIZE,
    FeedbackSyncWorker,
    PipelineFactory,
    PipelineWorker,
    SafeRecognizerWrapper,
    TopKDetectorWrapper,
    build_default_feedback_workflow,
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
from src.evaluation.benchmark import (
    EAST_INPUT_SIZE,
    build_default_benchmark_pipelines,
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


class SwitchableOcrBackend:
    Output = SimpleNamespace(DICT="dict")

    def __init__(self, failure: str = "") -> None:
        self.failure = failure

    def image_to_data(self, *_args: Any, **_kwargs: Any) -> dict[str, list[str]]:
        if self.failure:
            raise RuntimeError(self.failure)
        return {"text": ["HCMUTE"], "conf": ["95"]}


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


def save_text_accepting_cnn_weights(weights_path: Path) -> None:
    import torch

    from src.detection import TextRegionCNN

    model = TextRegionCNN()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.classifier[3].bias[1] = 5.0
    torch.save(model.state_dict(), weights_path)


class PipelineFactoryAndHelperTests(unittest.TestCase):
    def _assert_same_configuration(
        self,
        demo: TextDetectionOCRPipeline,
        benchmark: TextDetectionOCRPipeline,
    ) -> None:
        self.assertEqual(
            [step.name for step in demo._preprocessors],
            [step.name for step in benchmark._preprocessors],
        )
        self.assertEqual(demo._ocr_skip_stages, benchmark._ocr_skip_stages)
        self.assertEqual(
            (demo._roi_padding_px, demo._roi_padding_x, demo._roi_padding_y),
            (
                benchmark._roi_padding_px,
                benchmark._roi_padding_x,
                benchmark._roi_padding_y,
            ),
        )
        self.assertIs(type(demo._detector), type(benchmark._detector))

    def test_classical_and_east_presets_match_benchmark_configurations(self) -> None:
        factory = PipelineFactory()
        with tempfile.TemporaryDirectory() as tmp:
            east_path = Path(tmp) / "east.pb"
            east_path.touch()
            with patch("cv2.dnn.readNet", return_value=MockEastNet()):
                benchmark = build_default_benchmark_pipelines(east_model_path=east_path)
                demo = {
                    key: factory.build_pipeline(key, east_model_path=east_path)
                    for key in ("baseline_classical", "dip_classical")
                }
                demo_east = factory.build_pipeline(
                    "dip_opencv_east", east_model_path=east_path
                )

        for demo_key, benchmark_key in (
            ("baseline_classical", "1_classical_baseline"),
            ("dip_classical", "2_dip_classical"),
        ):
            with self.subTest(preset=demo_key):
                self._assert_same_configuration(
                    demo[demo_key], benchmark[benchmark_key]
                )
                self.assertEqual(
                    vars(demo[demo_key]._detector),
                    vars(benchmark[benchmark_key]._detector),
                )

        with self.subTest(preset="dip_opencv_east"):
            benchmark_east = benchmark["4_dip_east_pretrained"]
            self._assert_same_configuration(demo_east, benchmark_east)
            for field in (
                "_input_width",
                "_input_height",
                "_confidence_threshold",
                "_nms_threshold",
            ):
                self.assertEqual(
                    getattr(demo_east._detector, field),
                    getattr(benchmark_east._detector, field),
                )

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_deep_cnn_preset_matches_benchmark_configuration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            weights_path = Path(tmp) / "best_text_cnn.pth"
            save_text_accepting_cnn_weights(weights_path)
            demo = PipelineFactory().build_pipeline(
                "dip_deep_cnn", cnn_weights_path=weights_path
            )
            benchmark = build_default_benchmark_pipelines(
                cnn_weights_path=weights_path
            )["3_dip_hybrid_cnn"]

        self._assert_same_configuration(demo, benchmark)
        self.assertEqual(
            demo._detector._confidence_threshold,
            benchmark._detector._confidence_threshold,
        )
        self.assertEqual(
            vars(demo._detector._proposal_detector),
            vars(benchmark._detector._proposal_detector),
        )

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_deep_cnn_preset_requires_trained_weights(self) -> None:
        with (
            patch.object(PipelineFactory, "DEFAULT_CNN_WEIGHTS", ()),
            self.assertRaises(FileNotFoundError),
        ):
            PipelineFactory().build_pipeline("dip_deep_cnn")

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
            small = load_image_bgr(small_path, max_side=1600)
            self.assertIsNotNone(small)
            self.assertEqual(small.shape, (660, 510, 3))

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
            ["resize", "deskew", "flat_field", "adaptive_restore", "clahe"],
        )
        import torch

        from src.recognition import CharacterCNNNet

        with tempfile.TemporaryDirectory() as tmp_dir:
            weights_path = Path(tmp_dir) / "best_character_cnn.pth"
            torch.save(CharacterCNNNet().state_dict(), weights_path)
            detector_weights_path = Path(tmp_dir) / "best_text_cnn.pth"
            save_text_accepting_cnn_weights(detector_weights_path)

            class WeightedFactory(PipelineFactory):
                DEFAULT_CHARACTER_CNN_WEIGHTS = (weights_path,)
                DEFAULT_CNN_WEIGHTS = (detector_weights_path,)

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

    def setUp(self) -> None:
        default_workflow = patch(
            "src.app.qt_app.build_default_feedback_workflow",
            side_effect=RuntimeError("disabled in tests"),
        )
        default_workflow.start()
        self.addCleanup(default_workflow.stop)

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

            with self._answer_upload_question("Yes") as question:
                window.close()
            question.assert_called_once()
            self.assertGreaterEqual(len(runner.commands), 1)

    def _answer_upload_question(self, answer: str) -> Any:
        from PyQt6.QtWidgets import QMessageBox

        return patch(
            "src.app.qt_app.QMessageBox.question",
            return_value=getattr(QMessageBox.StandardButton, answer),
        )

    def _build_shipped_workflow(
        self,
        root: Path,
        runner: FakeSyncRunner,
        **overrides: Any,
    ) -> FeedbackRetrainWorkflow:
        kernel_dir = root / "kernel"
        kernel_dir.mkdir()
        (kernel_dir / "kernel-metadata.json").write_text(
            json.dumps({"dataset_sources": []}), encoding="utf-8"
        )
        config = replace(
            build_default_feedback_workflow().config,
            dataset_dir=root / "feedback",
            kernel_dir=kernel_dir,
            **overrides,
        )
        return FeedbackRetrainWorkflow(
            config=config,
            kaggle_client=KaggleSyncClient(config=config, runner=runner),
        )

    def _build_verified_result(self) -> PipelineResult:
        image = self._build_document_image()
        return PipelineResult(
            source_image=image,
            preprocessed_image=image,
            detections=[
                RecognizedText(
                    box=BoundingBox(x_min=8, y_min=10, x_max=150, y_max=60),
                    text="HCMUTE OCR",
                    confidence=0.9,
                )
            ],
            artifacts=[],
            elapsed_ms=1.0,
        )

    def test_closing_window_uploads_pending_samples_only_after_approval(self) -> None:
        for answer, expected in (
            ("No", []),
            ("Yes", [["datasets", "create"], ["kernels", "push"]]),
        ):
            with self.subTest(answer=answer), tempfile.TemporaryDirectory() as tmp:
                runner = FakeSyncRunner()
                workflow = self._build_shipped_workflow(Path(tmp), runner)
                workflow.save_and_process(self._build_verified_result())
                window = MainWindow(feedback_workflow=workflow)
                with self._answer_upload_question(answer) as question:
                    window.close()

                question.assert_called_once()
                prompt = question.call_args.args[2]
                self.assertIn(workflow.config.dataset_slug, prompt)
                self.assertIn("huấn luyện", prompt)
                self.assertEqual([item[1:3] for item in runner.commands], expected)
                pending = workflow.store.get_sync_state()["pending_samples"]
                self.assertEqual(pending, 0 if expected else 1)

    def test_closing_window_stays_silent_when_auto_push_is_disabled(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            runner = FakeSyncRunner()
            workflow = self._build_shipped_workflow(
                Path(tmp), runner, auto_push_dataset=False
            )
            workflow.save_and_process(self._build_verified_result())
            window = MainWindow(feedback_workflow=workflow)
            with self._answer_upload_question("Yes") as question:
                window.close()

            question.assert_not_called()
            self.assertEqual(runner.commands, [])

    def test_full_feedback_batch_uploads_only_after_approval(self) -> None:
        for answer, uploads in (("No", False), ("Yes", True)):
            with self.subTest(answer=answer), tempfile.TemporaryDirectory() as tmp:
                runner = FakeSyncRunner()
                workflow = self._build_shipped_workflow(
                    Path(tmp), runner, batch_sync_threshold=2
                )
                window = MainWindow(feedback_workflow=workflow)
                window._on_result_ready(self._build_verified_result(), 1.0)
                with self._answer_upload_question(answer) as question:
                    window._save_feedback_sample()
                    self.assertTrue(window._feedback_worker.wait(5000))
                    self._app.processEvents()
                    question.assert_not_called()
                    self.assertEqual(runner.commands, [])

                    window._save_feedback_sample()
                    self.assertTrue(window._feedback_worker.wait(5000))
                    self._app.processEvents()
                    question.assert_called_once()

                self.assertEqual(bool(runner.commands), uploads)
                self.assertEqual(workflow.store.count_samples(), 2)
                with self._answer_upload_question("No"):
                    window.close()

    def test_stream_draws_boxes_on_tilted_text_in_source_frame(self) -> None:
        width, height = 640, 480
        upright = np.full((height, width, 3), 240, dtype=np.uint8)
        for index, text in enumerate(("HCMUTE IMAGE LAB", "TEXT DETECTION")):
            cv2.putText(
                upright,
                text,
                (110, 160 + 140 * index),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (20, 20, 20),
                2,
            )
        rotation = cv2.getRotationMatrix2D((width / 2, height / 2), 8.0, 1.0)
        tilted = cv2.warpAffine(
            upright, rotation, (width, height), borderMode=cv2.BORDER_REPLICATE
        )
        drawn: list[RecognizedText] = []

        def record_overlay(
            image: np.ndarray, detections: list[RecognizedText]
        ) -> np.ndarray:
            drawn[:] = detections
            return image

        class TiltedVideoCapture:
            def __init__(self, _source: object) -> None:
                self._deadline = monotonic() + 10.0

            def isOpened(self) -> bool:
                return True

            def read(self) -> tuple[bool, np.ndarray | None]:
                sleep(0.01)
                if drawn or monotonic() > self._deadline:
                    return False, None
                return True, tilted.copy()

            def release(self) -> None:
                return None

        pipeline = PipelineFactory().build_pipeline(
            "dip_classical", ocr_backend=SwitchableOcrBackend()
        )
        worker = PipelineWorker(pipeline=pipeline, ocr_interval_s=0.05)
        with (
            patch("src.app.worker.cv2.VideoCapture", TiltedVideoCapture),
            patch("src.app.worker.draw_ocr_overlay", record_overlay),
        ):
            worker.set_stream_source(0)
            worker.start()
            self.assertTrue(worker.wait(15000))

        self.assertEqual(len(drawn), 2)
        ink = cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY) < 128
        covered = np.zeros_like(ink)
        for item in drawn:
            box = item.box
            covered[box.y_min : box.y_max, box.x_min : box.x_max] = True
        self.assertGreater(float(ink[covered].sum()) / float(ink.sum()), 0.97)

    def test_live_stream_uses_smaller_east_input_than_still_images(self) -> None:
        pipeline = PipelineFactory().build_pipeline(
            "dip_opencv_east", east_net=MockEastNet()
        )
        worker = PipelineWorker(pipeline=pipeline)
        live_detector = worker._build_stream_pipeline(pipeline)._detector._detector

        self.assertEqual(pipeline._detector._input_width, EAST_INPUT_SIZE)
        self.assertEqual(live_detector._input_width, EAST_LIVE_INPUT_SIZE)
        self.assertEqual(live_detector._input_height, EAST_LIVE_INPUT_SIZE)
        self.assertLess(EAST_LIVE_INPUT_SIZE, EAST_INPUT_SIZE)
        self.assertIs(live_detector._net, pipeline._detector._net)

    def test_ocr_failure_is_shown_until_recognition_works_again(self) -> None:
        backend = SwitchableOcrBackend(failure="tesseract is not installed")
        pipeline = PipelineFactory().build_pipeline(
            "baseline_classical", ocr_backend=backend
        )
        window = MainWindow()
        self.assertTrue(window.ocr_error_label.isHidden())
        with patch.object(window, "_try_build_active_pipeline", return_value=pipeline):
            window.run_on_image(self._build_document_image())
            self._process_events_until_idle(window)
            self.assertFalse(window.ocr_error_label.isHidden())
            self.assertIn("tesseract is not installed", window.ocr_error_label.text())

            backend.failure = ""
            window.run_on_image(self._build_document_image())
            self._process_events_until_idle(window)
            self.assertTrue(window.ocr_error_label.isHidden())
        window.close()

    def test_stream_reports_ocr_failure(self) -> None:
        frame = self._build_document_image()
        messages: list[str] = []

        class ShortVideoCapture:
            def __init__(self, _source: object) -> None:
                self._deadline = monotonic() + 1.5

            def isOpened(self) -> bool:
                return True

            def read(self) -> tuple[bool, np.ndarray | None]:
                sleep(0.01)
                return monotonic() < self._deadline, frame.copy()

            def release(self) -> None:
                return None

        pipeline = PipelineFactory().build_pipeline(
            "baseline_classical",
            ocr_backend=SwitchableOcrBackend(failure="tesseract is not installed"),
        )
        worker = PipelineWorker(pipeline=pipeline, ocr_interval_s=0.05)
        worker.recognition_error_changed.connect(messages.append)
        with patch("src.app.worker.cv2.VideoCapture", ShortVideoCapture):
            worker.set_stream_source(0)
            worker.start()
            self.assertTrue(worker.wait(10000))
            self._app.processEvents()

        self.assertIn("tesseract is not installed", messages)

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
