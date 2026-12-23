import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, ClassVar

import cv2
import numpy as np

from src.core.image_utils import (
    draw_ocr_overlay,
    ensure_uint8,
    map_detections_to_source_frame,
    validate_image,
)
from src.core.interfaces import BasePreprocessor, BaseTextDetector, BaseTextRecognizer
from src.core.models import (
    BoundingBox,
    PipelineResult,
    PipelineStageArtifact,
    RecognizedText,
)
from src.detection import (
    ClassicalMorphologyTextDetector,
    HybridCNNTextDetector,
    OpenCVEastTextDetector,
    build_text_proposal_detector,
)
from src.evaluation.benchmark import EAST_INPUT_SIZE
from src.pipeline.config_loader import load_merged_config
from src.pipeline.feedback_sync import (
    FeedbackRetrainWorkflow,
    KaggleSyncConfig,
    KernelStatusResult,
)
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline
from src.preprocessing.presets import (
    DEFAULT_OCR_SKIP_STAGES,
    build_default_dip_preprocessors,
)
from src.recognition import (
    CharacterCNNRecognizer,
    TesseractTextRecognizer,
    resolve_ocr_language,
)

try:
    from PyQt6.QtCore import QThread, pyqtSignal
except ModuleNotFoundError:
    QThread = None
    pyqtSignal = None

_ThreadBase = QThread if QThread is not None else object

EAST_LIVE_INPUT_SIZE = 320


def _require_pyqt6() -> None:
    if QThread is None or pyqtSignal is None:
        raise RuntimeError("PyQt6 is required for PipelineWorker")


def resolve_tesseract_cmd() -> str | None:
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = (
        Path("C:/Program Files/Tesseract-OCR/tesseract.exe"),
        Path("C:/Program Files (x86)/Tesseract-OCR/tesseract.exe"),
    )
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


def extract_display_artifacts(result: PipelineResult) -> list[PipelineStageArtifact]:
    stages: list[PipelineStageArtifact] = [
        PipelineStageArtifact(
            stage_name="original",
            image=ensure_uint8(result.source_image),
        )
    ]
    for artifact in result.artifacts:
        if artifact.stage_name.startswith(("preprocess:", "detection:")):
            stages.append(artifact)
    return stages


def format_stage_caption(artifact: PipelineStageArtifact) -> str:
    if artifact.metadata.get("unchanged") == 1:
        return f"{artifact.stage_name} (không đổi)"
    return artifact.stage_name


def resize_frame_for_stream(frame: np.ndarray, max_width: int = 640) -> np.ndarray:
    validate_image(frame)
    if max_width <= 0:
        raise ValueError(f"max_width must be > 0, got {max_width}")
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    target_size = (max_width, max(1, round(height * scale)))
    return cv2.resize(frame, target_size, interpolation=cv2.INTER_AREA)


class TopKDetectorWrapper(BaseTextDetector):
    def __init__(self, detector: BaseTextDetector, max_boxes: int = 8) -> None:
        if max_boxes <= 0:
            raise ValueError(f"max_boxes must be > 0, got {max_boxes}")
        self._detector = detector
        self._max_boxes = max_boxes

    @property
    def name(self) -> str:
        return self._detector.name

    def detect(self, image: np.ndarray) -> list[BoundingBox]:
        boxes = self._detector.detect(image)
        if len(boxes) <= self._max_boxes:
            return boxes
        top_boxes = sorted(boxes, key=lambda item: item.confidence, reverse=True)[
            : self._max_boxes
        ]
        return sorted(top_boxes, key=lambda item: (item.y_min, item.x_min))


@dataclass(frozen=True)
class PipelinePresetSpec:
    key: str
    label: str
    uses_dip: bool
    detector_kind: str


class SafeRecognizerWrapper(BaseTextRecognizer):
    def __init__(
        self,
        primary: BaseTextRecognizer,
        fallback: BaseTextRecognizer | None = None,
    ) -> None:
        self._primary = primary
        self._fallback = fallback
        self._last_error: str | None = None

    @property
    def name(self) -> str:
        return self._primary.name

    @property
    def last_error(self) -> str | None:
        return self._last_error

    def take_last_error(self) -> str | None:
        error = self._last_error
        self._last_error = None
        return error

    def recognize(self, roi_image: np.ndarray) -> tuple[str, float]:
        try:
            return self._primary.recognize(roi_image)
        except Exception as exc:
            self._last_error = str(exc)
            if self._fallback is not None:
                try:
                    return self._fallback.recognize(roi_image)
                except Exception:
                    return ("", 0.0)
            return ("", 0.0)


class PipelineFactory:
    PRESETS: ClassVar[tuple[PipelinePresetSpec, ...]] = (
        PipelinePresetSpec(
            key="baseline_classical",
            label="1. Baseline Cổ Điển (Sobel + OCR)",
            uses_dip=False,
            detector_kind="classical_sobel",
        ),
        PipelinePresetSpec(
            key="dip_classical",
            label="2. DIP + Cổ Điển (HSI-I + Sobel + OCR)",
            uses_dip=True,
            detector_kind="classical_sobel",
        ),
        PipelinePresetSpec(
            key="dip_deep_cnn",
            label="3. DIP + Deep CNN (Mục 12.2)",
            uses_dip=True,
            detector_kind="hybrid_cnn",
        ),
        PipelinePresetSpec(
            key="dip_opencv_east",
            label="4. DIP + OpenCV EAST (.pb)",
            uses_dip=True,
            detector_kind="opencv_east",
        ),
    )

    DEFAULT_CNN_WEIGHTS: ClassVar[tuple[Path, ...]] = (
        Path("outputs/best_text_cnn.pth"),
        Path("outputs/train_text_cnn/best_text_cnn.pth"),
    )
    DEFAULT_CHARACTER_CNN_WEIGHTS: ClassVar[tuple[Path, ...]] = (
        Path("outputs/best_character_cnn.pth"),
        Path("data/models/best_character_cnn.pth"),
    )
    DEFAULT_EAST_MODELS: ClassVar[tuple[Path, ...]] = (
        Path("outputs/frozen_east_text_detection.pb"),
        Path("data/models/frozen_east_text_detection.pb"),
    )

    @classmethod
    def get_preset_keys(cls) -> tuple[str, ...]:
        return tuple(spec.key for spec in cls.PRESETS)

    @classmethod
    def find_default_cnn_weights(cls) -> Path | None:
        for candidate in cls.DEFAULT_CNN_WEIGHTS:
            if candidate.is_file():
                return candidate
        return None

    @classmethod
    def find_default_character_cnn_weights(cls) -> Path | None:
        for candidate in cls.DEFAULT_CHARACTER_CNN_WEIGHTS:
            if candidate.is_file():
                return candidate
        return None

    @classmethod
    def find_default_east_model(cls) -> Path | None:
        for candidate in cls.DEFAULT_EAST_MODELS:
            if candidate.is_file():
                return candidate
        return None

    def build_dip_preprocessors(self) -> list[BasePreprocessor]:
        return build_default_dip_preprocessors()

    def build_roi_preprocessors(self) -> list[BasePreprocessor]:
        return []

    def build_recognizer(
        self,
        recognizer_kind: str = "tesseract",
        language: str = "eng",
        ocr_backend: Any | None = None,
        disable_dawg: bool = True,
    ) -> BaseTextRecognizer:
        if recognizer_kind == "character_cnn":
            weights_path = self.find_default_character_cnn_weights()
            if weights_path is None:
                raise FileNotFoundError(
                    "Character CNN weights not found: expected "
                    + " or ".join(
                        str(path) for path in self.DEFAULT_CHARACTER_CNN_WEIGHTS
                    )
                )
            return CharacterCNNRecognizer(weights_path=weights_path)
        if recognizer_kind != "tesseract":
            raise ValueError(f"Unsupported recognizer_kind: {recognizer_kind}")

        tesseract_cmd = resolve_tesseract_cmd()
        resolved_language = resolve_ocr_language(
            preferred=language,
            tesseract_cmd=tesseract_cmd,
            ocr_backend=ocr_backend,
        )
        primary = TesseractTextRecognizer(
            language=resolved_language,
            tesseract_cmd=tesseract_cmd,
            ocr_backend=ocr_backend,
            disable_dawg=disable_dawg,
        )
        return SafeRecognizerWrapper(primary=primary, fallback=None)

    def build_detector(
        self,
        detector_kind: str,
        cnn_weights_path: Path | None = None,
        east_model_path: Path | None = None,
        east_net: Any | None = None,
    ) -> BaseTextDetector:
        if detector_kind == "classical_sobel":
            return ClassicalMorphologyTextDetector(edge_method="sobel")
        if detector_kind == "hybrid_cnn":
            resolved_weights = (
                cnn_weights_path
                if cnn_weights_path is not None
                else self.find_default_cnn_weights()
            )
            proposal_detector = build_text_proposal_detector()
            return HybridCNNTextDetector(
                proposal_detector=proposal_detector,
                weights_path=resolved_weights,
                confidence_threshold=0.45,
            )
        if detector_kind == "opencv_east":
            resolved_east = (
                east_model_path
                if east_model_path is not None
                else self.find_default_east_model()
            )
            if resolved_east is None and east_net is None:
                raise FileNotFoundError(
                    "EAST .pb model not found. Select frozen_east_text_detection.pb"
                )
            return OpenCVEastTextDetector(
                model_path=resolved_east or Path("frozen_east_text_detection.pb"),
                input_width=EAST_INPUT_SIZE,
                input_height=EAST_INPUT_SIZE,
                net=east_net,
            )
        raise ValueError(f"Unsupported detector_kind: {detector_kind}")

    def build_pipeline(
        self,
        preset_key: str,
        recognizer_kind: str = "tesseract",
        cnn_weights_path: Path | None = None,
        east_model_path: Path | None = None,
        language: str = "eng",
        ocr_backend: Any | None = None,
        east_net: Any | None = None,
        disable_dawg: bool = True,
        overlay_label_mode: str = "full",
    ) -> TextDetectionOCRPipeline:
        preset = next(
            (spec for spec in self.PRESETS if spec.key == preset_key),
            None,
        )
        if preset is None:
            raise ValueError(f"Unsupported preset_key: {preset_key}")

        preprocessors = self.build_dip_preprocessors() if preset.uses_dip else []
        roi_preprocessors = self.build_roi_preprocessors() if preset.uses_dip else []
        detector = self.build_detector(
            detector_kind=preset.detector_kind,
            cnn_weights_path=cnn_weights_path,
            east_model_path=east_model_path,
            east_net=east_net,
        )
        recognizer = self.build_recognizer(
            recognizer_kind=recognizer_kind,
            language=language,
            ocr_backend=ocr_backend,
            disable_dawg=disable_dawg,
        )
        return TextDetectionOCRPipeline(
            preprocessors=preprocessors,
            detector=detector,
            recognizer=recognizer,
            roi_preprocessors=roi_preprocessors,
            roi_padding_px=4,
            roi_padding_x=6 if preset.uses_dip else None,
            roi_padding_y=4 if preset.uses_dip else None,
            overlay_label_mode=overlay_label_mode,
            ocr_skip_stages=DEFAULT_OCR_SKIP_STAGES if preset.uses_dip else (),
        )


class PipelineWorker(_ThreadBase):
    if pyqtSignal is not None:
        preview_ready = pyqtSignal(object, float)
        result_ready = pyqtSignal(object, float)
        recognition_error_changed = pyqtSignal(str)
        status_changed = pyqtSignal(str)
        error_occurred = pyqtSignal(str)
        stream_finished = pyqtSignal()

    def __init__(
        self,
        pipeline: TextDetectionOCRPipeline,
        parent: Any | None = None,
        stream_max_width: int = 640,
        stream_max_boxes: int = 8,
        ocr_interval_s: float = 0.4,
    ) -> None:
        _require_pyqt6()
        super().__init__(parent)
        self._pipeline = pipeline
        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._image_source: np.ndarray | None = None
        self._stream_source: str | int | None = None
        self._latest_raw_frame: np.ndarray | None = None
        self._stop_requested = False
        self._stream_max_width = max(160, stream_max_width)
        self._stream_max_boxes = max(1, stream_max_boxes)
        self._ocr_interval_s = max(0.05, ocr_interval_s)

    def set_pipeline(self, pipeline: TextDetectionOCRPipeline) -> None:
        with self._lock:
            self._pipeline = pipeline

    def reload_detector_weights(self, weights_path: Path) -> bool:
        with self._lock, self._model_lock:
            detector = self._pipeline._detector
            reload_fn = getattr(detector, "reload_weights", None)
            if callable(reload_fn):
                reload_fn(weights_path)
                return True
            return False

    def set_image_source(self, image: np.ndarray) -> None:
        validate_image(image)
        self._image_source = image.copy()
        self._stream_source = None
        with self._lock:
            self._latest_raw_frame = None
        self._stop_requested = False

    def set_stream_source(self, source: str | int) -> None:
        self._stream_source = source
        self._image_source = None
        with self._lock:
            self._latest_raw_frame = None
        self._stop_requested = False

    def get_latest_raw_frame(self) -> np.ndarray | None:
        with self._lock:
            if self._latest_raw_frame is None:
                return None
            return self._latest_raw_frame.copy()

    def stop_processing(self) -> None:
        self._stop_requested = True
        self.requestInterruption()

    def run(self) -> None:
        if self._image_source is not None:
            self._run_single_image(self._image_source)
            self.stream_finished.emit()
            return

        if self._stream_source is not None:
            self._run_video_stream(self._stream_source)
            self.stream_finished.emit()

    def _get_pipeline(self) -> TextDetectionOCRPipeline:
        with self._lock:
            return self._pipeline

    def _emit_recognition_error(self, pipeline: TextDetectionOCRPipeline) -> None:
        recognizer = getattr(pipeline, "_recognizer", None)
        take_error = getattr(recognizer, "take_last_error", None)
        error = take_error() if callable(take_error) else None
        self.recognition_error_changed.emit(error or "")

    def _run_single_image(self, image: np.ndarray) -> None:
        try:
            self.status_changed.emit("Đang xử lý ảnh...")
            pipeline = self._get_pipeline()
            with self._model_lock:
                result = pipeline.run(image)
            if self._stop_requested or self.isInterruptionRequested():
                return
            fps = 1000.0 / max(1.0, result.elapsed_ms)
            self.result_ready.emit(result, fps)
            self._emit_recognition_error(pipeline)
            self.status_changed.emit("Đã xử lý xong ảnh.")
        except Exception as exc:
            self.error_occurred.emit(str(exc))

    def _run_stream_inference(
        self,
        stream_pipeline: TextDetectionOCRPipeline,
        frame: np.ndarray,
    ) -> PipelineResult:
        with self._model_lock:
            return stream_pipeline.run(frame)

    def _build_stream_pipeline(
        self,
        base_pipeline: TextDetectionOCRPipeline,
    ) -> TextDetectionOCRPipeline:
        detector = base_pipeline._detector
        if isinstance(detector, OpenCVEastTextDetector):
            detector = detector.with_input_size(EAST_LIVE_INPUT_SIZE)
        return TextDetectionOCRPipeline(
            preprocessors=list(base_pipeline._preprocessors),
            detector=TopKDetectorWrapper(
                detector,
                max_boxes=self._stream_max_boxes,
            ),
            recognizer=base_pipeline._recognizer,
            roi_preprocessors=list(base_pipeline._roi_preprocessors),
            roi_padding_px=base_pipeline._roi_padding_px,
            roi_padding_x=base_pipeline._roi_padding_x,
            roi_padding_y=base_pipeline._roi_padding_y,
            overlay_label_mode=base_pipeline._overlay_label_mode,
            ocr_skip_stages=tuple(base_pipeline._ocr_skip_stages),
        )

    def _run_video_stream(self, source: str | int) -> None:
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            self.error_occurred.emit(f"Không thể mở nguồn video/camera: {source}")
            return

        self.status_changed.emit(f"Đang phát trực tiếp từ nguồn: {source}")
        latest_detections: list[RecognizedText] = []
        pending_future: Future[PipelineResult] | None = None
        stream_pipeline = self._build_stream_pipeline(self._get_pipeline())
        last_ocr_submit = 0.0
        ema_fps = 0.0
        prev_tick = perf_counter()
        executor = ThreadPoolExecutor(max_workers=1)

        try:
            while not self._stop_requested and not self.isInterruptionRequested():
                ok, raw_frame = capture.read()
                if not ok or raw_frame is None:
                    break

                with self._lock:
                    self._latest_raw_frame = raw_frame.copy()

                frame = resize_frame_for_stream(raw_frame, self._stream_max_width)
                now = perf_counter()
                inst_fps = 1.0 / max(1e-4, now - prev_tick)
                ema_fps = (
                    inst_fps if ema_fps == 0.0 else (0.8 * ema_fps + 0.2 * inst_fps)
                )
                prev_tick = now

                if pending_future is not None and pending_future.done():
                    try:
                        ocr_result = pending_future.result()
                        latest_detections = map_detections_to_source_frame(
                            ocr_result.detections,
                            ocr_result.source_to_preprocessed,
                            (frame.shape[1], frame.shape[0]),
                        )
                        self.result_ready.emit(ocr_result, ema_fps)
                        self._emit_recognition_error(stream_pipeline)
                    except Exception as exc:
                        self.error_occurred.emit(str(exc))
                    pending_future = None

                if (
                    pending_future is None
                    and (now - last_ocr_submit) >= self._ocr_interval_s
                ):
                    stream_pipeline = self._build_stream_pipeline(self._get_pipeline())
                    pending_future = executor.submit(
                        self._run_stream_inference,
                        stream_pipeline,
                        frame.copy(),
                    )
                    last_ocr_submit = now

                rendered = draw_ocr_overlay(frame, latest_detections)
                self.preview_ready.emit(rendered, ema_fps)
        except Exception as exc:
            self.error_occurred.emit(str(exc))
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
            capture.release()
            self.status_changed.emit("Đã dừng luồng phát.")


def build_default_feedback_workflow(
    base_config_path: Path = Path("configs/default.yaml"),
    override_config_path: Path = Path("configs/kaggle.yaml"),
) -> FeedbackRetrainWorkflow:
    override_path = override_config_path if override_config_path.is_file() else None
    merged = load_merged_config(
        base_config_path=base_config_path,
        override_config_path=override_path,
    )
    sync_config = KaggleSyncConfig.from_config_dict(merged)
    return FeedbackRetrainWorkflow(config=sync_config)


class FeedbackSyncWorker(_ThreadBase):
    if pyqtSignal is not None:
        status_changed = pyqtSignal(str)
        save_completed = pyqtSignal(object)
        weights_ready = pyqtSignal(object)
        error_occurred = pyqtSignal(str)

    def __init__(
        self,
        workflow: FeedbackRetrainWorkflow,
        action: str,
        result: PipelineResult | None = None,
        detections_override: list[RecognizedText] | None = None,
        upload_approved: bool = False,
        poll_interval_seconds: float = 30.0,
        timeout_seconds: float = 1800.0,
        parent: Any | None = None,
    ) -> None:
        _require_pyqt6()
        if action not in ("save", "wait_pull"):
            raise ValueError(f"Unsupported feedback action: {action}")
        super().__init__(parent)
        self._workflow = workflow
        self._action = action
        self._result = result
        self._detections_override = detections_override
        self._upload_approved = upload_approved
        self._poll_interval_seconds = poll_interval_seconds
        self._timeout_seconds = timeout_seconds
        self._stop_event = threading.Event()

    def stop_sync(self) -> None:
        self._stop_event.set()
        self.requestInterruption()

    def run(self) -> None:
        try:
            if self._action == "save":
                if self._result is None:
                    raise ValueError("result is required for save action")
                self.status_changed.emit("Đang lưu mẫu học lại...")
                workflow_result = self._workflow.save_and_process(
                    result=self._result,
                    detections_override=self._detections_override,
                    allow_sync=self._upload_approved,
                )
                self.save_completed.emit(workflow_result)
                return

            self.status_changed.emit("Đang kiểm tra trạng thái train trên Kaggle...")
            sync_result = self._workflow.wait_and_pull_weights(
                poll_interval_seconds=self._poll_interval_seconds,
                timeout_seconds=self._timeout_seconds,
                on_status=self._emit_kernel_status,
                should_stop=self._stop_event.is_set,
            )
            self.weights_ready.emit(sync_result)
        except Exception as exc:
            self.error_occurred.emit(str(exc))

    def _emit_kernel_status(self, status: KernelStatusResult) -> None:
        self.status_changed.emit(status.message)
