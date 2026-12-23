import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageOps

from src.app.worker import (
    FeedbackSyncWorker,
    PipelineFactory,
    PipelineWorker,
    build_default_feedback_workflow,
    extract_display_artifacts,
    format_stage_caption,
    resolve_tesseract_cmd,
)
from src.core.image_utils import (
    bgr_to_rgb,
    draw_ocr_overlay,
    ensure_uint8,
    validate_image,
)
from src.core.models import PipelineResult, PipelineStageArtifact, RecognizedText
from src.pipeline.feedback_sync import (
    FeedbackRetrainWorkflow,
    FeedbackWorkflowResult,
    KaggleSyncConfig,
    SyncActionResult,
)
from src.pipeline.ocr_pipeline import TextDetectionOCRPipeline

try:
    from PyQt6.QtCore import QEvent, QRectF, Qt, pyqtSignal
    from PyQt6.QtGui import QColor, QImage, QPainter, QPixmap
    from PyQt6.QtWidgets import (
        QApplication,
        QComboBox,
        QFileDialog,
        QFrame,
        QGraphicsPixmapItem,
        QGraphicsScene,
        QGraphicsView,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QMainWindow,
        QMessageBox,
        QPushButton,
        QScrollArea,
        QSplitter,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )
except ModuleNotFoundError:
    QEvent = None
    QRectF = None
    Qt = None
    pyqtSignal = None
    QColor = None
    QImage = None
    QPainter = None
    QPixmap = None
    QApplication = None
    QComboBox = None
    QFileDialog = None
    QFrame = None
    QGraphicsPixmapItem = None
    QGraphicsScene = None
    QGraphicsView = None
    QHBoxLayout = None
    QHeaderView = None
    QLabel = None
    QMainWindow = None
    QMessageBox = None
    QPushButton = None
    QScrollArea = None
    QSplitter = None
    QTableWidget = None
    QTableWidgetItem = None
    QVBoxLayout = None
    QWidget = None

_WindowBase = QMainWindow if QMainWindow is not None else object
_GraphicsViewBase = QGraphicsView if QGraphicsView is not None else object


def _require_pyqt6() -> None:
    if QMainWindow is None or QImage is None:
        raise RuntimeError("PyQt6 is required to launch MainWindow")


def load_image_bgr(
    path: str | Path,
    max_side: int = 1600,
) -> np.ndarray | None:
    try:
        with Image.open(path) as handle:
            oriented = ImageOps.exif_transpose(handle).convert("RGB")
            width, height = oriented.size
            longest_side = max(width, height)
            if max_side > 0 and longest_side > max_side:
                scale = max_side / float(longest_side)
                resized_size = (
                    max(1, round(width * scale)),
                    max(1, round(height * scale)),
                )
                oriented = oriented.resize(resized_size, Image.Resampling.LANCZOS)
            rgb = np.asarray(oriented, dtype=np.uint8)
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except (OSError, ValueError):
        return None


def ndarray_to_qimage(image: np.ndarray) -> Any:
    _require_pyqt6()
    validate_image(image)
    uint8_image = ensure_uint8(image)
    if uint8_image.ndim == 2:
        contiguous = np.ascontiguousarray(uint8_image)
        height, width = contiguous.shape
        return QImage(
            contiguous.data,
            width,
            height,
            width,
            QImage.Format.Format_Grayscale8,
        ).copy()

    rgb = np.ascontiguousarray(bgr_to_rgb(uint8_image))
    height, width, channels = rgb.shape
    return QImage(
        rgb.data,
        width,
        height,
        width * channels,
        QImage.Format.Format_RGB888,
    ).copy()


class ZoomableImageView(_GraphicsViewBase):
    MIN_ZOOM_FACTOR = 0.5
    MAX_ZOOM_FACTOR = 12.0

    if pyqtSignal is not None:
        zoom_changed = pyqtSignal(float)

    def __init__(
        self,
        placeholder_text: str = "",
        parent: Any | None = None,
    ) -> None:
        _require_pyqt6()
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self._pixmap_item = QGraphicsPixmapItem()
        self._pixmap_item.setTransformationMode(
            Qt.TransformationMode.SmoothTransformation
        )
        self._scene.addItem(self._pixmap_item)
        self._placeholder_item = self._scene.addText(placeholder_text)
        self._placeholder_item.setDefaultTextColor(QColor("#dcdcdc"))

        self._has_pixmap = False
        self._zoom_factor = 1.0
        self._is_fitted = True
        self._last_pixmap_size: tuple[int, int] | None = None

        self.setScene(self._scene)
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setStyleSheet(
            "background-color: #1e1e1e; color: #dcdcdc; border: 1px solid #3c3c3c;"
        )
        self.grabGesture(Qt.GestureType.PinchGesture)
        self.viewport().grabGesture(Qt.GestureType.PinchGesture)

    @property
    def zoom_factor(self) -> float:
        return self._zoom_factor

    def pixmap(self) -> Any:
        if not self._has_pixmap:
            return None
        return self._pixmap_item.pixmap()

    def set_pixmap(self, pixmap: Any, reset_zoom: bool = False) -> None:
        self._pixmap_item.setPixmap(pixmap)
        self._placeholder_item.setVisible(False)
        self._has_pixmap = True
        self._scene.setSceneRect(QRectF(pixmap.rect()))
        new_size = (pixmap.width(), pixmap.height())
        if reset_zoom or self._last_pixmap_size != new_size or self._is_fitted:
            self.reset_zoom()
        self._last_pixmap_size = new_size

    def reset_zoom(self) -> None:
        if not self._has_pixmap:
            return
        self.resetTransform()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom_factor = 1.0
        self._is_fitted = True
        self.zoom_changed.emit(self._zoom_factor)

    def apply_zoom_factor(self, factor: float) -> None:
        if not self._has_pixmap or factor <= 0.0:
            return
        target = max(
            self.MIN_ZOOM_FACTOR,
            min(self.MAX_ZOOM_FACTOR, self._zoom_factor * factor),
        )
        applied = target / self._zoom_factor
        if abs(applied - 1.0) < 1e-4:
            return
        self.scale(applied, applied)
        self._zoom_factor = target
        self._is_fitted = False
        self.zoom_changed.emit(self._zoom_factor)

    def _handle_native_gesture(self, event: Any) -> bool:
        if event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture:
            factor = 1.0 + float(event.value())
            if factor > 0.0:
                self.apply_zoom_factor(factor)
            event.accept()
            return True
        return False

    def _handle_gesture_event(self, event: Any) -> bool:
        pinch = event.gesture(Qt.GestureType.PinchGesture)
        if pinch is None:
            return False
        scale_factor = float(pinch.scaleFactor())
        if scale_factor > 0.0 and abs(scale_factor - 1.0) > 1e-4:
            self.apply_zoom_factor(scale_factor)
        event.accept()
        return True

    def viewportEvent(self, event: Any) -> bool:
        event_type = event.type()
        if event_type == QEvent.Type.NativeGesture:
            if self._handle_native_gesture(event):
                return True
        elif event_type == QEvent.Type.Gesture:
            if self._handle_gesture_event(event):
                return True
        return super().viewportEvent(event)

    def event(self, event: Any) -> bool:
        event_type = event.type()
        if event_type == QEvent.Type.NativeGesture:
            if self._handle_native_gesture(event):
                return True
        elif event_type == QEvent.Type.Gesture:
            if self._handle_gesture_event(event):
                return True
        return super().event(event)

    def wheelEvent(self, event: Any) -> None:
        if not self._has_pixmap:
            super().wheelEvent(event)
            return
        if bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            delta = event.angleDelta().y() or event.pixelDelta().y()
            if delta != 0:
                self.apply_zoom_factor(1.0015**delta)
            event.accept()
            return
        super().wheelEvent(event)

    def mouseDoubleClickEvent(self, event: Any) -> None:
        if self._has_pixmap:
            self.reset_zoom()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._has_pixmap and self._is_fitted:
            self.reset_zoom()


class MainWindow(_WindowBase):
    def __init__(
        self,
        factory: PipelineFactory | None = None,
        feedback_workflow: FeedbackRetrainWorkflow | None = None,
    ) -> None:
        _require_pyqt6()
        super().__init__()
        self._factory = PipelineFactory() if factory is None else factory
        self._feedback_workflow = (
            feedback_workflow
            if feedback_workflow is not None
            else self._init_default_feedback_workflow()
        )
        self._cnn_weights_path: Path | None = self._factory.find_default_cnn_weights()
        self._east_model_path: Path | None = self._factory.find_default_east_model()
        self._current_image: np.ndarray | None = None
        self._last_result: PipelineResult | None = None
        self._displayed_image: np.ndarray | None = None
        self._worker: PipelineWorker | None = None
        self._feedback_worker: FeedbackSyncWorker | None = None
        self._pending_launch: Callable[[], None] | None = None
        self._camera_active = False

        self.setWindowTitle("HCM-UTE Xử Lý Ảnh Số — Nhận Dạng Chữ Trong Ảnh (OCR)")
        self.resize(1320, 840)
        self._build_ui()
        self._refresh_feedback_status_label()
        self._apply_initial_pipeline()

    def _init_default_feedback_workflow(self) -> FeedbackRetrainWorkflow | None:
        try:
            return build_default_feedback_workflow()
        except Exception:
            return None

    def _build_ui(self) -> None:
        central = QWidget(self)
        root_layout = QVBoxLayout(central)
        root_layout.setContentsMargins(10, 10, 10, 10)
        root_layout.setSpacing(8)

        root_layout.addLayout(self._build_controls_bar())
        root_layout.addWidget(self._build_main_splitter(), stretch=4)
        root_layout.addWidget(self._build_intermediate_strip(), stretch=1)

        self.setCentralWidget(central)
        self.statusBar().showMessage("Sẵn sàng")

    def _build_controls_bar(self) -> Any:
        container = QVBoxLayout()
        container.setContentsMargins(0, 0, 0, 0)
        container.setSpacing(6)

        config_row = QHBoxLayout()
        config_row.setSpacing(10)

        action_row = QHBoxLayout()
        action_row.setSpacing(10)

        self.preset_combo = QComboBox()
        for spec in self._factory.PRESETS:
            self.preset_combo.addItem(spec.label, spec.key)
        self.preset_combo.currentIndexChanged.connect(self._on_pipeline_config_changed)

        self.recognizer_combo = QComboBox()
        self.recognizer_combo.addItem("Tesseract OCR", "tesseract")
        if self._factory.find_default_character_cnn_weights() is not None:
            self.recognizer_combo.addItem("Character CNN", "character_cnn")
        self.recognizer_combo.currentIndexChanged.connect(
            self._on_pipeline_config_changed
        )

        self.language_combo = QComboBox()
        self.language_combo.addItem("Tiếng Anh (eng)", "eng")
        self.language_combo.setEnabled(False)
        self.language_combo.currentIndexChanged.connect(
            self._on_pipeline_config_changed
        )

        self.label_mode_combo = QComboBox()
        self.label_mode_combo.addItem("Chỉ hiện số #STT", "index")
        self.label_mode_combo.addItem("Nhãn đầy đủ", "full")
        self.label_mode_combo.currentIndexChanged.connect(self._on_label_mode_changed)

        self.cnn_weights_btn = QPushButton("Trọng số CNN (.pth)")
        self.cnn_weights_btn.clicked.connect(self._select_cnn_weights)

        self.east_weights_btn = QPushButton("Mô hình EAST (.pb)")
        self.east_weights_btn.clicked.connect(self._select_east_model)

        self.open_image_btn = QPushButton("Mở Ảnh")
        self.open_image_btn.clicked.connect(self._open_image_dialog)

        self.open_video_btn = QPushButton("Mở Video")
        self.open_video_btn.clicked.connect(self._open_video_dialog)

        self.camera_btn = QPushButton("Bật Camera")
        self.camera_btn.clicked.connect(self._start_camera)

        self.capture_btn = QPushButton("Chụp & Nhận diện")
        self.capture_btn.setEnabled(False)
        self.capture_btn.clicked.connect(self._capture_camera_frame)

        self.stop_btn = QPushButton("Dừng")
        self.stop_btn.clicked.connect(self._stop_worker)

        self.save_btn = QPushButton("Lưu Kết Quả")
        self.save_btn.clicked.connect(self._save_displayed_image)

        config_row.addWidget(QLabel("Cấu hình:"))
        config_row.addWidget(self.preset_combo, stretch=3)
        config_row.addWidget(QLabel("Bộ đọc OCR:"))
        config_row.addWidget(self.recognizer_combo, stretch=2)
        config_row.addWidget(QLabel("Ngôn ngữ:"))
        config_row.addWidget(self.language_combo, stretch=2)
        config_row.addWidget(QLabel("Nhãn:"))
        config_row.addWidget(self.label_mode_combo, stretch=1)

        action_row.addWidget(self.cnn_weights_btn)
        action_row.addWidget(self.east_weights_btn)
        action_row.addStretch(1)
        action_row.addWidget(self.open_image_btn)
        action_row.addWidget(self.open_video_btn)
        action_row.addWidget(self.camera_btn)
        action_row.addWidget(self.capture_btn)
        action_row.addWidget(self.stop_btn)
        action_row.addWidget(self.save_btn)

        container.addLayout(config_row)
        container.addLayout(action_row)
        return container

    def _build_main_splitter(self) -> Any:
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        metrics_row = QHBoxLayout()
        self.fps_label = QLabel("FPS: 0.0")
        self.latency_label = QLabel("Độ trễ: 0.0 ms")
        self.count_label = QLabel("Số vùng chữ: 0")
        self.zoom_label = QLabel("Zoom: 100%")
        self.stage_label = QLabel("Đang xem: Ảnh kết quả")
        self.reset_view_btn = QPushButton("Xem Ảnh Kết Quả")
        self.reset_view_btn.clicked.connect(self._show_overlay_view)

        metrics_row.addWidget(self.fps_label)
        metrics_row.addWidget(self.latency_label)
        metrics_row.addWidget(self.count_label)
        metrics_row.addWidget(self.zoom_label)
        metrics_row.addWidget(self.stage_label, stretch=1)
        metrics_row.addWidget(self.reset_view_btn)
        left_layout.addLayout(metrics_row)

        self.preview_view = ZoomableImageView(
            "Chọn Ảnh, Video hoặc Bật Camera để bắt đầu"
        )
        self.preview_view.setMinimumSize(640, 420)
        self.preview_view.zoom_changed.connect(self._on_zoom_changed)
        self.preview_label = self.preview_view
        left_layout.addWidget(self.preview_view, stretch=1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Kết quả nhận dạng chữ (OCR)"))

        self.ocr_error_label = QLabel()
        self.ocr_error_label.setTextFormat(Qt.TextFormat.PlainText)
        self.ocr_error_label.setWordWrap(True)
        self.ocr_error_label.setStyleSheet("color: #e74c3c; font-weight: bold;")
        self.ocr_error_label.hide()
        right_layout.addWidget(self.ocr_error_label)

        self.results_table = QTableWidget(0, 4)
        self.results_table.setHorizontalHeaderLabels(
            ["STT", "Văn bản", "Độ tin cậy", "Tọa độ (x1, y1, x2, y2)"]
        )
        header = self.results_table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        right_layout.addWidget(self.results_table)

        feedback_row = QHBoxLayout()
        self.feedback_status_label = QLabel("Chờ đồng bộ: 0/10")
        self.save_feedback_btn = QPushButton("Lưu Mẫu Học Lại")
        self.save_feedback_btn.clicked.connect(self._save_feedback_sample)
        self.pull_weights_btn = QPushButton("Tải & Nạp Trọng Số Mới")
        self.pull_weights_btn.clicked.connect(self._pull_latest_weights)

        feedback_row.addWidget(self.feedback_status_label, stretch=1)
        feedback_row.addWidget(self.save_feedback_btn)
        feedback_row.addWidget(self.pull_weights_btn)
        right_layout.addLayout(feedback_row)

        splitter.addWidget(left_panel)
        splitter.addWidget(right_panel)
        splitter.setSizes([880, 400])
        return splitter

    def _build_intermediate_strip(self) -> Any:
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(
            QLabel("Dải ảnh trung gian từng bước tiền xử lý DIP (bấm để phóng to)")
        )

        self.stages_scroll = QScrollArea()
        self.stages_scroll.setWidgetResizable(True)
        self.stages_scroll.setFixedHeight(168)

        self._stages_host = QWidget()
        self._stages_layout = QHBoxLayout(self._stages_host)
        self._stages_layout.setContentsMargins(6, 6, 6, 6)
        self._stages_layout.setSpacing(10)
        self._stages_layout.addStretch(1)
        self.stages_scroll.setWidget(self._stages_host)

        layout.addWidget(self.stages_scroll)
        return container

    def _connect_worker_signals(self, worker: PipelineWorker) -> None:
        worker.preview_ready.connect(self._on_preview_ready)
        worker.result_ready.connect(self._on_result_ready)
        worker.recognition_error_changed.connect(self._on_recognition_error_changed)
        worker.status_changed.connect(self.statusBar().showMessage)
        worker.error_occurred.connect(self._on_worker_error)
        worker.stream_finished.connect(self._on_stream_finished)
        worker.finished.connect(self._run_pending_launch)

    def _apply_initial_pipeline(self) -> None:
        pipeline = self._try_build_active_pipeline()
        if pipeline is None:
            return
        self._worker = PipelineWorker(pipeline=pipeline, parent=self)
        self._connect_worker_signals(self._worker)

    def _try_build_active_pipeline(self) -> Any | None:
        preset_key = str(self.preset_combo.currentData())
        recognizer_kind = str(self.recognizer_combo.currentData())
        language = str(self.language_combo.currentData())
        overlay_label_mode = str(self.label_mode_combo.currentData())
        try:
            pipeline = self._factory.build_pipeline(
                preset_key=preset_key,
                recognizer_kind=recognizer_kind,
                cnn_weights_path=self._cnn_weights_path,
                east_model_path=self._east_model_path,
                language=language,
                overlay_label_mode=overlay_label_mode,
            )
            if recognizer_kind == "tesseract" and resolve_tesseract_cmd() is None:
                self.statusBar().showMessage(
                    "Cảnh báo: Chưa tìm thấy tesseract.exe — hãy cài Tesseract OCR."
                )
            return pipeline
        except Exception as exc:
            self.statusBar().showMessage(f"Lỗi cấu hình: {exc}")
            return None

    def _on_label_mode_changed(self) -> None:
        if self._last_result is not None:
            self._show_overlay_view()

    def _on_pipeline_config_changed(self) -> None:
        pipeline = self._try_build_active_pipeline()
        if pipeline is None:
            return
        if self._worker is None:
            self._worker = PipelineWorker(pipeline=pipeline, parent=self)
            self._connect_worker_signals(self._worker)
        else:
            self._worker.set_pipeline(pipeline)

        if self._current_image is not None:
            self.run_on_image(self._current_image)

    def _select_cnn_weights(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn tệp trọng số TextRegionCNN",
            str(Path("outputs")),
            "Trọng số PyTorch (*.pth *.pt);;Tất cả tệp (*)",
        )
        if selected:
            self._cnn_weights_path = Path(selected)
            self.statusBar().showMessage(f"Trọng số CNN: {self._cnn_weights_path.name}")
            self._on_pipeline_config_changed()

    def _select_east_model(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn tệp mô hình OpenCV EAST (.pb)",
            str(Path("outputs")),
            "Mô hình TensorFlow (*.pb);;Tất cả tệp (*)",
        )
        if selected:
            self._east_model_path = Path(selected)
            self.statusBar().showMessage(f"Mô hình EAST: {self._east_model_path.name}")
            self._on_pipeline_config_changed()

    def _open_image_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn ảnh tài liệu",
            str(Path("data")),
            "Ảnh (*.png *.jpg *.jpeg *.bmp);;Tất cả tệp (*)",
        )
        if not selected:
            return
        image = load_image_bgr(selected, max_side=2200)
        if image is None:
            QMessageBox.warning(self, "Lỗi đọc ảnh", f"Không thể đọc ảnh: {selected}")
            return
        self.run_on_image(image)

    def _open_video_dialog(self) -> None:
        selected, _ = QFileDialog.getOpenFileName(
            self,
            "Chọn tệp video",
            str(Path("data")),
            "Video (*.mp4 *.avi *.mov *.mkv);;Tất cả tệp (*)",
        )
        if selected:
            self._start_stream(selected)

    def _start_camera(self) -> None:
        self._start_stream(0, enable_capture=True)

    def _capture_camera_frame(self) -> None:
        if self._worker is None:
            return
        captured = self._worker.get_latest_raw_frame()
        if captured is None:
            self.statusBar().showMessage("Chưa nhận được khung hình từ camera.")
            return
        self._camera_active = False
        self.capture_btn.setEnabled(False)
        self.run_on_image(captured)

    def run_on_image(self, image: np.ndarray) -> None:
        self._request_worker_stop()
        self._current_image = image.copy()
        self._display_main_image(
            self._current_image, "Ảnh gốc (Đang xử lý...)", reset_zoom=True
        )
        pipeline = self._try_build_active_pipeline()
        if pipeline is None or self._worker is None:
            QMessageBox.warning(
                self,
                "Thiếu cấu hình mô hình",
                self.statusBar().currentMessage(),
            )
            return
        self._launch_when_idle(
            partial(self._launch_image, self._worker, pipeline, self._current_image)
        )

    def _launch_image(
        self,
        worker: PipelineWorker,
        pipeline: TextDetectionOCRPipeline,
        image: np.ndarray,
    ) -> None:
        self.statusBar().showMessage("Đang xử lý ảnh...")
        worker.set_pipeline(pipeline)
        worker.set_image_source(image)
        worker.start()

    def _start_stream(
        self,
        source: str | int,
        enable_capture: bool = False,
    ) -> None:
        self._request_worker_stop()
        pipeline = self._try_build_active_pipeline()
        if pipeline is None or self._worker is None:
            return
        self._current_image = None
        self._launch_when_idle(
            partial(self._launch_stream, self._worker, pipeline, source, enable_capture)
        )

    def _launch_stream(
        self,
        worker: PipelineWorker,
        pipeline: TextDetectionOCRPipeline,
        source: str | int,
        enable_capture: bool,
    ) -> None:
        self._camera_active = enable_capture
        self.capture_btn.setEnabled(enable_capture)
        worker.set_pipeline(pipeline)
        worker.set_stream_source(source)
        worker.start()

    def _launch_when_idle(self, launch: Callable[[], None]) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._pending_launch = launch
            self.statusBar().showMessage("Đang chờ lượt xử lý trước kết thúc...")
            return
        launch()

    def _run_pending_launch(self) -> None:
        launch = self._pending_launch
        self._pending_launch = None
        if launch is not None:
            self._launch_when_idle(launch)

    def _request_worker_stop(self) -> None:
        self._pending_launch = None
        self._camera_active = False
        self.capture_btn.setEnabled(False)
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop_processing()

    def _stop_worker(self) -> None:
        self._request_worker_stop()
        if self._worker is not None and self._worker.isRunning():
            self._worker.wait(2000)

    def _on_stream_finished(self) -> None:
        if self._camera_active:
            self._camera_active = False
            self.capture_btn.setEnabled(False)

    def _on_preview_ready(self, frame: np.ndarray, fps: float) -> None:
        self.fps_label.setText(f"FPS: {fps:.1f}")
        self._display_main_image(frame, "Camera / Video trực tiếp")

    def _on_result_ready(self, result: PipelineResult, fps: float) -> None:
        self._last_result = result
        self.fps_label.setText(f"FPS: {fps:.1f}")
        self.latency_label.setText(f"Độ trễ: {result.elapsed_ms:.1f} ms")
        self.count_label.setText(f"Số vùng chữ: {len(result.detections)}")

        if self._current_image is not None:
            self._show_overlay_view()
        self._populate_results_table(result)
        self._populate_intermediate_strip(extract_display_artifacts(result))

    def _on_recognition_error_changed(self, message: str) -> None:
        self.ocr_error_label.setText(f"Lỗi OCR: {message}" if message else "")
        self.ocr_error_label.setVisible(bool(message))

    def _on_worker_error(self, message: str) -> None:
        self.statusBar().showMessage(f"Lỗi: {message}")

    def _show_overlay_view(self) -> None:
        if self._last_result is None:
            return
        overlay_artifact = next(
            (
                item
                for item in reversed(self._last_result.artifacts)
                if item.stage_name.startswith("detection:")
            ),
            None,
        )
        label_mode = str(self.label_mode_combo.currentData())
        target_image = draw_ocr_overlay(
            self._last_result.preprocessed_image,
            self._last_result.detections,
            label_mode=label_mode,
        )
        stage_title = (
            overlay_artifact.stage_name if overlay_artifact is not None else "overlay"
        )
        self._display_main_image(target_image, stage_title)

    def _on_zoom_changed(self, zoom_factor: float) -> None:
        self.zoom_label.setText(f"Zoom: {round(zoom_factor * 100)}%")

    def _display_main_image(
        self,
        image: np.ndarray,
        stage_name: str,
        reset_zoom: bool = False,
    ) -> None:
        self._displayed_image = image.copy()
        self.stage_label.setText(f"Đang xem: {stage_name}")
        pixmap = QPixmap.fromImage(ndarray_to_qimage(image))
        self.preview_view.set_pixmap(pixmap, reset_zoom=reset_zoom)

    def _populate_results_table(self, result: PipelineResult) -> None:
        self.results_table.setRowCount(len(result.detections))
        for row_idx, item in enumerate(result.detections):
            box = item.box
            values = (
                str(row_idx + 1),
                item.text,
                f"{item.confidence:.2f}",
                f"({box.x_min}, {box.y_min}, {box.x_max}, {box.y_max})",
            )
            for col_idx, value in enumerate(values):
                cell = QTableWidgetItem(value)
                if col_idx != 1:
                    cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.results_table.setItem(row_idx, col_idx, cell)

    def _populate_intermediate_strip(
        self,
        artifacts: list[PipelineStageArtifact],
    ) -> None:
        while self._stages_layout.count() > 0:
            item = self._stages_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()

        for artifact in artifacts:
            card = self._build_stage_card(artifact)
            self._stages_layout.addWidget(card)
        self._stages_layout.addStretch(1)

    def _build_stage_card(self, artifact: PipelineStageArtifact) -> Any:
        card = QWidget()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        thumb_btn = QPushButton()
        thumb_btn.setFixedSize(160, 108)
        pixmap = QPixmap.fromImage(ndarray_to_qimage(artifact.image)).scaled(
            152,
            100,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        thumb_btn.setIconSize(pixmap.size())
        thumb_btn.setStyleSheet("border: 1px solid #555; background: #181818;")
        thumb_label = QLabel(thumb_btn)
        thumb_label.setPixmap(pixmap)
        thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_label.setGeometry(0, 0, 160, 108)
        thumb_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

        stage_image = artifact.image.copy()
        stage_name = format_stage_caption(artifact)
        thumb_btn.clicked.connect(
            lambda _checked=False, img=stage_image, name=stage_name: (
                self._display_main_image(img, name)
            )
        )

        caption = QLabel(stage_name)
        caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(thumb_btn)
        layout.addWidget(caption)
        return card

    def _save_displayed_image(self) -> None:
        if self._displayed_image is None:
            self.statusBar().showMessage("Chưa có ảnh kết quả để lưu.")
            return
        output_dir = Path("outputs")
        output_dir.mkdir(parents=True, exist_ok=True)
        selected, _ = QFileDialog.getSaveFileName(
            self,
            "Lưu ảnh kết quả",
            str(output_dir / "demo_result.png"),
            "Ảnh PNG (*.png);;Ảnh JPEG (*.jpg)",
        )
        if selected:
            Image.fromarray(bgr_to_rgb(self._displayed_image)).save(selected)
            self.statusBar().showMessage(f"Đã lưu: {selected}")

    def _refresh_feedback_status_label(self) -> None:
        if self._feedback_workflow is None:
            self.feedback_status_label.setText("Học lại: Chưa cấu hình")
            return
        pending = self._feedback_workflow.pending_samples
        threshold = self._feedback_workflow.config.batch_sync_threshold
        self.feedback_status_label.setText(f"Chờ đồng bộ: {pending}/{threshold}")

    def _set_feedback_buttons_enabled(self, enabled: bool) -> None:
        self.save_feedback_btn.setEnabled(enabled)
        self.pull_weights_btn.setEnabled(enabled)

    def _collect_verified_detections(self) -> list[RecognizedText]:
        if self._last_result is None:
            return []
        verified: list[RecognizedText] = []
        for row_idx, original in enumerate(self._last_result.detections):
            cell = self.results_table.item(row_idx, 1)
            edited_text = cell.text().strip() if cell is not None else original.text
            confidence = (
                1.0
                if edited_text and edited_text != original.text
                else original.confidence
            )
            verified.append(
                RecognizedText(
                    box=original.box,
                    text=edited_text,
                    confidence=confidence,
                )
            )
        return verified

    def _start_feedback_worker(self, worker: FeedbackSyncWorker) -> None:
        self._feedback_worker = worker
        self._set_feedback_buttons_enabled(False)
        worker.status_changed.connect(self.statusBar().showMessage)
        worker.save_completed.connect(self._on_feedback_saved)
        worker.weights_ready.connect(self._on_weights_ready)
        worker.error_occurred.connect(self._on_feedback_error)
        worker.finished.connect(self._on_feedback_worker_finished)
        worker.start()

    def _save_feedback_sample(self) -> None:
        if self._feedback_workflow is None:
            self.statusBar().showMessage("Chưa cấu hình quy trình học lại dữ liệu.")
            return
        if self._last_result is None:
            self.statusBar().showMessage("Chưa có kết quả OCR để lưu mẫu học lại.")
            return
        if self._feedback_worker is not None and self._feedback_worker.isRunning():
            self.statusBar().showMessage("Đang có tác vụ đồng bộ Kaggle đang chạy.")
            return
        detections_override = self._collect_verified_detections()
        worker = FeedbackSyncWorker(
            workflow=self._feedback_workflow,
            action="save",
            result=self._last_result,
            detections_override=detections_override,
            upload_approved=self._approve_batch_upload(self._feedback_workflow),
            parent=self,
        )
        self._start_feedback_worker(worker)

    def _approve_batch_upload(self, workflow: FeedbackRetrainWorkflow) -> bool:
        pending_after_save = workflow.pending_samples + 1
        return workflow.needs_batch_sync(pending_after_save) and self._confirm_upload(
            workflow.config, pending_after_save
        )

    def _confirm_upload(self, config: KaggleSyncConfig, sample_count: int) -> bool:
        lines = [
            f"Có {sample_count} mẫu học lại chưa tải lên Kaggle.",
            f"Tải ảnh và nội dung chữ lên {config.dataset_slug}?",
        ]
        if config.auto_trigger_training and config.kernel_dir is not None:
            lines.append("Kaggle cũng sẽ bắt đầu huấn luyện lại mô hình.")
        lines.append("Nếu chọn No, các mẫu vẫn được giữ trên máy.")
        answer = QMessageBox.question(
            self,
            "Tải mẫu học lại lên Kaggle",
            "\n".join(lines),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _pull_latest_weights(self) -> None:
        if self._feedback_workflow is None:
            self.statusBar().showMessage("Chưa cấu hình quy trình đồng bộ Kaggle.")
            return
        if self._feedback_worker is not None and self._feedback_worker.isRunning():
            self.statusBar().showMessage("Đang có tác vụ đồng bộ Kaggle đang chạy.")
            return
        worker = FeedbackSyncWorker(
            workflow=self._feedback_workflow,
            action="wait_pull",
            parent=self,
        )
        self._start_feedback_worker(worker)

    def _on_feedback_saved(self, result: FeedbackWorkflowResult) -> None:
        self._refresh_feedback_status_label()
        self.statusBar().showMessage(result.status_message)

    def _on_weights_ready(self, result: SyncActionResult) -> None:
        if not result.succeeded or result.artifact_path is None:
            self.statusBar().showMessage(result.message)
            return
        self._cnn_weights_path = result.artifact_path
        reloaded = (
            self._worker.reload_detector_weights(result.artifact_path)
            if self._worker is not None
            else False
        )
        if reloaded:
            self.statusBar().showMessage(
                f"Đã nạp nóng trọng số CNN mới: {result.artifact_path.name}"
            )
            if (
                self._current_image is not None
                and self._worker is not None
                and not self._worker.isRunning()
            ):
                self.run_on_image(self._current_image)
        else:
            self.statusBar().showMessage(
                f"Đã tải trọng số mới ({result.artifact_path.name}). "
                "Chọn cấu hình DIP + Deep CNN để sử dụng."
            )

    def _on_feedback_error(self, message: str) -> None:
        self.statusBar().showMessage(f"Lỗi đồng bộ học lại: {message}")

    def _on_feedback_worker_finished(self) -> None:
        self._set_feedback_buttons_enabled(True)
        self._refresh_feedback_status_label()

    def _stop_feedback_worker(self) -> None:
        if self._feedback_worker is not None and self._feedback_worker.isRunning():
            self._feedback_worker.stop_sync()
            self._feedback_worker.wait(3000)

    def closeEvent(self, event: Any) -> None:
        self._stop_worker()
        self._stop_feedback_worker()
        if self._feedback_workflow is not None:
            try:
                self._offer_upload_on_exit(self._feedback_workflow)
            except Exception:
                pass
        super().closeEvent(event)

    def _offer_upload_on_exit(self, workflow: FeedbackRetrainWorkflow) -> None:
        if workflow.needs_exit_sync() and self._confirm_upload(
            workflow.config, workflow.pending_samples
        ):
            workflow.flush_pending_on_exit()


def main() -> int:
    _require_pyqt6()
    app = QApplication(sys.argv)
    window = MainWindow()
    window.showMaximized()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
