import sys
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
    resolve_tesseract_cmd,
)
from src.core.image_utils import bgr_to_rgb, ensure_uint8, validate_image
from src.core.models import PipelineResult, PipelineStageArtifact, RecognizedText
from src.pipeline.feedback_sync import (
    FeedbackRetrainWorkflow,
    FeedbackWorkflowResult,
    SyncActionResult,
)

try:
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QImage, QPixmap
    from PyQt6.QtWidgets import (
        QApplication,
        QComboBox,
        QFileDialog,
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
    Qt = None
    QImage = None
    QPixmap = None
    QApplication = None
    QComboBox = None
    QFileDialog = None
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


def _require_pyqt6() -> None:
    if QMainWindow is None or QImage is None:
        raise RuntimeError("PyQt6 is required to launch MainWindow")


def load_image_bgr(
    path: str | Path,
    max_side: int = 1600,
    min_side: int = 0,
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
            elif min_side > 0 and longest_side < min_side:
                scale = min_side / float(max(1, longest_side))
                resized_size = (
                    max(1, round(width * scale)),
                    max(1, round(height * scale)),
                )
                oriented = oriented.resize(resized_size, Image.Resampling.BICUBIC)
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
        row = QHBoxLayout()
        row.setSpacing(8)

        self.preset_combo = QComboBox()
        for spec in self._factory.PRESETS:
            self.preset_combo.addItem(spec.label, spec.key)
        self.preset_combo.currentIndexChanged.connect(self._on_pipeline_config_changed)

        self.recognizer_combo = QComboBox()
        self.recognizer_combo.addItem("Tesseract OCR", "tesseract")
        self.recognizer_combo.addItem("Character CNN", "character_cnn")
        self.recognizer_combo.currentIndexChanged.connect(
            self._on_pipeline_config_changed
        )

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

        self.stop_btn = QPushButton("Dừng")
        self.stop_btn.clicked.connect(self._stop_worker)

        self.save_btn = QPushButton("Lưu Kết Quả")
        self.save_btn.clicked.connect(self._save_displayed_image)

        row.addWidget(QLabel("Cấu hình:"))
        row.addWidget(self.preset_combo, stretch=2)
        row.addWidget(QLabel("Bộ đọc OCR:"))
        row.addWidget(self.recognizer_combo, stretch=1)
        row.addWidget(self.cnn_weights_btn)
        row.addWidget(self.east_weights_btn)
        row.addWidget(self.open_image_btn)
        row.addWidget(self.open_video_btn)
        row.addWidget(self.camera_btn)
        row.addWidget(self.stop_btn)
        row.addWidget(self.save_btn)
        return row

    def _build_main_splitter(self) -> Any:
        splitter = QSplitter(Qt.Orientation.Horizontal)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        metrics_row = QHBoxLayout()
        self.fps_label = QLabel("FPS: 0.0")
        self.latency_label = QLabel("Độ trễ: 0.0 ms")
        self.count_label = QLabel("Số vùng chữ: 0")
        self.stage_label = QLabel("Đang xem: Ảnh kết quả")
        self.reset_view_btn = QPushButton("Xem Ảnh Kết Quả")
        self.reset_view_btn.clicked.connect(self._show_overlay_view)

        metrics_row.addWidget(self.fps_label)
        metrics_row.addWidget(self.latency_label)
        metrics_row.addWidget(self.count_label)
        metrics_row.addWidget(self.stage_label, stretch=1)
        metrics_row.addWidget(self.reset_view_btn)
        left_layout.addLayout(metrics_row)

        self.preview_label = QLabel("Chọn Ảnh, Video hoặc Bật Camera để bắt đầu")
        self.preview_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview_label.setMinimumSize(640, 420)
        self.preview_label.setStyleSheet(
            "background-color: #1e1e1e; color: #dcdcdc; border: 1px solid #3c3c3c;"
        )
        left_layout.addWidget(self.preview_label, stretch=1)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.addWidget(QLabel("Kết quả nhận dạng chữ (OCR)"))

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

    def _apply_initial_pipeline(self) -> None:
        pipeline = self._try_build_active_pipeline()
        if pipeline is None:
            return
        self._worker = PipelineWorker(pipeline=pipeline, parent=self)
        self._worker.preview_ready.connect(self._on_preview_ready)
        self._worker.result_ready.connect(self._on_result_ready)
        self._worker.status_changed.connect(self.statusBar().showMessage)
        self._worker.error_occurred.connect(self._on_worker_error)

    def _try_build_active_pipeline(self) -> Any | None:
        preset_key = str(self.preset_combo.currentData())
        recognizer_kind = str(self.recognizer_combo.currentData())
        try:
            pipeline = self._factory.build_pipeline(
                preset_key=preset_key,
                recognizer_kind=recognizer_kind,
                cnn_weights_path=self._cnn_weights_path,
                east_model_path=self._east_model_path,
            )
            if recognizer_kind == "tesseract" and resolve_tesseract_cmd() is None:
                self.statusBar().showMessage(
                    "Cảnh báo: Chưa tìm thấy tesseract.exe — hãy cài Tesseract OCR."
                )
            return pipeline
        except Exception as exc:
            self.statusBar().showMessage(f"Lỗi cấu hình: {exc}")
            return None

    def _on_pipeline_config_changed(self) -> None:
        pipeline = self._try_build_active_pipeline()
        if pipeline is None:
            return
        if self._worker is None:
            self._worker = PipelineWorker(pipeline=pipeline, parent=self)
            self._worker.preview_ready.connect(self._on_preview_ready)
            self._worker.result_ready.connect(self._on_result_ready)
            self._worker.status_changed.connect(self.statusBar().showMessage)
            self._worker.error_occurred.connect(self._on_worker_error)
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
        image = load_image_bgr(selected, max_side=1600, min_side=1200)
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
        self._start_stream(0)

    def run_on_image(self, image: np.ndarray) -> None:
        self._stop_worker()
        self._current_image = image.copy()
        self._display_main_image(self._current_image, "Ảnh gốc (Đang xử lý...)")
        pipeline = self._try_build_active_pipeline()
        if pipeline is None or self._worker is None:
            QMessageBox.warning(
                self,
                "Thiếu cấu hình mô hình",
                self.statusBar().currentMessage(),
            )
            return
        self.statusBar().showMessage("Đang xử lý ảnh...")
        self._worker.set_pipeline(pipeline)
        self._worker.set_image_source(self._current_image)
        self._worker.start()

    def _start_stream(self, source: str | int) -> None:
        self._stop_worker()
        pipeline = self._try_build_active_pipeline()
        if pipeline is None or self._worker is None:
            return
        self._current_image = None
        self._worker.set_pipeline(pipeline)
        self._worker.set_stream_source(source)
        self._worker.start()

    def _stop_worker(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.stop_processing()
            self._worker.wait(2000)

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
        target_image = (
            overlay_artifact.image
            if overlay_artifact is not None
            else self._last_result.preprocessed_image
        )
        stage_title = (
            overlay_artifact.stage_name if overlay_artifact is not None else "overlay"
        )
        self._display_main_image(target_image, stage_title)

    def _display_main_image(self, image: np.ndarray, stage_name: str) -> None:
        self._displayed_image = image.copy()
        self.stage_label.setText(f"Đang xem: {stage_name}")
        pixmap = QPixmap.fromImage(ndarray_to_qimage(image))
        scaled = pixmap.scaled(
            self.preview_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.preview_label.setPixmap(scaled)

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
        stage_name = artifact.stage_name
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
        state = self._feedback_workflow.store.get_sync_state()
        pending = int(state.get("pending_samples", 0))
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
            parent=self,
        )
        self._start_feedback_worker(worker)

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

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        if self._displayed_image is not None:
            current_view = self.stage_label.text().replace("Đang xem: ", "", 1)
            self._display_main_image(self._displayed_image, current_view)

    def closeEvent(self, event: Any) -> None:
        self._stop_worker()
        self._stop_feedback_worker()
        if self._feedback_workflow is not None:
            try:
                self._feedback_workflow.flush_pending_on_exit()
            except Exception:
                pass
        super().closeEvent(event)


def main() -> int:
    _require_pyqt6()
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
