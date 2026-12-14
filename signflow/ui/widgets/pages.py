"""Secondary pages for SignFlow: Session history, Performance telemetry, and Settings."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from signflow.config import AppConfig
from signflow.core.pipeline import SessionStats
from signflow.core.storage import SessionRecord
from signflow.ui.theme import PALETTE, svg_icon


class LiveMetricChart(QWidget):
    """Minimalist emerald area/line chart for live FPS or latency telemetry."""

    def __init__(self, title: str, unit: str, target_line: float | None = None) -> None:
        super().__init__()
        self.title = title
        self.unit = unit
        self.target_line = target_line
        self._values: list[float] = []
        self.setMinimumHeight(170)

    def set_values(self, values: deque[float] | list[float]) -> None:
        self._values = list(values)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor("#FFFFFF"))

        pad_l, pad_r, pad_t, pad_b = 42, 16, 28, 22
        plot_w = max(10, w - pad_l - pad_r)
        plot_h = max(10, h - pad_t - pad_b)

        # Header
        p.setPen(QColor(PALETTE["text_primary"]))
        p.drawText(12, 18, self.title)
        if self._values:
            latest = f"{self._values[-1]:.1f} {self.unit}"
            p.setPen(QColor(PALETTE["primary"]))
            p.drawText(w - 90, 18, latest)

        # Horizontal grid
        max_val = max([20.0, *(self._values or [0.0]), (self.target_line or 0.0) * 1.25])
        grid_pen = QPen(QColor("#F3F4F6"))
        grid_pen.setWidth(1)
        for frac in (0.0, 0.5, 1.0):
            yy = pad_t + plot_h * (1.0 - frac)
            p.setPen(grid_pen)
            p.drawLine(pad_l, int(yy), w - pad_r, int(yy))
            p.setPen(QColor(PALETTE["text_muted"]))
            p.drawText(4, int(yy + 4), f"{max_val * frac:.0f}")

        # Target threshold dashed line (e.g. 15 FPS minimum)
        if self.target_line is not None and max_val > 0:
            ty = pad_t + plot_h * (1.0 - min(1.0, self.target_line / max_val))
            dash_pen = QPen(QColor("#F59E0B"))
            dash_pen.setStyle(Qt.DashLine)
            dash_pen.setWidth(1)
            p.setPen(dash_pen)
            p.drawLine(pad_l, int(ty), w - pad_r, int(ty))
            p.drawText(pad_l + 6, int(ty - 4), f"Target {self.target_line:.0f} {self.unit}")

        if len(self._values) >= 2:
            line_path = QPainterPath()
            area_path = QPainterPath()
            n = len(self._values)
            for i, val in enumerate(self._values):
                xx = pad_l + (i / (n - 1)) * plot_w
                yy = pad_t + plot_h * (1.0 - min(1.0, max(0.0, val / max_val)))
                if i == 0:
                    line_path.moveTo(xx, yy)
                    area_path.moveTo(xx, pad_t + plot_h)
                    area_path.lineTo(xx, yy)
                else:
                    line_path.lineTo(xx, yy)
                    area_path.lineTo(xx, yy)
            area_path.lineTo(pad_l + plot_w, pad_t + plot_h)
            area_path.closeSubpath()

            p.fillPath(area_path, QColor(13, 122, 95, 28))
            p.setPen(QPen(QColor(PALETTE["primary"]), 2))
            p.drawPath(line_path)
        else:
            p.setPen(QColor(PALETTE["text_muted"]))
            p.drawText(
                QRectF(pad_l, pad_t, plot_w, plot_h),
                Qt.AlignCenter,
                "Start the camera on Live translator to stream real-time telemetry.",
            )
        p.end()


class SessionHistoryPage(QWidget):
    speak_requested = Signal(str)
    copy_requested = Signal(str)
    delete_requested = Signal(str)
    clear_all_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        top = QHBoxLayout()
        info = QLabel("Saved translation transcripts, average FPS, and model confidence logs.")
        info.setStyleSheet(f"color: {PALETTE['text_secondary']}; font-size: 13px;")
        self.clear_btn = QPushButton("Clear all history")
        self.clear_btn.setObjectName("SecondaryButton")
        self.clear_btn.setCursor(Qt.PointingHandCursor)
        self.clear_btn.clicked.connect(self.clear_all_requested.emit)
        top.addWidget(info)
        top.addStretch()
        top.addWidget(self.clear_btn)
        root.addLayout(top)

        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.list_container = QWidget()
        self.list_layout = QVBoxLayout(self.list_container)
        self.list_layout.setContentsMargins(0, 0, 6, 0)
        self.list_layout.setSpacing(10)
        self.list_layout.addStretch()
        self.scroll.setWidget(self.list_container)
        root.addWidget(self.scroll, 1)

    def set_sessions(self, sessions: list[SessionRecord]) -> None:
        while self.list_layout.count():
            item = self.list_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not sessions:
            empty = QFrame()
            empty.setObjectName("Card")
            lay = QVBoxLayout(empty)
            lay.setContentsMargins(28, 36, 28, 36)
            lbl = QLabel("No saved sessions yet.")
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setStyleSheet(f"font-size: 15px; font-weight: 600; color: {PALETTE['text_primary']};")
            sub = QLabel(
                "Build a transcript in Live translator and click 'Save' to log a session."
            )
            sub.setAlignment(Qt.AlignCenter)
            sub.setStyleSheet(f"font-size: 12.5px; color: {PALETTE['text_secondary']};")
            lay.addWidget(lbl)
            lay.addWidget(sub)
            self.list_layout.addWidget(empty)
            self.list_layout.addStretch()
            return

        for rec in sessions:
            card = QFrame()
            card.setObjectName("Card")
            lay = QVBoxLayout(card)
            lay.setContentsMargins(16, 14, 16, 14)
            lay.setSpacing(8)

            hdr = QHBoxLayout()
            ts = QLabel(rec.timestamp)
            ts.setStyleSheet(f"font-size: 12px; font-weight: 600; color: {PALETTE['text_secondary']};")
            meta = QLabel(
                f"{rec.letter_count} letters  ·  {rec.avg_fps:.1f} FPS  ·  "
                f"{rec.avg_latency_ms:.1f} ms  ·  {rec.engine_name}"
            )
            meta.setStyleSheet(
                f"background-color: {PALETTE['bg_nav_active']}; color: {PALETTE['primary']}; "
                "border-radius: 10px; padding: 3px 10px; font-size: 11px; font-weight: 600;"
            )
            hdr.addWidget(ts)
            hdr.addStretch()
            hdr.addWidget(meta)

            spaced = " ".join(list(rec.transcript)) if " " not in rec.transcript else rec.transcript
            body = QLabel(spaced or "(Empty)")
            body.setWordWrap(True)
            body.setStyleSheet(
                f"background-color: {PALETTE['bg_subtle']}; border-radius: 8px; "
                f"padding: 10px 12px; font-size: 14px; font-weight: 600; color: {PALETTE['text_primary']};"
            )

            actions = QHBoxLayout()
            speak_btn = QPushButton(" Speak")
            speak_btn.setObjectName("SecondaryButton")
            speak_btn.setIcon(svg_icon("volume", color="#374151", size=14))
            speak_btn.clicked.connect(lambda _=False, t=rec.transcript: self.speak_requested.emit(t))

            copy_btn = QPushButton(" Copy")
            copy_btn.setObjectName("SecondaryButton")
            copy_btn.setIcon(svg_icon("copy", color="#374151", size=14))
            copy_btn.clicked.connect(lambda _=False, t=rec.transcript: self.copy_requested.emit(t))

            del_btn = QPushButton("Delete")
            del_btn.setObjectName("SecondaryButton")
            del_btn.clicked.connect(lambda _=False, sid=rec.id: self.delete_requested.emit(sid))

            actions.addWidget(speak_btn)
            actions.addWidget(copy_btn)
            actions.addStretch()
            actions.addWidget(del_btn)

            lay.addLayout(hdr)
            lay.addWidget(body)
            lay.addLayout(actions)
            self.list_layout.addWidget(card)

        self.list_layout.addStretch()


class PerformancePage(QWidget):
    download_model_requested = Signal()
    benchmark_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 20)
        root.setSpacing(14)

        # Summary KPI row
        kpi_row = QHBoxLayout()
        kpi_row.setSpacing(12)
        self.kpi_fps = self._make_kpi_card("Pipeline FPS", "-- FPS", "Target >= 15.0 FPS")
        self.kpi_lat = self._make_kpi_card("Inference Latency", "-- ms", "Per-frame detection time")
        self.kpi_dev = self._make_kpi_card("Compute Device", "Checking...", "PyTorch / ONNX Runtime")
        self.kpi_smooth = self._make_kpi_card("Flicker Suppression", "One-Euro + Vote", "Stabilized bounding box")
        for card, _ in (self.kpi_fps, self.kpi_lat, self.kpi_dev, self.kpi_smooth):
            kpi_row.addWidget(card, 1)
        root.addLayout(kpi_row)
        self.session_label = QLabel("Start the camera to measure session performance.")
        self.session_label.setWordWrap(True)
        self.session_label.setStyleSheet("font-size: 13px; color: #374151;")
        self.session_label.setToolTip(
            "Lowest FPS counts completed frames in each full second. "
            "Skipped frames are older camera frames replaced before inference."
        )
        root.addWidget(self.session_label)

        # Charts
        chart_row = QHBoxLayout()
        chart_row.setSpacing(14)

        fps_card = QFrame()
        fps_card.setObjectName("Card")
        fps_lay = QVBoxLayout(fps_card)
        fps_lay.setContentsMargins(12, 12, 12, 12)
        self.fps_chart = LiveMetricChart("Live Throughput (FPS)", "FPS", target_line=15.0)
        fps_lay.addWidget(self.fps_chart)

        lat_card = QFrame()
        lat_card.setObjectName("Card")
        lat_lay = QVBoxLayout(lat_card)
        lat_lay.setContentsMargins(12, 12, 12, 12)
        self.lat_chart = LiveMetricChart("Model Inference Latency", "ms", target_line=66.0)
        lat_lay.addWidget(self.lat_chart)

        chart_row.addWidget(fps_card, 1)
        chart_row.addWidget(lat_card, 1)
        root.addLayout(chart_row)

        # Model optimization & benchmark card
        opt_card = QFrame()
        opt_card.setObjectName("Card")
        opt_lay = QHBoxLayout(opt_card)
        opt_lay.setContentsMargins(18, 16, 18, 16)
        opt_lay.setSpacing(12)

        text_col = QVBoxLayout()
        title = QLabel("YOLOv8 ASL Model & Optimization")
        title.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {PALETTE['text_primary']};")
        self.model_status_lbl = QLabel(
            "Download pre-trained ASL YOLO weights or run synthetic 60-frame GPU/CPU latency benchmark."
        )
        self.model_status_lbl.setWordWrap(True)
        self.model_status_lbl.setStyleSheet(f"font-size: 12.5px; color: {PALETTE['text_secondary']};")
        text_col.addWidget(title)
        text_col.addWidget(self.model_status_lbl)

        self.download_btn = QPushButton("Download ASL Weights")
        self.download_btn.setObjectName("SecondaryButton")
        self.download_btn.setCursor(Qt.PointingHandCursor)
        self.download_btn.clicked.connect(self.download_model_requested.emit)

        self.bench_btn = QPushButton("Run 60-Frame Benchmark")
        self.bench_btn.setObjectName("PrimaryButton")
        self.bench_btn.setCursor(Qt.PointingHandCursor)
        self.bench_btn.clicked.connect(self.benchmark_requested.emit)

        opt_lay.addLayout(text_col, 1)
        opt_lay.addWidget(self.download_btn)
        opt_lay.addWidget(self.bench_btn)
        root.addWidget(opt_card)
        root.addStretch()

    @staticmethod
    def _make_kpi_card(title: str, value: str, sub: str) -> tuple[QFrame, QLabel]:
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(4)
        t = QLabel(title)
        t.setStyleSheet(f"font-size: 11.5px; font-weight: 600; color: {PALETTE['text_secondary']};")
        v = QLabel(value)
        v.setStyleSheet(f"font-size: 20px; font-weight: 700; color: {PALETTE['text_primary']};")
        s = QLabel(sub)
        s.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_muted']};")
        lay.addWidget(t)
        lay.addWidget(v)
        lay.addWidget(s)
        return card, v

    def update_telemetry(
        self,
        fps_hist: deque[float],
        lat_hist: deque[float],
        device_label: str,
        smoothing_on: bool,
        stats: SessionStats,
    ) -> None:
        if stats.frames:
            elapsed, average, _, _ = stats.summary()
            lowest = stats.min_fps if stats.min_fps is not None else "–"
            self.session_label.setText(
                f"Session: {elapsed:.0f} s    ·    Average: {average:.1f} FPS    ·    "
                f"Lowest full second: {lowest} FPS    ·    Skipped frames: {stats.skipped}"
            )
        else:
            self.session_label.setText("Start the camera to measure session performance.")
        self.fps_chart.set_values(fps_hist)
        self.lat_chart.set_values(lat_hist)
        if fps_hist:
            self.kpi_fps[1].setText(f"{fps_hist[-1]:.1f} FPS")
        if lat_hist:
            self.kpi_lat[1].setText(f"{lat_hist[-1]:.1f} ms")
        self.kpi_dev[1].setText(device_label)
        self.kpi_smooth[1].setText("One-Euro + Vote" if smoothing_on else "Disabled")


class SettingsPage(QWidget):
    settings_applied = Signal(object)  # AppConfig

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self._config = config

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        container = QWidget()
        root = QVBoxLayout(container)
        root.setContentsMargins(24, 20, 24, 24)
        root.setSpacing(14)

        # Card 1: Camera & OpenCV Pipeline
        cam_card, cam_form = self._make_section("Camera & OpenCV Capture")
        self.cam_idx = QSpinBox()
        self.cam_idx.setRange(0, 10)
        self.cam_idx.setValue(config.camera_index)

        self.res_combo = QComboBox()
        self.res_combo.addItem("640 x 480 (Recommended for 30+ FPS)", (640, 480))
        self.res_combo.addItem("1280 x 720 (HD)", (1280, 720))
        self.res_combo.setCurrentIndex(1 if config.camera_width >= 1280 else 0)

        self.mirror_chk = QCheckBox("Mirror webcam horizontally (selfie view)")
        self.mirror_chk.setChecked(config.mirror_feed)

        cam_form.addRow("Camera device index", self.cam_idx)
        cam_form.addRow("Capture resolution", self.res_combo)
        cam_form.addRow("", self.mirror_chk)
        root.addWidget(cam_card)

        # Card 2: YOLOv8 Inference & Stabilization
        det_card, det_form = self._make_section("YOLOv8 Inference & Flicker Suppression")
        self.imgsz_combo = QComboBox()
        for sz in (256, 288, 320, 416, 640):
            self.imgsz_combo.addItem(f"{sz} px", sz)
        idx = self.imgsz_combo.findData(config.imgsz)
        self.imgsz_combo.setCurrentIndex(max(0, idx))

        self.conf_spin = QDoubleSpinBox()
        self.conf_spin.setRange(0.10, 0.95)
        self.conf_spin.setSingleStep(0.05)
        self.conf_spin.setValue(config.conf_threshold)

        self.half_chk = QCheckBox("Enable CUDA FP16 half-precision (faster GPU inference)")
        self.half_chk.setChecked(config.use_half)

        self.smooth_chk = QCheckBox("Enable One-Euro bounding box smoothing & temporal voting")
        self.smooth_chk.setChecked(config.smoothing_enabled)

        self.vote_spin = QSpinBox()
        self.vote_spin.setRange(1, 15)
        self.vote_spin.setValue(config.vote_window)

        self.dwell_spin = QDoubleSpinBox()
        self.dwell_spin.setRange(0.4, 3.0)
        self.dwell_spin.setSingleStep(0.1)
        self.dwell_spin.setValue(config.auto_add_dwell_sec)

        self.insert_conf_spin = QDoubleSpinBox()
        self.insert_conf_spin.setRange(0.50, 0.95)
        self.insert_conf_spin.setSingleStep(0.05)
        self.insert_conf_spin.setValue(config.min_insert_confidence)

        self.agreement_spin = QSpinBox()
        self.agreement_spin.setRange(50, 100)
        self.agreement_spin.setSingleStep(5)
        self.agreement_spin.setSuffix("%")
        self.agreement_spin.setValue(int(round(config.vote_agreement_ratio * 100)))

        path_row = QHBoxLayout()
        self.custom_path_edit = QLineEdit(config.custom_model_path)
        self.custom_path_edit.setPlaceholderText("Optional path to custom .pt or .onnx weights")
        browse_btn = QPushButton("Browse...")
        browse_btn.setObjectName("SecondaryButton")
        browse_btn.clicked.connect(self._browse_model)
        path_row.addWidget(self.custom_path_edit, 1)
        path_row.addWidget(browse_btn)

        det_form.addRow("YOLO input size", self.imgsz_combo)
        det_form.addRow("Confidence threshold", self.conf_spin)
        det_form.addRow("", self.half_chk)
        det_form.addRow("", self.smooth_chk)
        det_form.addRow("Temporal vote window (frames)", self.vote_spin)
        det_form.addRow("Minimum insertion confidence", self.insert_conf_spin)
        det_form.addRow("Minimum temporal agreement", self.agreement_spin)
        det_form.addRow("Auto-add hold delay (sec)", self.dwell_spin)
        det_form.addRow("Custom weights path", path_row)
        root.addWidget(det_card)

        # Card 3: Text-to-Speech
        tts_card, tts_form = self._make_section("Text-to-Speech Audio Output")
        self.tts_chk = QCheckBox("Enable offline Text-to-Speech (Windows SAPI5)")
        self.tts_chk.setChecked(config.tts_enabled)
        self.auto_speak_chk = QCheckBox("Automatically speak each completed word when Space is added")
        self.auto_speak_chk.setChecked(config.auto_speak_words)
        self.tts_rate_spin = QSpinBox()
        self.tts_rate_spin.setRange(100, 260)
        self.tts_rate_spin.setValue(config.tts_rate)
        tts_form.addRow("", self.tts_chk)
        tts_form.addRow("", self.auto_speak_chk)
        tts_form.addRow("Speech rate (WPM)", self.tts_rate_spin)
        root.addWidget(tts_card)

        # Save bar
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        save_btn = QPushButton("Save & apply settings")
        save_btn.setObjectName("PrimaryButton")
        save_btn.setCursor(Qt.PointingHandCursor)
        save_btn.clicked.connect(self._apply)
        btn_row.addWidget(save_btn)
        root.addLayout(btn_row)
        root.addStretch()

        scroll.setWidget(container)

    @staticmethod
    def _make_section(title: str) -> tuple[QFrame, QFormLayout]:
        card = QFrame()
        card.setObjectName("Card")
        outer = QVBoxLayout(card)
        outer.setContentsMargins(18, 16, 18, 16)
        outer.setSpacing(12)
        hdr = QLabel(title)
        hdr.setStyleSheet(f"font-size: 14px; font-weight: 700; color: {PALETTE['text_primary']};")
        form = QFormLayout()
        form.setSpacing(10)
        outer.addWidget(hdr)
        outer.addLayout(form)
        return card, form

    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select YOLOv8 / ONNX ASL Model",
            "",
            "Model Files (*.pt *.onnx);;All Files (*.*)",
        )
        if path:
            self.custom_path_edit.setText(path)

    def _apply(self) -> None:
        w, h = self.res_combo.currentData()
        self._config.camera_index = self.cam_idx.value()
        self._config.camera_width = w
        self._config.camera_height = h
        self._config.mirror_feed = self.mirror_chk.isChecked()
        self._config.imgsz = int(self.imgsz_combo.currentData())
        self._config.conf_threshold = float(self.conf_spin.value())
        self._config.use_half = self.half_chk.isChecked()
        self._config.smoothing_enabled = self.smooth_chk.isChecked()
        self._config.vote_window = self.vote_spin.value()
        self._config.min_insert_confidence = float(self.insert_conf_spin.value())
        self._config.vote_agreement_ratio = float(self.agreement_spin.value()) / 100.0
        self._config.auto_add_dwell_sec = float(self.dwell_spin.value())
        self._config.custom_model_path = self.custom_path_edit.text().strip()
        self._config.tts_enabled = self.tts_chk.isChecked()
        self._config.auto_speak_words = self.auto_speak_chk.isChecked()
        self._config.tts_rate = self.tts_rate_spin.value()
        if self._config.custom_model_path and Path(self._config.custom_model_path).exists():
            self._config.vision_engine = "custom"
        self._config.save()
        self.settings_applied.emit(self._config)
        QMessageBox.information(self, "SignFlow", "Settings saved and applied.")
