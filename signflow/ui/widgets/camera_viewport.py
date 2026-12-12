"""Custom dark grid camera viewport matching the SignFlow screenshot."""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from signflow.ui.theme import PALETTE, svg_icon, svg_pixmap


class CameraViewport(QWidget):
    """Dark emerald-slate rounded viewport displaying live OpenCV frames or off-state placeholder."""

    start_clicked = Signal()
    stop_clicked = Signal()
    mirror_toggled = Signal(bool)
    auto_add_toggled = Signal(bool)
    auto_speak_toggled = Signal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumHeight(420)
        self._frame: Optional[QImage] = None
        self._is_live = False

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(0)

        # Top overlay badges row
        top_row = QHBoxLayout()
        top_row.setContentsMargins(0, 0, 0, 0)

        self.mode_badge = QFrame()
        self.mode_badge.setStyleSheet(
            "background-color: rgba(17, 25, 23, 0.78); "
            "border: 1px solid rgba(255, 255, 255, 0.14); "
            "border-radius: 13px;"
        )
        badge_lay = QHBoxLayout(self.mode_badge)
        badge_lay.setContentsMargins(10, 5, 12, 5)
        badge_lay.setSpacing(6)
        self.mode_icon = QLabel()
        self.mode_icon.setPixmap(svg_pixmap("check", color="#34D399", size=13))
        self.mode_text = QLabel("YOLOv8 ASL")
        self.mode_text.setStyleSheet("color: #E5E7EB; font-size: 11.5px; font-weight: 500; border: none;")
        badge_lay.addWidget(self.mode_icon)
        badge_lay.addWidget(self.mode_text)

        self.telemetry_badge = QLabel("")
        self.telemetry_badge.setStyleSheet(
            "background-color: rgba(17, 25, 23, 0.78); "
            "border: 1px solid rgba(255, 255, 255, 0.14); "
            "border-radius: 13px; color: #D1FAE5; "
            "font-size: 11.5px; font-weight: 500; padding: 5px 12px;"
        )
        self.telemetry_badge.hide()

        self.auto_status_badge = QLabel("")
        self.auto_status_badge.setAlignment(Qt.AlignCenter)
        self.auto_status_badge.setStyleSheet(
            "background-color: rgba(17, 25, 23, 0.78); "
            "border: 1px solid rgba(255, 255, 255, 0.14); "
            "border-radius: 13px; color: #E5E7EB; "
            "font-size: 11.5px; font-weight: 600; padding: 5px 12px;"
        )
        self.auto_status_badge.hide()

        top_row.addWidget(self.mode_badge)
        top_row.addStretch()
        top_row.addWidget(self.auto_status_badge)
        top_row.addWidget(self.telemetry_badge)
        root.addLayout(top_row)

        root.addStretch(1)

        # Center "Your camera is off" placeholder matching screenshot
        self.placeholder = QWidget()
        ph_lay = QVBoxLayout(self.placeholder)
        ph_lay.setAlignment(Qt.AlignCenter)
        ph_lay.setSpacing(10)

        cam_box = QLabel()
        cam_box.setFixedSize(56, 56)
        cam_box.setAlignment(Qt.AlignCenter)
        cam_box.setStyleSheet(
            "background-color: rgba(255, 255, 255, 0.07); "
            "border: 1px solid rgba(255, 255, 255, 0.12); "
            "border-radius: 14px;"
        )
        cam_box.setPixmap(svg_pixmap("camera", color="#9CA3AF", size=24))

        ph_title = QLabel("Your camera is off")
        ph_title.setAlignment(Qt.AlignCenter)
        ph_title.setStyleSheet("color: #FFFFFF; font-size: 15.5px; font-weight: 700;")

        ph_sub = QLabel("Start the camera to begin recognizing ASL letters.")
        ph_sub.setAlignment(Qt.AlignCenter)
        ph_sub.setStyleSheet("color: #9CA3AF; font-size: 12.5px;")

        self.start_btn = QPushButton("  Start camera")
        self.start_btn.setObjectName("PrimaryButton")
        self.start_btn.setCursor(Qt.PointingHandCursor)
        self.start_btn.setIcon(svg_icon("play", color="#FFFFFF", size=14))
        self.start_btn.setFixedHeight(40)
        self.start_btn.clicked.connect(self.start_clicked.emit)

        ph_lay.addWidget(cam_box, 0, Qt.AlignCenter)
        ph_lay.addSpacing(4)
        ph_lay.addWidget(ph_title)
        ph_lay.addWidget(ph_sub)
        ph_lay.addSpacing(6)
        ph_lay.addWidget(self.start_btn, 0, Qt.AlignCenter)

        root.addWidget(self.placeholder, 0, Qt.AlignCenter)
        root.addStretch(1)

        # Bottom live controls bar (hidden when camera is off)
        self.live_controls = QFrame()
        self.live_controls.setStyleSheet(
            "QFrame { background-color: rgba(15, 23, 21, 0.82); "
            "border: 1px solid rgba(255, 255, 255, 0.14); border-radius: 12px; }"
        )
        ctrl_lay = QHBoxLayout(self.live_controls)
        ctrl_lay.setContentsMargins(10, 7, 10, 7)
        ctrl_lay.setSpacing(8)

        self.stop_btn = QPushButton(" Stop camera")
        self.stop_btn.setCursor(Qt.PointingHandCursor)
        self.stop_btn.setIcon(svg_icon("stop", color="#FFFFFF", size=12))
        self.stop_btn.setStyleSheet(
            "QPushButton { background-color: #DC2626; color: #FFFFFF; border: none; "
            "border-radius: 8px; padding: 6px 12px; font-size: 12px; font-weight: 600; }"
            "QPushButton:hover { background-color: #B91C1C; }"
        )
        self.stop_btn.clicked.connect(self.stop_clicked.emit)

        self.mirror_btn = self._make_toggle_pill("Mirror", checked=True)
        self.mirror_btn.toggled.connect(self.mirror_toggled.emit)

        self.auto_add_btn = self._make_toggle_pill("Auto-add", checked=False)
        self.auto_add_btn.toggled.connect(self.auto_add_toggled.emit)

        self.auto_speak_btn = self._make_toggle_pill("Auto-speak", checked=False)
        self.auto_speak_btn.toggled.connect(self.auto_speak_toggled.emit)

        ctrl_lay.addWidget(self.stop_btn)
        ctrl_lay.addStretch()
        ctrl_lay.addWidget(self.mirror_btn)
        ctrl_lay.addWidget(self.auto_add_btn)
        ctrl_lay.addWidget(self.auto_speak_btn)

        self.live_controls.hide()
        root.addWidget(self.live_controls)

    @staticmethod
    def _make_toggle_pill(label: str, checked: bool = False) -> QPushButton:
        btn = QPushButton(label)
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setStyleSheet(
            "QPushButton { background-color: rgba(255,255,255,0.08); color: #E5E7EB; "
            "border: 1px solid rgba(255,255,255,0.14); border-radius: 8px; "
            "padding: 6px 11px; font-size: 11.5px; font-weight: 500; }"
            f"QPushButton:checked {{ background-color: {PALETTE['primary']}; color: #FFFFFF; "
            "border-color: rgba(16,185,129,0.5); font-weight: 600; }}"
        )
        return btn

    def set_engine_badge(self, text: str, is_ready: bool = True) -> None:
        self.mode_text.setText(text)
        color = "#34D399" if is_ready else "#FBBF24"
        self.mode_icon.setPixmap(svg_pixmap("check" if is_ready else "info", color=color, size=13))

    def set_auto_add_status(self, text: str = "") -> None:
        self.auto_status_badge.setText(text)
        self.auto_status_badge.setVisible(bool(text) and self._is_live)

    def set_live_state(self, is_live: bool) -> None:
        self._is_live = is_live
        self.placeholder.setVisible(not is_live)
        self.live_controls.setVisible(is_live)
        self.telemetry_badge.setVisible(is_live)
        if not is_live:
            self._frame = None
            self.telemetry_badge.setText("")
            self.set_auto_add_status("")
        self.update()

    def update_frame(self, qimage: QImage, latency_ms: float, device_label: str) -> None:
        self._frame = qimage
        if self._is_live:
            self.telemetry_badge.setText(f"{latency_ms:.1f} ms · {device_label}")
        self.update()

    def sync_toggles(self, mirror: bool, auto_add: bool, auto_speak: bool) -> None:
        for btn, val in (
            (self.mirror_btn, mirror),
            (self.auto_add_btn, auto_add),
            (self.auto_speak_btn, auto_speak),
        ):
            btn.blockSignals(True)
            btn.setChecked(val)
            btn.blockSignals(False)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.SmoothPixmapTransform, True)

        rect = QRectF(0, 0, self.width(), self.height())
        clip_path = QPainterPath()
        clip_path.addRoundedRect(rect, 16, 16)
        painter.setClipPath(clip_path)

        # Dark slate-emerald base background
        painter.fillRect(rect, QColor(PALETTE["bg_viewport"]))

        if self._frame is not None and not self._frame.isNull():
            # Draw live webcam feed letterboxed cleanly inside rounded frame
            pm = QPixmap.fromImage(self._frame)
            scaled = pm.scaled(
                self.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            x = (self.width() - scaled.width()) // 2
            y = (self.height() - scaled.height()) // 2
            painter.drawPixmap(x, y, scaled)
        else:
            # Subtle architectural grid lines matching the screenshot
            grid_pen = QPen(QColor(255, 255, 255, 10))
            grid_pen.setWidth(1)
            painter.setPen(grid_pen)
            step = 34
            for x in range(0, self.width(), step):
                painter.drawLine(x, 0, x, self.height())
            for y in range(0, self.height(), step):
                painter.drawLine(0, y, self.width(), y)

        painter.end()
