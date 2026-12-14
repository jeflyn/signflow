"""Main desktop application window matching the SignFlow UI screenshot."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
    QScrollArea,
    QPlainTextEdit,
)

from signflow.config import AppConfig, MODELS_DIR
from signflow.core.detector import VisionDetector
from signflow.core.pipeline import FramePacket, TranslationPipeline
from signflow.core.stabilizer import Detection
from signflow.core.storage import SessionStore
from signflow.core.tts import TTSWorker
from signflow.ui.theme import PALETTE, build_stylesheet, svg_icon, svg_pixmap
from signflow.ui.widgets.camera_viewport import CameraViewport
from signflow.ui.widgets.pages import PerformancePage, SessionHistoryPage, SettingsPage
from signflow.ui.widgets.sidebar import Sidebar
from signflow.ui.widgets.signing_guide_panel import SigningGuidePanel


class _DownloadModelWorker(QThread):
    finished_ok = Signal(str)
    failed = Signal(str)

    def run(self) -> None:
        try:
            from signflow.training.train_asl import download_pretrained_asl_model

            dest = download_pretrained_asl_model(target_dir=MODELS_DIR)
            self.finished_ok.emit(str(dest))
        except Exception as exc:
            self.failed.emit(str(exc))


class _BenchmarkWorker(QThread):
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, weights_path: Path, imgsz: int) -> None:
        super().__init__()
        self.weights_path = weights_path
        self.imgsz = imgsz

    def run(self) -> None:
        try:
            from signflow.training.train_asl import benchmark_model

            stats = benchmark_model(self.weights_path, imgsz=self.imgsz, runs=60)
            self.finished_ok.emit(stats)
        except Exception as exc:
            self.failed.emit(str(exc))


class SignFlowWindow(QMainWindow):
    """Primary SignFlow desktop window."""

    PAGE_META = {
        "live": ("Live translator", "Translate ASL alphabet signs into text in real time."),
        "history": ("Session history", "Review, copy, or speak previously recorded ASL sessions."),
        "performance": ("Performance", "Monitor real-time FPS, inference latency, and model throughput."),
        "settings": ("Settings", "Configure webcam capture, YOLOv8 thresholds, smoothing, and TTS."),
    }

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("SignFlow — Real-Time ASL Alphabet Translator")
        self.resize(1280, 780)
        self.setMinimumSize(1040, 680)
        self.setWindowIcon(svg_icon("hand_logo", color=PALETTE["primary"], size=24))

        self.config = AppConfig.load()
        self.store = SessionStore()
        self.detector = VisionDetector()
        self.tts = TTSWorker(
            enabled=self.config.tts_enabled,
            rate=self.config.tts_rate,
            volume=self.config.tts_volume,
        )
        self.tts.start()

        self.pipeline = TranslationPipeline(self.config, self.detector)
        self.pipeline.frame_ready.connect(self._on_frame_ready)
        self.pipeline.status_changed.connect(self._on_pipeline_status)
        self.pipeline.error_occurred.connect(self._on_pipeline_error)

        self._current_detection: Optional[Detection] = None
        self._committed_auto_letter: Optional[str] = None
        self._transcript_chars: list[str] = []
        self._transcript_undo_stack: list[tuple[str, int]] = []
        self._dl_worker: Optional[_DownloadModelWorker] = None
        self._bench_worker: Optional[_BenchmarkWorker] = None

        self._build_ui()
        self.setStyleSheet(build_stylesheet())

        # Load configured or auto-discovered ASL engine
        self._init_vision_engine()
        self._refresh_transcript_ui()
        self.history_page.set_sessions(self.store.list_sessions())

    def _build_ui(self) -> None:
        root_widget = QWidget()
        root_widget.setObjectName("RootWindow")
        self.setCentralWidget(root_widget)

        shell = QHBoxLayout(root_widget)
        shell.setContentsMargins(0, 0, 0, 0)
        shell.setSpacing(0)

        # Left sidebar
        self.sidebar = Sidebar()
        self.sidebar.page_selected.connect(self._switch_page)
        shell.addWidget(self.sidebar)

        # Right main column (TopHeader + Stacked Pages)
        right_col = QVBoxLayout()
        right_col.setContentsMargins(0, 0, 0, 0)
        right_col.setSpacing(0)
        shell.addLayout(right_col, 1)

        # Top header bar
        header = QFrame()
        header.setObjectName("TopHeader")
        header.setFixedHeight(76)
        hdr_lay = QHBoxLayout(header)
        hdr_lay.setContentsMargins(24, 12, 24, 12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self.page_title_lbl = QLabel("Live translator")
        self.page_title_lbl.setStyleSheet(
            f"font-size: 19px; font-weight: 700; color: {PALETTE['text_primary']};"
        )
        self.page_sub_lbl = QLabel("Translate ASL alphabet signs into text in real time.")
        self.page_sub_lbl.setStyleSheet(
            f"font-size: 12.5px; color: {PALETTE['text_secondary']};"
        )
        title_col.addWidget(self.page_title_lbl)
        title_col.addWidget(self.page_sub_lbl)

        # Top-right "Vision engine" selector card matching screenshot
        engine_card = QFrame()
        engine_card.setObjectName("EngineSelectorCard")
        engine_card.setFixedHeight(48)
        engine_card.setMinimumWidth(195)
        eng_lay = QVBoxLayout(engine_card)
        eng_lay.setContentsMargins(12, 5, 10, 5)
        eng_lay.setSpacing(0)

        eng_caption = QLabel("Vision engine")
        eng_caption.setStyleSheet(f"font-size: 10.5px; color: {PALETTE['text_secondary']};")
        self.engine_combo = QComboBox()
        self.engine_combo.setObjectName("EngineCombo")
        self.engine_combo.setCursor(Qt.PointingHandCursor)
        self.engine_combo.currentIndexChanged.connect(self._on_engine_selected)
        eng_lay.addWidget(eng_caption)
        eng_lay.addWidget(self.engine_combo)

        hdr_lay.addLayout(title_col)
        hdr_lay.addStretch()
        hdr_lay.addWidget(engine_card)
        right_col.addWidget(header)

        # Stacked workspace pages
        self.stack = QStackedWidget()
        self.live_page = self._build_live_page()
        self.history_page = SessionHistoryPage()
        self.performance_page = PerformancePage()
        self.settings_page = SettingsPage(self.config)

        self.history_page.speak_requested.connect(self._speak_text)
        self.history_page.copy_requested.connect(self._copy_text)
        self.history_page.delete_requested.connect(self._delete_session)
        self.history_page.clear_all_requested.connect(self._clear_all_sessions)

        self.performance_page.download_model_requested.connect(self._download_pretrained_model)
        self.performance_page.benchmark_requested.connect(self._run_benchmark)
        self.settings_page.settings_applied.connect(self._on_settings_applied)

        self.stack.addWidget(self.live_page)
        self.stack.addWidget(self.history_page)
        self.stack.addWidget(self.performance_page)
        self.stack.addWidget(self.settings_page)
        right_col.addWidget(self.stack, 1)

    def _build_live_page(self) -> QWidget:
        page = QWidget()
        main_lay = QHBoxLayout(page)
        main_lay.setContentsMargins(24, 20, 24, 20)
        main_lay.setSpacing(20)

        # Left column: Camera feed header + Viewport + Info banner
        left_col = QVBoxLayout()
        left_col.setSpacing(12)

        feed_hdr = QHBoxLayout()
        feed_title_col = QVBoxLayout()
        feed_title_col.setSpacing(2)
        feed_title = QLabel("Camera feed")
        feed_title.setStyleSheet(
            f"font-size: 14.5px; font-weight: 700; color: {PALETTE['text_primary']};"
        )
        feed_sub = QLabel("Position one hand inside the frame")
        feed_sub.setStyleSheet(f"font-size: 12px; color: {PALETTE['text_secondary']};")
        feed_title_col.addWidget(feed_title)
        feed_title_col.addWidget(feed_sub)

        # Status pills ("Camera off", "-- FPS")
        self.cam_pill = QFrame()
        self.cam_pill.setObjectName("PillBadge")
        cam_pill_lay = QHBoxLayout(self.cam_pill)
        cam_pill_lay.setContentsMargins(11, 5, 12, 5)
        cam_pill_lay.setSpacing(6)
        self.cam_dot = QLabel("●")
        self.cam_dot.setStyleSheet("color: #9CA3AF; font-size: 9px;")
        self.cam_status_lbl = QLabel("Camera off")
        self.cam_status_lbl.setStyleSheet(
            f"font-size: 11.5px; font-weight: 600; color: {PALETTE['text_primary']};"
        )
        cam_pill_lay.addWidget(self.cam_dot)
        cam_pill_lay.addWidget(self.cam_status_lbl)

        self.fps_pill = QFrame()
        self.fps_pill.setObjectName("PillBadge")
        fps_pill_lay = QHBoxLayout(self.fps_pill)
        fps_pill_lay.setContentsMargins(11, 5, 12, 5)
        fps_pill_lay.setSpacing(6)
        fps_icon = QLabel()
        fps_icon.setPixmap(svg_pixmap("clock", color="#6B7280", size=13))
        self.fps_lbl = QLabel("-- FPS")
        self.fps_lbl.setStyleSheet(
            f"font-size: 11.5px; font-weight: 600; color: {PALETTE['text_primary']};"
        )
        fps_pill_lay.addWidget(fps_icon)
        fps_pill_lay.addWidget(self.fps_lbl)

        feed_hdr.addLayout(feed_title_col)
        feed_hdr.addStretch()
        feed_hdr.addWidget(self.cam_pill)
        feed_hdr.addSpacing(4)
        feed_hdr.addWidget(self.fps_pill)
        left_col.addLayout(feed_hdr)

        # Dark Camera Viewport
        self.viewport = CameraViewport()
        self.viewport.sync_toggles(
            mirror=self.config.mirror_feed,
            auto_add=self.config.auto_add_enabled,
            auto_speak=self.config.auto_speak_words,
        )
        self.viewport.start_clicked.connect(self.start_camera)
        self.viewport.stop_clicked.connect(self.stop_camera)
        self.viewport.mirror_toggled.connect(self._on_mirror_toggled)
        self.viewport.auto_add_toggled.connect(self._on_auto_add_toggled)
        self.viewport.auto_speak_toggled.connect(self._on_auto_speak_toggled)
        left_col.addWidget(self.viewport, 1)

        # Bottom Info Banner
        info_banner = QFrame()
        info_banner.setObjectName("InfoBanner")
        info_lay = QHBoxLayout(info_banner)
        info_lay.setContentsMargins(14, 10, 14, 10)
        info_lay.setSpacing(9)
        info_ico = QLabel()
        info_ico.setPixmap(svg_pixmap("info", color=PALETTE["primary"], size=15))
        self.banner_lbl = QLabel(
            "Live YOLOv8 pipeline: OpenCV webcam capture, One-Euro bounding box smoothing, and temporal voting."
        )
        self.banner_lbl.setWordWrap(True)
        self.banner_lbl.setStyleSheet(
            f"font-size: 12px; color: #374151;"
        )
        info_lay.addWidget(info_ico, 0, Qt.AlignTop)
        info_lay.addWidget(self.banner_lbl, 1)
        left_col.addWidget(info_banner)

        main_lay.addLayout(left_col, 7)

        # Right column: Current Prediction + Live Transcript + Signing Tip
        right_col = QVBoxLayout()
        right_col.setSpacing(14)

        # 1. CURRENT PREDICTION card
        pred_card = QFrame()
        pred_card.setObjectName("Card")
        pred_lay = QVBoxLayout(pred_card)
        pred_lay.setContentsMargins(18, 16, 18, 16)
        pred_lay.setSpacing(12)

        pred_top = QHBoxLayout()
        pred_hdr = QLabel("CURRENT PREDICTION")
        pred_hdr.setStyleSheet(
            f"font-size: 11px; font-weight: 700; letter-spacing: 0.6px; color: {PALETTE['text_secondary']};"
        )
        self.pred_dot = QLabel("●")
        self.pred_dot.setStyleSheet("color: #D1D5DB; font-size: 10px;")
        pred_top.addWidget(pred_hdr)
        pred_top.addStretch()
        pred_top.addWidget(self.pred_dot)

        pred_mid = QHBoxLayout()
        # Matches the emerald bar when waiting, and displays the crisp detected letter when active
        self.pred_letter_lbl = QLabel("—")
        self.pred_letter_lbl.setMinimumWidth(64)
        self.pred_letter_lbl.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)

        conf_col = QVBoxLayout()
        conf_col.setSpacing(1)
        conf_caption = QLabel("Confidence")
        conf_caption.setAlignment(Qt.AlignRight)
        conf_caption.setStyleSheet(f"font-size: 11px; color: {PALETTE['text_secondary']};")
        self.pred_conf_lbl = QLabel("Waiting")
        self.pred_conf_lbl.setAlignment(Qt.AlignRight)
        self.pred_conf_lbl.setStyleSheet(
            f"font-size: 16px; font-weight: 700; color: {PALETTE['text_primary']};"
        )
        conf_col.addWidget(conf_caption)
        conf_col.addWidget(self.pred_conf_lbl)

        pred_mid.addWidget(self.pred_letter_lbl)
        pred_mid.addStretch()
        pred_mid.addLayout(conf_col)

        self.conf_bar = QProgressBar()
        self.conf_bar.setObjectName("ConfidenceBar")
        self.conf_bar.setTextVisible(False)
        self.conf_bar.setRange(0, 100)
        self.conf_bar.setValue(0)

        self.add_letter_btn = QPushButton("  Add letter to transcript")
        self.add_letter_btn.setObjectName("PrimaryButton")
        self.add_letter_btn.setCursor(Qt.PointingHandCursor)
        self.add_letter_btn.setFixedHeight(40)
        self.add_letter_btn.setEnabled(False)
        self.add_letter_btn.setIcon(svg_icon("check", color="#9CA3AF", size=15))
        self.add_letter_btn.clicked.connect(self._add_current_letter)

        pred_lay.addLayout(pred_top)
        pred_lay.addLayout(pred_mid)
        pred_lay.addWidget(self.conf_bar)
        pred_lay.addWidget(self.add_letter_btn)
        self._set_prediction_idle_visual()
        right_col.addWidget(pred_card)

        # 2. Live transcript card
        trans_card = QFrame()
        trans_card.setObjectName("Card")
        trans_lay = QVBoxLayout(trans_card)
        trans_lay.setContentsMargins(18, 16, 18, 16)
        trans_lay.setSpacing(12)

        trans_hdr = QHBoxLayout()
        trans_title_col = QVBoxLayout()
        trans_title_col.setSpacing(1)
        trans_title = QLabel("Live transcript")
        trans_title.setStyleSheet(
            f"font-size: 14px; font-weight: 700; color: {PALETTE['text_primary']};"
        )
        self.letter_count_lbl = QLabel("0 letters")
        self.letter_count_lbl.setStyleSheet(
            f"font-size: 11.5px; color: {PALETTE['text_secondary']};"
        )
        trans_title_col.addWidget(trans_title)
        trans_title_col.addWidget(self.letter_count_lbl)

        clear_btn = QPushButton()
        clear_btn.setObjectName("IconButton")
        clear_btn.setToolTip("Clear transcript")
        clear_btn.setCursor(Qt.PointingHandCursor)
        clear_btn.setIcon(svg_icon("trash", color="#6B7280", size=16))
        clear_btn.clicked.connect(self._clear_transcript)

        trans_hdr.addLayout(trans_title_col)
        trans_hdr.addStretch()
        trans_hdr.addWidget(clear_btn)

        transcript_box = QFrame()
        transcript_box.setObjectName("TranscriptBox")
        transcript_box.setFixedHeight(96)
        tbox_lay = QVBoxLayout(transcript_box)
        tbox_lay.setContentsMargins(10, 8, 10, 8)
        self.transcript_lbl = QPlainTextEdit()
        self.transcript_lbl.setReadOnly(True)

        # Allow clicking and moving the text cursor.
        self.transcript_lbl.setTextInteractionFlags(
            Qt.TextSelectableByMouse | Qt.TextSelectableByKeyboard
        )
        self.transcript_lbl.setCursorWidth(2)
        self.transcript_lbl.setPlaceholderText(
            "Your recognised letters appear here."
        )
        self.transcript_lbl.setFrameShape(QFrame.NoFrame)

        self.transcript_lbl.setStyleSheet("""
            QPlainTextEdit {
                background: transparent;
                border: none;
                font-size: 14px;
                font-weight: 500;
                color: #111827;
            }
        """)

        tbox_lay.addWidget(self.transcript_lbl)

        # Primary 2-button row matching screenshot: Copy text | Undo
        btn_row1 = QHBoxLayout()
        btn_row1.setSpacing(8)
        self.copy_btn = QPushButton("  Copy Text")
        self.copy_btn.setObjectName("SecondaryButton")
        self.copy_btn.setCursor(Qt.PointingHandCursor)
        self.copy_btn.setIcon(svg_icon("copy", color="#374151", size=14))
        self.copy_btn.clicked.connect(lambda: self._copy_text(self._transcript_text()))

        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setObjectName("SecondaryButton")
        self.undo_btn.setCursor(Qt.PointingHandCursor)
        self.undo_btn.clicked.connect(self._undo_transcript)
        self.undo_btn.setToolTip("Undo the last text change")

        self.delete_selected_btn = QPushButton("Delete")
        self.delete_selected_btn.setObjectName("SecondaryButton")
        self.delete_selected_btn.setCursor(Qt.PointingHandCursor)
        self.delete_selected_btn.setFocusPolicy(Qt.NoFocus)
        self.delete_selected_btn.setEnabled(False)
        self.delete_selected_btn.setToolTip(
            "Click immediately after the letter you want to delete"
        )

        self.delete_selected_btn.clicked.connect(
            self._delete_selected_letters
        )

        self.transcript_lbl.cursorPositionChanged.connect(
            self._update_delete_selected_button
        )

        btn_row1.addWidget(self.copy_btn, 1)
        btn_row1.addWidget(self.undo_btn, 1)
        btn_row1.addWidget(self.delete_selected_btn, 1)

        # Secondary utility row for Space, Text-to-Speech, and Save session
        btn_row2 = QHBoxLayout()
        btn_row2.setSpacing(8)
        self.space_btn = QPushButton("Space")
        self.space_btn.setObjectName("SecondaryButton")
        self.space_btn.setCursor(Qt.PointingHandCursor)
        self.space_btn.clicked.connect(self._add_space)

        self.speak_btn = QPushButton("  Speak")
        self.speak_btn.setObjectName("SecondaryButton")
        self.speak_btn.setCursor(Qt.PointingHandCursor)
        self.speak_btn.setIcon(svg_icon("volume", color=PALETTE["primary"], size=14))
        self.speak_btn.clicked.connect(lambda: self._speak_text(self._transcript_text()))

        self.save_btn = QPushButton("Save")
        self.save_btn.setObjectName("SecondaryButton")
        self.save_btn.setCursor(Qt.PointingHandCursor)
        self.save_btn.clicked.connect(self._save_current_session)

        btn_row2.addWidget(self.space_btn, 1)
        btn_row2.addWidget(self.speak_btn, 1)
        btn_row2.addWidget(self.save_btn, 1)

        trans_lay.addLayout(trans_hdr)
        trans_lay.addWidget(transcript_box)
        trans_lay.addLayout(btn_row1)
        trans_lay.addLayout(btn_row2)
        right_col.addWidget(trans_card)

        # Collapsible signing guide below Live transcript.
        self.signing_guide_panel = SigningGuidePanel()
        right_col.addWidget(self.signing_guide_panel)

        right_col.addStretch()

        wrapper = QWidget()
        wrapper.setMinimumWidth(320)
        wrapper.setMaximumWidth(385)
        wrapper.setLayout(right_col)

        # Scroll the right-hand cards without scrolling the camera.
        self.live_side_scroll = QScrollArea()
        self.live_side_scroll.setWidgetResizable(True)
        self.live_side_scroll.setFrameShape(QFrame.NoFrame)
        self.live_side_scroll.setHorizontalScrollBarPolicy(
            Qt.ScrollBarAlwaysOff
        )
        self.live_side_scroll.setMinimumWidth(340)
        self.live_side_scroll.setMaximumWidth(405)
        self.live_side_scroll.setWidget(wrapper)
        self.signing_guide_panel.toggle_btn.toggled.connect(self._reveal_guide)
        self.signing_guide_panel.letter_group.buttonClicked.connect(
            self._reveal_reference
        )

        main_lay.addWidget(self.live_side_scroll, 3)

        return page

    def _reveal_guide(self, expanded: bool) -> None:
        if expanded:
            # Let the scroll area recalculate its range after the panel opens.
            QTimer.singleShot(0, lambda: self.live_side_scroll.ensureWidgetVisible(
                self.signing_guide_panel, 0, 8
            ))

    def _reveal_reference(self) -> None:
        QTimer.singleShot(0, lambda: self.live_side_scroll.ensureWidgetVisible(
            self.signing_guide_panel.reference, 0, 8
        ))

    def _init_vision_engine(self) -> None:
        self._populate_engine_combo()
        self._load_engine(self.config.vision_engine)

    def _load_engine(self, key: str) -> bool:
        # Avoid changing model state while the worker is running inference.
        restart = self.pipeline.isRunning()
        if restart:
            self.stop_camera()
            if self.pipeline.isRunning():
                self._sync_engine_combo_selection()
                self.banner_lbl.setText("Camera is stopping. Select the model again when it stops.")
                return False
        ok = self.detector.load_engine(
            key,
            custom_path=self.config.custom_model_path,
            use_half=self.config.use_half,
        )
        self._sync_engine_combo_selection()
        self._refresh_engine_badges()
        if not ok:
            self.banner_lbl.setText(self.detector.load_error)
        if restart and self.detector.is_ready:
            self.start_camera()
        return ok

    def _populate_engine_combo(self) -> None:
        self.engine_combo.blockSignals(True)
        self.engine_combo.clear()
        engines = self.detector.available_engines()
        for eng in engines:
            self.engine_combo.addItem(eng.display_name, eng.key)
        if self.config.custom_model_path and Path(self.config.custom_model_path).exists():
            self.engine_combo.addItem(
                f"Custom ({Path(self.config.custom_model_path).stem})", "custom"
            )
        if self.engine_combo.count() == 0:
            self.engine_combo.addItem("No model loaded", "")
        self.engine_combo.blockSignals(False)

    def _sync_engine_combo_selection(self) -> None:
        self.engine_combo.blockSignals(True)
        idx = self.engine_combo.findData(self.detector.engine_key)
        if idx >= 0:
            self.engine_combo.setCurrentIndex(idx)
        self.engine_combo.blockSignals(False)

    def _refresh_engine_badges(self) -> None:
        if not self.detector.is_ready:
            self.viewport.set_engine_badge("No ASL model loaded", is_ready=False)
            self.banner_lbl.setText(
                "No trained ASL model found in models/. Go to Performance to download weights "
                "or select a custom .pt / .onnx file in Settings."
            )
            self.performance_page.model_status_lbl.setText(
                "No local ASL .pt/.onnx model active. Click 'Download ASL Weights' to fetch "
                "open-source ASL YOLO weights from Hugging Face, or train with train_asl.py."
            )
        else:
            name = self.detector.model_path.name if self.detector.model_path else "YOLOv8 ASL"
            short_dev = "CUDA" if "CUDA" in self.detector.device_label else self.detector.device_label
            self.viewport.set_engine_badge(
                f"{name} · {short_dev}", is_ready=True
            )
            self.banner_lbl.setText(
                f"{name} on {self.detector.device_label}  ·  {self.config.imgsz} px  ·  "
                f"Smoothing {'on' if self.config.smoothing_enabled else 'off'}"
            )
            self.performance_page.model_status_lbl.setText(
                f"Active model: {self.detector.model_path} ({self.detector.device_label})."
            )

    def _on_engine_selected(self, index: int) -> None:
        key = self.engine_combo.itemData(index)
        if not key:
            return
        if self._load_engine(key):
            self.config.vision_engine = key
            self.config.save()

    def _switch_page(self, key: str) -> None:
        mapping = {"live": 0, "history": 1, "performance": 2, "settings": 3}
        self.stack.setCurrentIndex(mapping.get(key, 0))
        title, sub = self.PAGE_META.get(key, self.PAGE_META["live"])
        self.page_title_lbl.setText(title)
        self.page_sub_lbl.setText(sub)
        if key == "performance":
            self._refresh_performance()

    def _refresh_performance(self) -> None:
        self.performance_page.update_telemetry(
            self.pipeline.fps_history, self.pipeline.latency_history,
            self.detector.device_label, self.config.smoothing_enabled,
            self.pipeline.stats,
        )

    # --- Camera & Pipeline controls ---

    def start_camera(self) -> None:
        if self.pipeline.isRunning():
            return
        if self._bench_worker is not None and self._bench_worker.isRunning():
            QMessageBox.information(self, "Benchmark", "Wait for the benchmark to finish before starting the camera.")
            return
        if not self.detector.is_ready:
            QMessageBox.warning(self, "Vision engine", self.detector.load_error or "Select an ASL model first.")
            return
        self.pipeline.apply_config(self.config)
        self.pipeline.start()

    def stop_camera(self) -> None:
        if not self.pipeline.isRunning():
            return
        self.pipeline.stop_pipeline()

    def _on_pipeline_status(self, running: bool, message: str) -> None:
        if self.stack.currentIndex() == 2:
            self._refresh_performance()
        self.viewport.set_live_state(running)
        self.cam_status_lbl.setText(message)
        self.cam_dot.setStyleSheet(
            f"color: {'#10B981' if running else '#9CA3AF'}; font-size: 9px;"
        )
        if not running:
            self.fps_lbl.setText("-- FPS")
            self._current_detection = None
            self._set_prediction_idle_visual()

    def _on_pipeline_error(self, message: str) -> None:
        QMessageBox.warning(self, "Camera Error", message)

    def _on_frame_ready(self, packet: FramePacket) -> None:
        self.viewport.update_frame(packet.qimage, packet.inference_ms, packet.device_label)
        self.fps_lbl.setText(f"{packet.fps:.1f} FPS" if packet.fps > 0 else "-- FPS")

        self._current_detection = packet.detection
        if packet.detection is None:
            self._set_prediction_idle_visual()
            self._committed_auto_letter = None
            if self.config.auto_add_enabled:
                self.viewport.set_auto_add_status("Waiting for sign")
            else:
                self.viewport.set_auto_add_status("")
        else:
            det = packet.detection
            pct = int(round(det.confidence * 100))
            self.pred_dot.setStyleSheet("color: #10B981; font-size: 10px;")
            self.pred_letter_lbl.setFixedSize(64, 42)
            self.pred_letter_lbl.setText(det.label)
            self.pred_letter_lbl.setStyleSheet(
                f"font-size: 30px; font-weight: 800; color: {PALETTE['primary']}; background: transparent;"
            )
            self.pred_conf_lbl.setText(f"{pct}%")
            self.conf_bar.setValue(pct)
            can_add = (
                det.confidence >= self.config.min_insert_confidence
                and det.agreement_ratio >= self.config.vote_agreement_ratio
            )
            self.add_letter_btn.setEnabled(can_add)
            icon_color = "#FFFFFF" if can_add else "#9CA3AF"
            self.add_letter_btn.setIcon(svg_icon("check", color=icon_color, size=15))

            if self.config.auto_add_enabled:
                agreement_pct = int(round(det.agreement_ratio * 100))
                hold_pct = int(round(det.dwell_progress * 100))
                if self._committed_auto_letter == det.label:
                    self.viewport.set_auto_add_status(
                        f"{det.label} added - change sign or remove hand"
                    )
                elif not can_add:
                    self.viewport.set_auto_add_status(
                        f"Hold steady - {agreement_pct}% agreement"
                    )
                elif det.dwell_progress >= 1.0:
                    self.viewport.set_auto_add_status("Ready to add")
                else:
                    self.viewport.set_auto_add_status(f"Hold steady {hold_pct}%")

        if packet.auto_commit_letter:
            self._committed_auto_letter = packet.auto_commit_letter
            self._append_letter(packet.auto_commit_letter)
            self.viewport.set_auto_add_status(
                f"{packet.auto_commit_letter} added - change sign or remove hand"
            )

        if self.stack.currentIndex() == 2:
            self._refresh_performance()

    def _set_prediction_idle_visual(self) -> None:
        self.pred_dot.setStyleSheet("color: #D1D5DB; font-size: 10px;")
        self.pred_letter_lbl.setText("")
        self.pred_letter_lbl.setFixedSize(36, 7)
        self.pred_letter_lbl.setStyleSheet(
            f"background-color: {PALETTE['primary']}; border-radius: 3px;"
        )
        self.pred_conf_lbl.setText("Waiting")
        self.conf_bar.setValue(0)
        self.add_letter_btn.setEnabled(False)
        self.add_letter_btn.setIcon(svg_icon("check", color="#9CA3AF", size=15))

    # --- Transcript & TTS ---

    def _transcript_text(self) -> str:
        return "".join(self._transcript_chars)

    def _refresh_transcript_ui(self, cursor_after=None) -> None:
        raw = self._transcript_text()
        editor = self.transcript_lbl

        old_text = editor.toPlainText()
        old_cursor = editor.textCursor()
        position = old_cursor.position()
        anchor = old_cursor.anchor()

        following_end = (
                not old_cursor.hasSelection()
                and position == len(old_text)
        )

        if raw != old_text:
            editor.blockSignals(True)
            editor.setPlainText(raw)

            cursor = editor.textCursor()

            if cursor_after is not None:
                cursor.setPosition(min(cursor_after, len(raw)))

            elif following_end:
                cursor.setPosition(len(raw))

            else:
                # Keep the cursor/selection when new letters arrive.
                cursor.setPosition(min(anchor, len(raw)))
                cursor.setPosition(
                    min(position, len(raw)),
                    QTextCursor.KeepAnchor,
                )

            editor.setTextCursor(cursor)
            editor.blockSignals(False)

        count = len(raw.replace(" ", ""))
        noun = "letter" if count == 1 else "letters"

        self.letter_count_lbl.setText(f"{count} {noun}")

        has_text = bool(raw)
        self.copy_btn.setEnabled(has_text)
        self.undo_btn.setEnabled(bool(self._transcript_undo_stack))
        self.speak_btn.setEnabled(has_text)
        self.save_btn.setEnabled(has_text)

        self._update_delete_selected_button()

    def _update_delete_selected_button(self) -> None:
        position = self.transcript_lbl.textCursor().position()

        self.delete_selected_btn.setEnabled(
            position > 0 and bool(self._transcript_text())
        )

    def _add_current_letter(self) -> None:
        if self._current_detection is None:
            return
        if (
            self._current_detection.confidence >= self.config.min_insert_confidence
            and self._current_detection.agreement_ratio >= self.config.vote_agreement_ratio
        ):
            self._append_letter(self._current_detection.label)

    def _remember_transcript(self) -> None:
        """Save the text and cursor before changing the transcript."""
        self._transcript_undo_stack.append((
            self._transcript_text(),
            self.transcript_lbl.textCursor().position(),
        ))

        # Keep the most recent 100 text changes.
        if len(self._transcript_undo_stack) > 100:
            del self._transcript_undo_stack[0]

    def _append_letter(self, letter: str) -> None:
        if not letter:
            return

        self._remember_transcript()
        self._transcript_chars.append(letter)
        self._refresh_transcript_ui()

    def _add_space(self) -> None:
        if (
                not self._transcript_chars
                or self._transcript_chars[-1] == " "
        ):
            return

        last_word = self._transcript_text().split(" ")[-1]

        self._remember_transcript()
        self._transcript_chars.append(" ")
        self._refresh_transcript_ui()

        if self.config.auto_speak_words and last_word:
            self._speak_text(last_word, interrupt_pending=False)

    def _delete_selected_letters(self) -> None:
        position = self.transcript_lbl.textCursor().position()
        raw = self._transcript_text()

        if position <= 0 or position > len(raw):
            return

        self._remember_transcript()

        # Delete the character immediately before the cursor.
        self._transcript_chars = list(
            raw[:position - 1] + raw[position:]
        )

        self._refresh_transcript_ui(cursor_after=position - 1)
        self.transcript_lbl.setFocus()

    def _clear_transcript(self) -> None:
        if not self._transcript_chars:
            return

        self._remember_transcript()
        self._transcript_chars.clear()
        self._refresh_transcript_ui(cursor_after=0)

    def _undo_transcript(self) -> None:
        if not self._transcript_undo_stack:
            return

        text, position = self._transcript_undo_stack.pop()

        self._transcript_chars = list(text)
        self._refresh_transcript_ui(cursor_after=position)
        self.transcript_lbl.setFocus()

    def _copy_text(self, text: str) -> None:
        if text.strip():
            QApplication.clipboard().setText(text)

    def _speak_text(self, text: str, *, interrupt_pending: bool = True) -> None:
        if not text.strip():
            return
        self.tts.enabled = self.config.tts_enabled
        self.tts.rate = self.config.tts_rate
        self.tts.speak(text, interrupt_pending=interrupt_pending)

    def _save_current_session(self, silent: bool = False) -> None:
        raw = self._transcript_text().strip()
        if not raw:
            return
        stats = self.pipeline.stats
        dur, avg_fps, avg_lat, avg_conf = stats.summary()
        self.store.add_session(
            transcript=raw,
            duration_sec=dur,
            avg_fps=avg_fps,
            avg_latency_ms=avg_lat,
            avg_confidence=avg_conf,
            engine_name=stats.engine_name,
        )
        self.history_page.set_sessions(self.store.list_sessions())
        if not silent:
            QMessageBox.information(self, "Session Saved", f"Saved transcript '{raw}' to Session history.")

    def _delete_session(self, session_id: str) -> None:
        self.store.delete_session(session_id)
        self.history_page.set_sessions(self.store.list_sessions())

    def _clear_all_sessions(self) -> None:
        self.store.clear_all()
        self.history_page.set_sessions([])

    # --- Quick toggles & Settings ---

    def _on_mirror_toggled(self, checked: bool) -> None:
        self.config.mirror_feed = checked
        self.config.save()
        self.pipeline.apply_config(self.config)

    def _on_auto_add_toggled(self, checked: bool) -> None:
        self.config.auto_add_enabled = checked
        if not checked:
            self._committed_auto_letter = None
            self.viewport.set_auto_add_status("")
        self.config.save()
        self.pipeline.apply_config(self.config)

    def _on_auto_speak_toggled(self, checked: bool) -> None:
        self.config.auto_speak_words = checked
        self.settings_page.auto_speak_chk.setChecked(checked)
        self.config.save()

    def _on_settings_applied(self, cfg: AppConfig) -> None:
        self.config = cfg
        if not cfg.auto_add_enabled:
            self._committed_auto_letter = None
            self.viewport.set_auto_add_status("")
        self.tts.enabled = cfg.tts_enabled
        self.tts.rate = cfg.tts_rate
        self.viewport.sync_toggles(
            mirror=cfg.mirror_feed,
            auto_add=cfg.auto_add_enabled,
            auto_speak=cfg.auto_speak_words,
        )
        self.pipeline.apply_config(cfg)
        self._init_vision_engine()

    # --- Model download & benchmark ---

    def _download_pretrained_model(self) -> None:
        if self._dl_worker is not None and self._dl_worker.isRunning():
            return
        self.performance_page.download_btn.setEnabled(False)
        self.performance_page.download_btn.setText("Downloading...")
        self._dl_worker = _DownloadModelWorker()
        self._dl_worker.finished_ok.connect(self._on_download_ok)
        self._dl_worker.failed.connect(self._on_download_err)
        self._dl_worker.start()

    def _on_download_ok(self, path_str: str) -> None:
        self.performance_page.download_btn.setEnabled(True)
        self.performance_page.download_btn.setText("Download ASL Weights")
        key = f"pt:{Path(path_str).name}"
        self._populate_engine_combo()
        if not self._load_engine(key):
            QMessageBox.warning(self, "Model unavailable", self.detector.load_error)
            return
        self.config.vision_engine = key
        self.config.save()
        QMessageBox.information(
            self, "ASL Model Ready", f"Downloaded and activated ASL weights:\n{path_str}"
        )

    def _on_download_err(self, err: str) -> None:
        self.performance_page.download_btn.setEnabled(True)
        self.performance_page.download_btn.setText("Download ASL Weights")
        QMessageBox.warning(self, "Download Failed", f"Could not download ASL weights:\n{err}")

    def _run_benchmark(self) -> None:
        if self.pipeline.isRunning():
            QMessageBox.information(self, "Benchmark", "Stop the camera first so both tasks don't compete for CPU time.")
            return
        if self.detector.model_path is None:
            QMessageBox.information(
                self,
                "Benchmark",
                "Select or download a real .pt / .onnx ASL model first to benchmark GPU/CPU FPS.",
            )
            return
        if self._bench_worker is not None and self._bench_worker.isRunning():
            return
        self.performance_page.bench_btn.setEnabled(False)
        self.performance_page.bench_btn.setText("Benchmarking...")
        self._bench_worker = _BenchmarkWorker(self.detector.model_path, self.config.imgsz)
        self._bench_worker.finished_ok.connect(self._on_bench_ok)
        self._bench_worker.failed.connect(self._on_bench_err)
        self._bench_worker.start()

    def _on_bench_ok(self, stats: dict) -> None:
        self.performance_page.bench_btn.setEnabled(True)
        self.performance_page.bench_btn.setText("Run 60-Frame Benchmark")
        QMessageBox.information(
            self,
            "Benchmark Results",
            f"Model: {self._bench_worker.weights_path.name}\n"
            f"Input Size: {int(stats['imgsz'])} px\n"
            f"Average Latency: {stats['avg_ms']} ms / frame\n"
            f"Synthetic inference: {stats['fps']} FPS\n"
            "Check Pipeline FPS with the camera running for live performance.",
        )

    def _on_bench_err(self, err: str) -> None:
        self.performance_page.bench_btn.setEnabled(True)
        self.performance_page.bench_btn.setText("Run 60-Frame Benchmark")
        QMessageBox.warning(self, "Benchmark Error", err)

    def closeEvent(self, event) -> None:  # noqa: N802
        self.pipeline.stop_pipeline()
        self.tts.stop()
        super().closeEvent(event)
