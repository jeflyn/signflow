"""Real-time Qt worker thread coordinating webcam capture, YOLO inference, and stabilization."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from signflow.config import AppConfig
from signflow.core.camera import WebcamStream
from signflow.core.detector import VisionDetector, draw_detection_overlay
from signflow.core.stabilizer import Detection, PredictionStabilizer


@dataclass
class FramePacket:
    qimage: QImage
    detection: Optional[Detection]
    fps: float
    capture_fps: float
    inference_ms: float
    device_label: str
    auto_commit_letter: Optional[str] = None


class TranslationPipeline(QThread):
    """Background multimedia pipeline running capture -> YOLOv8 -> stabilizer -> Qt frame."""

    frame_ready = Signal(object)  # emits FramePacket
    status_changed = Signal(bool, str)  # running, message
    error_occurred = Signal(str)

    def __init__(self, config: AppConfig, detector: VisionDetector) -> None:
        super().__init__()
        self.config = config
        self.detector = detector
        self.stabilizer = PredictionStabilizer(
            enabled=config.smoothing_enabled,
            min_cutoff=config.one_euro_min_cutoff,
            beta=config.one_euro_beta,
            vote_window=config.vote_window,
            grace_frames=config.hold_grace_frames,
            dwell_sec=config.auto_add_dwell_sec,
            cooldown_sec=config.auto_add_cooldown_sec,
            min_insert_confidence=config.min_insert_confidence,
            vote_agreement_ratio=config.vote_agreement_ratio,
        )
        self._stop_flag = False
        self._stream: Optional[WebcamStream] = None

        # Telemetry accumulators for Performance page & session summary
        self.fps_history: deque[float] = deque(maxlen=120)
        self.latency_history: deque[float] = deque(maxlen=120)
        self.conf_history: deque[float] = deque(maxlen=240)
        self.session_started_at: float = 0.0

    def apply_config(self, config: AppConfig) -> None:
        self.config = config
        if self._stream is not None:
            self._stream.mirror = config.mirror_feed
        self.stabilizer.reconfigure(
            enabled=config.smoothing_enabled,
            min_cutoff=config.one_euro_min_cutoff,
            beta=config.one_euro_beta,
            vote_window=config.vote_window,
            grace_frames=config.hold_grace_frames,
            dwell_sec=config.auto_add_dwell_sec,
            cooldown_sec=config.auto_add_cooldown_sec,
            min_insert_confidence=config.min_insert_confidence,
            vote_agreement_ratio=config.vote_agreement_ratio,
        )

    def run(self) -> None:
        self._stop_flag = False
        self.stabilizer.reset()
        self.fps_history.clear()
        self.latency_history.clear()
        self.conf_history.clear()

        stream = WebcamStream(
            camera_index=self.config.camera_index,
            width=self.config.camera_width,
            height=self.config.camera_height,
            target_fps=self.config.target_fps,
            mirror=self.config.mirror_feed,
        )
        if not stream.start():
            self.error_occurred.emit(stream.last_error or "Could not access webcam.")
            self.status_changed.emit(False, "Camera error")
            return

        self._stream = stream
        self.session_started_at = time.perf_counter()
        self.status_changed.emit(True, "Camera live")

        last_seq = -1
        frame_times: deque[float] = deque(maxlen=30)

        try:
            while not self._stop_flag:
                seq, frame, _ts = stream.read_latest(last_seq)
                if frame is None:
                    self.msleep(4)
                    continue

                last_seq = seq
                now = time.perf_counter()

                raw_det, infer_ms = self.detector.predict(
                    frame,
                    imgsz=self.config.imgsz,
                    conf=self.config.conf_threshold,
                    iou=self.config.iou_threshold,
                )

                stable_det, auto_letter = self.stabilizer.update(raw_det, now=now)

                # Render stabilized bounding box + confidence badge onto frame
                annotated = draw_detection_overlay(
                    frame,
                    stable_det,
                    auto_add_enabled=self.config.auto_add_enabled,
                )

                rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                bytes_per_line = ch * w
                qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888).copy()

                frame_times.append(now)
                if len(frame_times) >= 2:
                    span = frame_times[-1] - frame_times[0]
                    pipeline_fps = (len(frame_times) - 1) / max(span, 1e-4)
                else:
                    pipeline_fps = 0.0

                self.fps_history.append(pipeline_fps)
                self.latency_history.append(infer_ms)
                if stable_det is not None:
                    self.conf_history.append(stable_det.confidence * 100.0)

                packet = FramePacket(
                    qimage=qimg,
                    detection=stable_det,
                    fps=pipeline_fps,
                    capture_fps=stream.capture_fps,
                    inference_ms=infer_ms,
                    device_label=self.detector.device_label,
                    auto_commit_letter=auto_letter if self.config.auto_add_enabled else None,
                )
                self.frame_ready.emit(packet)
        finally:
            stream.stop()
            self._stream = None
            self.status_changed.emit(False, "Camera off")

    def stop_pipeline(self) -> None:
        self._stop_flag = True
        if self.isRunning():
            self.wait(2000)

    def session_summary(self) -> tuple[float, float, float, float]:
        """Return (duration_sec, avg_fps, avg_latency_ms, avg_confidence)."""
        dur = max(0.0, time.perf_counter() - self.session_started_at) if self.session_started_at else 0.0
        avg_fps = sum(self.fps_history) / len(self.fps_history) if self.fps_history else 0.0
        avg_lat = sum(self.latency_history) / len(self.latency_history) if self.latency_history else 0.0
        avg_conf = sum(self.conf_history) / len(self.conf_history) if self.conf_history else 0.0
        return dur, avg_fps, avg_lat, avg_conf
