"""Real-time Qt worker thread coordinating webcam capture, YOLO inference, and stabilization."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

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


@dataclass
class SessionStats:
    """Count completed frames and skipped webcam samples across the entire run."""

    started: float = 0.0
    stopped: Optional[float] = None
    frames: int = 0
    skipped: int = 0
    total_ms: float = 0.0
    confidence_sum: float = 0.0
    detections: int = 0
    min_fps: Optional[int] = None
    engine_name: str = "YOLOv8 ASL"
    _second: int = 0
    _count: int = 0

    def _finish_seconds(self, now: float) -> None:
        second = int(now - self.started)
        if second > self._second:
            count = self._count if second == self._second + 1 else 0
            self.min_fps = count if self.min_fps is None else min(self.min_fps, count)
            self._second, self._count = second, 0

    def stop(self, now: float) -> None:
        self.stopped = now
        if self.frames:
            self._finish_seconds(now)

    def record(self, now: float, skipped: int, infer_ms: float, detection: Optional[Detection]) -> None:
        self._finish_seconds(now)
        self._count += 1
        self.frames += 1
        self.skipped += skipped
        self.total_ms += infer_ms
        if detection is not None and not detection.is_ghost:
            self.confidence_sum += detection.confidence * 100
            self.detections += 1

    def summary(self) -> tuple[float, float, float, float]:
        if not self.frames:
            return 0.0, 0.0, 0.0, 0.0
        end = self.stopped if self.stopped is not None else time.perf_counter()
        duration = max(end - self.started, 1e-6)
        return (duration, self.frames / duration, self.total_ms / self.frames,
                self.confidence_sum / max(1, self.detections))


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
        self.stats = SessionStats()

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
        # The user can select a different model after stopping, before saving.
        model_path = self.detector.model_path
        self.stats = SessionStats(engine_name=model_path.name) if model_path else SessionStats()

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
        self.status_changed.emit(True, "Camera live")

        last_seq = -1
        frame_times: deque[float] = deque(maxlen=30)

        try:
            while not self._stop_flag:
                seq, frame, _ts = stream.read_latest(last_seq)
                if frame is None:
                    self.msleep(4)
                    continue

                now = time.perf_counter()
                if last_seq < 0:
                    self.stats.started = now
                skipped = max(0, seq - last_seq - 1) if last_seq >= 0 else 0
                last_seq = seq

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

                # Keep a Qt-owned frame after the worker releases the OpenCV array.
                h, w = annotated.shape[:2]
                qimg = QImage(annotated.data, w, h, annotated.strides[0], QImage.Format_BGR888).copy()
                completed = time.perf_counter()
                self.stats.record(completed, skipped, infer_ms, stable_det)
                frame_times.append(completed)
                if len(frame_times) >= 2:
                    span = frame_times[-1] - frame_times[0]
                    pipeline_fps = (len(frame_times) - 1) / max(span, 1e-4)
                else:
                    pipeline_fps = 0.0

                self.fps_history.append(pipeline_fps)
                self.latency_history.append(infer_ms)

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
        except Exception as exc:
            self.error_occurred.emit(f"Video processing failed: {exc}")
        finally:
            self.stats.stop(time.perf_counter())
            stream.stop()
            self._stream = None
            self.status_changed.emit(False, "Camera off")

    def stop_pipeline(self) -> None:
        self._stop_flag = True
        if self.isRunning():
            self.wait(2000)

    def session_summary(self) -> tuple[float, float, float, float]:
        """Return (duration_sec, avg_fps, avg_latency_ms, avg_confidence)."""
        return self.stats.summary()
