"""Low-latency threaded OpenCV webcam capture with latest-frame drop buffer."""

from __future__ import annotations

import platform
import threading
import time
from typing import Optional

import cv2
import numpy as np


class WebcamStream:
    """Producer thread that continuously grabs frames from OpenCV VideoCapture.

    Only the newest frame is retained in memory so inference never falls behind
    due to queued stale frames.
    """

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: int = 30,
        mirror: bool = True,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self.mirror = mirror

        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._last_timestamp: float = 0.0
        self._capture_fps: float = 0.0
        self.last_error: str = ""

    def start(self) -> bool:
        """Open the webcam and begin the background capture loop."""
        if self._running:
            return True

        self.last_error = ""
        cap = self._open_capture(self.camera_index)
        if cap is None or not cap.isOpened():
            self.last_error = (
                f"Unable to open camera #{self.camera_index}. "
                "Check that your webcam is connected and not used by another app."
            )
            return False

        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.target_fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._cap = cap
        self._running = True
        self._frame_seq = 0
        self._latest_frame = None
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _open_capture(self, index: int) -> Optional[cv2.VideoCapture]:
        if platform.system() == "Windows":
            cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        cap = cv2.VideoCapture(index)
        return cap

    def _capture_loop(self) -> None:
        fps_counter = 0
        fps_window_start = time.perf_counter()

        while self._running and self._cap is not None:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                time.sleep(0.005)
                continue

            if self.mirror:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            fps_counter += 1
            elapsed = now - fps_window_start
            if elapsed >= 0.5:
                self._capture_fps = fps_counter / elapsed
                fps_counter = 0
                fps_window_start = now

            with self._lock:
                self._latest_frame = frame
                self._frame_seq += 1
                self._last_timestamp = now

    def read_latest(self, last_seq: int = -1) -> tuple[int, Optional[np.ndarray], float]:
        """Return (frame_seq, frame_copy, timestamp) if newer than last_seq."""
        with self._lock:
            if self._latest_frame is None or self._frame_seq == last_seq:
                return self._frame_seq, None, self._last_timestamp
            return self._frame_seq, self._latest_frame.copy(), self._last_timestamp

    @property
    def capture_fps(self) -> float:
        return self._capture_fps

    @property
    def is_running(self) -> bool:
        return self._running

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        with self._lock:
            self._latest_frame = None

    @staticmethod
    def list_available_cameras(max_check: int = 4) -> list[int]:
        """Probe indices 0..max_check-1 for accessible cameras."""
        available: list[int] = []
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        for idx in range(max_check):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                available.append(idx)
            cap.release()
        return available or [0]
