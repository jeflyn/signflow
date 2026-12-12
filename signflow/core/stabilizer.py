"""Bounding-box flicker suppression and temporal label stabilization.

Combines:
1. A velocity-adaptive One-Euro Filter on bounding box coordinates (x1, y1, x2, y2)
   to eliminate jitter when holding a sign steady while remaining responsive during motion.
2. Sliding-window confidence-weighted voting + grace-frame persistence so transient
   1-2 frame misclassifications or missed detections do not flicker the UI.
3. Dwell tracking to support hands-free auto-commit into the transcript.
"""

from __future__ import annotations

import math
import time
from collections import Counter, deque
from dataclasses import dataclass
from typing import Optional



@dataclass
class Detection:
    """Single hand-sign detection output."""

    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixel coords
    dwell_progress: float = 0.0
    is_ghost: bool = False  # True when held across brief missed frames
    agreement_ratio: float = 0.0


class _LowPassFilter:
    def __init__(self) -> None:
        self._initialized = False
        self._y = 0.0

    def filter(self, value: float, alpha: float) -> float:
        if not self._initialized:
            self._initialized = True
            self._y = value
            return value
        self._y = alpha * value + (1.0 - alpha) * self._y
        return self._y

    def reset(self) -> None:
        self._initialized = False


class OneEuroFilter:
    """1-Euro low-pass filter (Casiez et al., CHI 2012) for smooth 2D coordinates."""

    def __init__(
        self,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        d_cutoff: float = 1.0,
    ) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_filter = _LowPassFilter()
        self._dx_filter = _LowPassFilter()
        self._last_time: Optional[float] = None
        self._last_raw: float = 0.0

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, value: float, timestamp: float) -> float:
        if self._last_time is None:
            self._last_time = timestamp
            self._last_raw = value
            return self._x_filter.filter(value, 1.0)

        dt = max(timestamp - self._last_time, 1e-4)
        self._last_time = timestamp

        dx = (value - self._last_raw) / dt
        self._last_raw = value

        edx = self._dx_filter.filter(dx, self._alpha(self.d_cutoff, dt))
        cutoff = self.min_cutoff + self.beta * abs(edx)
        return self._x_filter.filter(value, self._alpha(cutoff, dt))

    def reset(self) -> None:
        self._x_filter.reset()
        self._dx_filter.reset()
        self._last_time = None


class PredictionStabilizer:
    """Suppresses bounding-box jitter and label flickering across video frames."""

    def __init__(
        self,
        enabled: bool = True,
        min_cutoff: float = 1.2,
        beta: float = 0.04,
        vote_window: int = 7,
        grace_frames: int = 4,
        dwell_sec: float = 1.1,
        cooldown_sec: float = 1.4,
        min_insert_confidence: float = 0.65,
        vote_agreement_ratio: float = 0.70,
    ) -> None:
        self.enabled = enabled
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.vote_window = max(1, vote_window)
        self.grace_frames = max(0, grace_frames)
        self.dwell_sec = max(0.3, dwell_sec)
        self.cooldown_sec = max(0.3, cooldown_sec)
        self.min_insert_confidence = min(1.0, max(0.0, min_insert_confidence))
        self.vote_agreement_ratio = min(1.0, max(0.0, vote_agreement_ratio))

        self._box_filters = [
            OneEuroFilter(min_cutoff=min_cutoff, beta=beta) for _ in range(4)
        ]
        self._history: deque[tuple[str, float]] = deque(maxlen=self.vote_window)
        self._last_detection: Optional[Detection] = None
        self._missed_streak = 0

        self._dwell_label: str = ""
        self._dwell_started_at: float = 0.0
        self._committed_for_current_sign: bool = False
        self._last_auto_commit_at: float = 0.0
        self._last_auto_commit_label: str = ""

    def reconfigure(
        self,
        enabled: bool,
        min_cutoff: float,
        beta: float,
        vote_window: int,
        grace_frames: int,
        dwell_sec: float,
        cooldown_sec: float,
        min_insert_confidence: float,
        vote_agreement_ratio: float,
    ) -> None:
        self.enabled = enabled
        self.min_cutoff = min_cutoff
        self.beta = beta
        for f in self._box_filters:
            f.min_cutoff = min_cutoff
            f.beta = beta
        if vote_window != self.vote_window:
            self.vote_window = max(1, vote_window)
            self._history = deque(self._history, maxlen=self.vote_window)
        self.grace_frames = max(0, grace_frames)
        self.dwell_sec = max(0.3, dwell_sec)
        self.cooldown_sec = max(0.3, cooldown_sec)
        self.min_insert_confidence = min(1.0, max(0.0, min_insert_confidence))
        self.vote_agreement_ratio = min(1.0, max(0.0, vote_agreement_ratio))

    def reset(self) -> None:
        for f in self._box_filters:
            f.reset()
        self._history.clear()
        self._last_detection = None
        self._missed_streak = 0
        self._dwell_label = ""
        self._dwell_started_at = 0.0
        self._committed_for_current_sign = False

    def update(
        self,
        raw: Optional[Detection],
        now: Optional[float] = None,
    ) -> tuple[Optional[Detection], Optional[str]]:
        """Process a raw per-frame detection.

        Returns:
            (stabilized_detection, auto_commit_letter_or_None)
        """
        ts = now if now is not None else time.perf_counter()

        if raw is None:
            self._missed_streak += 1
            if (
                self.enabled
                and self._last_detection is not None
                and self._missed_streak <= self.grace_frames
            ):
                decayed_conf = max(
                    0.1,
                    self._last_detection.confidence * (0.90 ** self._missed_streak),
                )
                held = Detection(
                    label=self._last_detection.label,
                    confidence=decayed_conf,
                    bbox=self._last_detection.bbox,
                    dwell_progress=self._last_detection.dwell_progress,
                    is_ghost=True,
                )
                return held, None

            self.reset()
            return None, None

        self._missed_streak = 0

        if not self.enabled:
            agreement_ratio = 1.0
            dwell_progress, auto_letter = self._update_dwell(
                raw.label,
                raw.confidence,
                agreement_ratio,
                ts,
            )
            det = Detection(
                label=raw.label,
                confidence=raw.confidence,
                bbox=raw.bbox,
                dwell_progress=dwell_progress,
                agreement_ratio=agreement_ratio,
            )
            self._last_detection = det
            return det, auto_letter

        # 1. Smooth bounding box using One-Euro Filter
        x1, y1, x2, y2 = raw.bbox
        # Reset filters if bounding box jumped drastically (hand re-entered elsewhere)
        if self._last_detection is not None:
            px1, py1, px2, py2 = self._last_detection.bbox
            prev_cx = 0.5 * (px1 + px2)
            prev_cy = 0.5 * (py1 + py2)
            curr_cx = 0.5 * (x1 + x2)
            curr_cy = 0.5 * (y1 + y2)
            box_diag = max(math.hypot(px2 - px1, py2 - py1), 40.0)
            if math.hypot(curr_cx - prev_cx, curr_cy - prev_cy) > box_diag * 1.4:
                for f in self._box_filters:
                    f.reset()

        sx1 = self._box_filters[0].filter(x1, ts)
        sy1 = self._box_filters[1].filter(y1, ts)
        sx2 = self._box_filters[2].filter(x2, ts)
        sy2 = self._box_filters[3].filter(y2, ts)
        smooth_box = (sx1, sy1, max(sx1 + 4.0, sx2), max(sy1 + 4.0, sy2))

        # 2. Temporal confidence-weighted majority voting on letter label
        self._history.append((raw.label, raw.confidence))
        scores: Counter[str] = Counter()
        counts: Counter[str] = Counter()
        for lbl, conf in self._history:
            scores[lbl] += conf
            counts[lbl] += 1

        stable_label, total_score = scores.most_common(1)[0]
        # Apply slight hysteresis so the current label isn't displaced on a tie
        if (
            self._last_detection is not None
            and self._last_detection.label in scores
            and self._last_detection.label != stable_label
        ):
            prev_score = scores[self._last_detection.label]
            if total_score < prev_score * 1.15:
                stable_label = self._last_detection.label

        matching_confs = [c for lbl, c in self._history if lbl == stable_label]
        stable_conf = sum(matching_confs) / max(1, len(matching_confs))
        agreement_ratio = len(matching_confs) / len(self._history)

        dwell_progress, auto_letter = self._update_dwell(
            stable_label,
            stable_conf,
            agreement_ratio,
            ts,
        )

        det = Detection(
            label=stable_label,
            confidence=stable_conf,
            bbox=smooth_box,
            dwell_progress=dwell_progress,
            is_ghost=False,
            agreement_ratio=agreement_ratio,
        )
        self._last_detection = det
        return det, auto_letter

    def _update_dwell(
        self,
        label: str,
        confidence: float,
        agreement_ratio: float,
        ts: float,
    ) -> tuple[float, Optional[str]]:
        if label != self._dwell_label:
            self._dwell_label = label
            self._dwell_started_at = ts
            self._committed_for_current_sign = False
            return 0.0, None

        quality_ok = (
            confidence >= self.min_insert_confidence
            and agreement_ratio >= self.vote_agreement_ratio
        )
        if not quality_ok:
            self._dwell_started_at = ts
            return 0.0, None

        held_for = ts - self._dwell_started_at
        progress = min(1.0, held_for / self.dwell_sec)

        if progress >= 1.0 and not self._committed_for_current_sign:
            since_last = ts - self._last_auto_commit_at
            if since_last >= self.cooldown_sec:
                self._last_auto_commit_at = ts
                self._last_auto_commit_label = label
                self._dwell_started_at = ts
                self._committed_for_current_sign = True
                return 1.0, label
        return progress, None
