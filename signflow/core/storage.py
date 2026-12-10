"""Session history & performance benchmark persistence."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import List

from signflow.config import HISTORY_FILE


@dataclass
class SessionRecord:
    id: str
    timestamp: str
    transcript: str
    letter_count: int
    duration_sec: float
    avg_fps: float
    avg_latency_ms: float
    avg_confidence: float
    engine_name: str


class SessionStore:
    """JSON-backed persistence for translation sessions and performance metrics."""

    def __init__(self, path: Path = HISTORY_FILE) -> None:
        self.path = path
        self._sessions: List[SessionRecord] = []
        self.load()

    def load(self) -> List[SessionRecord]:
        if not self.path.exists():
            self._sessions = []
            return self._sessions
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._sessions = [SessionRecord(**item) for item in raw]
        except Exception:
            self._sessions = []
        return self._sessions

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(s) for s in self._sessions]
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def add_session(
        self,
        transcript: str,
        duration_sec: float,
        avg_fps: float,
        avg_latency_ms: float,
        avg_confidence: float,
        engine_name: str,
    ) -> SessionRecord:
        record = SessionRecord(
            id=uuid.uuid4().hex[:8],
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            transcript=transcript,
            letter_count=len(transcript.replace(" ", "")),
            duration_sec=round(duration_sec, 1),
            avg_fps=round(avg_fps, 1),
            avg_latency_ms=round(avg_latency_ms, 1),
            avg_confidence=round(avg_confidence, 1),
            engine_name=engine_name,
        )
        self._sessions.insert(0, record)
        self._sessions = self._sessions[:100]
        self.save()
        return record

    def list_sessions(self) -> List[SessionRecord]:
        return list(self._sessions)

    def delete_session(self, session_id: str) -> None:
        self._sessions = [s for s in self._sessions if s.id != session_id]
        self.save()

    def clear_all(self) -> None:
        self._sessions = []
        self.save()
