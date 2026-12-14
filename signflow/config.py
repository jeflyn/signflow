"""Configuration, constants, and ASL alphabet metadata for SignFlow."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DATA_DIR = PROJECT_ROOT / "data"
SETTINGS_FILE = DATA_DIR / "settings.json"
HISTORY_FILE = DATA_DIR / "session_history.json"

# Standard ASL static alphabet (A-Z; note J and Z involve motion in full ASL,
# though many datasets include static keyframes for all 26 letters).
ASL_LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]

ASL_SIGN_HINTS: dict[str, str] = {
    "A": "Closed fist with thumb resting upright along the side of the index finger.",
    "B": "Four fingers straight up together; thumb folded across the palm.",
    "C": "Curved hand forming the shape of the letter C, fingers together.",
    "D": "Index finger pointing straight up; thumb touches middle, ring, and pinky tips.",
    "E": "All four fingertips curled down onto the folded thumb.",
    "F": "Thumb and index fingertips touch in a circle; other three fingers raised.",
    "G": "Index finger and thumb extended horizontally parallel, pointing sideways.",
    "H": "Index and middle fingers extended together horizontally; thumb tucked.",
    "I": "Pinky finger pointing straight up; other fingers curled into palm.",
    "J": "Start with 'I' (pinky up) and trace a J curve downward in the air.",
    "K": "Index and middle fingers raised in a V; thumb wedged between them.",
    "L": "Index finger straight up and thumb extended outward at 90 degrees.",
    "M": "Thumb tucked under the first three fingers (index, middle, ring).",
    "N": "Thumb tucked under the first two fingers (index and middle).",
    "O": "All fingertips curve inward to meet the thumb tip in an O shape.",
    "P": "Like 'K' rotated downward, middle finger pointing down.",
    "Q": "Like 'G' rotated downward, index and thumb pointing down.",
    "R": "Index and middle fingers crossed upright; other fingers curled.",
    "S": "Closed fist with thumb wrapped firmly across the front of the fingers.",
    "T": "Closed fist with thumb tucked between the index and middle fingers.",
    "U": "Index and middle fingers extended straight up and pressed together.",
    "V": "Index and middle fingers extended straight up in a V shape.",
    "W": "Index, middle, and ring fingers extended up and spread apart.",
    "X": "Index finger bent like a hook; other fingers curled into a fist.",
    "Y": "Thumb and pinky extended outward; middle three fingers folded.",
    "Z": "Index finger extended; trace a Z shape in the air.",
}


@dataclass
class AppConfig:
    """User-configurable pipeline, model, smoothing, and TTS settings."""

    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    target_fps: int = 30
    mirror_feed: bool = True

    # Letter insertion quality gates
    min_insert_confidence: float = 0.65
    vote_agreement_ratio: float = 0.70

    # Vision engine selection: "auto", "yolov8n", "yolov8s", "onnx", "custom", "demo"
    vision_engine: str = "auto"
    custom_model_path: str = ""
    imgsz: int = 320
    conf_threshold: float = 0.45
    iou_threshold: float = 0.45
    use_half: bool = True

    # Flicker suppression & temporal stabilization
    smoothing_enabled: bool = True
    one_euro_min_cutoff: float = 1.2
    one_euro_beta: float = 0.04
    vote_window: int = 7
    hold_grace_frames: int = 4

    # Auto-add & Text-to-Speech
    auto_add_enabled: bool = False
    auto_add_dwell_sec: float = 1.1
    auto_add_cooldown_sec: float = 1.4
    tts_enabled: bool = True
    auto_speak_words: bool = False
    tts_rate: int = 170
    tts_volume: float = 0.9

    def save(self, path: Path = SETTINGS_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "AppConfig":
        if not path.exists():
            cfg = cls()
            cfg.save(path)
            return cfg
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            valid_fields = {f for f in cls.__dataclass_fields__}
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            return cls(**filtered)
        except Exception:
            return cls()
