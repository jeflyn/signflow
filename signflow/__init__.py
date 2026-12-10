"""SignFlow — Real-Time Sign Language Alphabet Translator."""

from __future__ import annotations

import os
from pathlib import Path

__version__ = "1.0.0"
__app_name__ = "SignFlow"

# Keep Ultralytics settings and caches self-contained inside the project data folder
_YOLO_CFG_DIR = Path(__file__).resolve().parent.parent / "data" / "ultralytics"
_YOLO_CFG_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_YOLO_CFG_DIR))
