"""Verification tests for SignFlow stabilization, detector, overlay, TTS, storage, and UI."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from string import ascii_uppercase
from unittest.mock import patch

import numpy as np

from signflow.config import ASL_SIGN_HINTS, AppConfig, MODELS_DIR
from signflow.core.detector import VisionDetector, draw_detection_overlay
from signflow.core.stabilizer import Detection, PredictionStabilizer
from signflow.core.storage import SessionStore
from signflow.core.tts import TTSWorker


def test_stabilizer_suppresses_jitter_and_flicker() -> None:
    stab = PredictionStabilizer(
        enabled=True,
        min_cutoff=1.0,
        beta=0.02,
        vote_window=5,
        grace_frames=3,
        dwell_sec=0.5,
        cooldown_sec=0.5,
    )

    rng = np.random.default_rng(42)
    raw_xs = []
    smooth_xs = []
    t = 0.0
    for _ in range(8):
        t += 0.033
        jx = float(rng.normal(0, 8.0))
        jy = float(rng.normal(0, 8.0))
        raw_box = (100.0 + jx, 100.0 + jy, 220.0 + jx, 240.0 + jy)
        raw_xs.append(raw_box[0])
        det, _ = stab.update(Detection(label="A", confidence=0.92, bbox=raw_box), now=t)
        assert det is not None
        smooth_xs.append(det.bbox[0])

    assert np.std(smooth_xs[2:]) < np.std(raw_xs[2:])

    t += 0.033
    det, _ = stab.update(
        Detection(label="B", confidence=0.70, bbox=(102.0, 101.0, 222.0, 241.0)),
        now=t,
    )
    assert det is not None
    assert det.label == "A"

    t += 0.033
    held, _ = stab.update(None, now=t)
    assert held is not None
    assert held.is_ghost is True
    assert held.label == "A"


def test_detector_and_overlay() -> None:
    det = VisionDetector()
    ok = det.load_engine("auto")
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res, ms = det.predict(frame, imgsz=416, conf=0.4)
    assert ms >= 0.0
    if (MODELS_DIR / "asl_yolov8s.pt").exists():
        assert ok is True
        assert det.is_ready is True

    sample_det = res or Detection(label="H", confidence=0.95, bbox=(140.0, 100.0, 340.0, 360.0), dwell_progress=0.6)
    annotated = draw_detection_overlay(frame, sample_det, auto_add_enabled=True)
    assert annotated.shape == frame.shape
    assert annotated.sum() > 0


def test_session_store_and_config_roundtrip(tmp_path: Path) -> None:
    store = SessionStore(path=tmp_path / "hist.json")
    store.add_session("HELLO", 4.2, 28.5, 11.2, 91.0, "asl_yolov8s")
    loaded_hist = SessionStore(path=tmp_path / "hist.json").list_sessions()
    assert len(loaded_hist) == 1
    assert loaded_hist[0].transcript == "HELLO"
    assert loaded_hist[0].letter_count == 5

    cfg = AppConfig(camera_index=1, imgsz=416, auto_add_enabled=True)
    p = tmp_path / "settings.json"
    cfg.save(p)
    loaded_cfg = AppConfig.load(p)
    assert loaded_cfg.camera_index == 1
    assert loaded_cfg.imgsz == 416
    assert loaded_cfg.auto_add_enabled is True


def test_tts_worker_lifecycle() -> None:
    tts = TTSWorker(enabled=False)
    tts.start()
    tts.speak("Hello")
    tts.stop()


def test_illustrated_signing_guide() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from signflow.ui.widgets import signing_guide_panel as guide

    app = QApplication.instance() or QApplication([])
    panel = guide.SigningGuidePanel()
    panel.show()
    panel.toggle_btn.click()
    panel.open_large_reference()
    try:
        assert not panel._large_dialog.isModal()
        for letter in ascii_uppercase:
            panel.letter_buttons[letter].click()
            app.processEvents()
            for view in (panel.illustration, panel._large_illustration):
                assert view.image.isVisible()
                assert view.image.renderer().isValid()
                assert view.image.accessibleDescription() == ASL_SIGN_HINTS[letter]
            assert panel._large_letter.text() == panel.letter_label.text() == letter
            assert panel._large_description.text() == panel.description_label.text() == ASL_SIGN_HINTS[letter]
            assert panel._large_motion.isVisible() == (letter in "JZ")

        with tempfile.TemporaryDirectory() as empty, patch.object(guide, "ASL_IMAGE_DIR", Path(empty)):
            panel.letter_buttons["B"].click()
            assert panel.illustration.unavailable.isVisible()
            assert panel._large_illustration.unavailable.isVisible()
            assert panel._large_description.text() == ASL_SIGN_HINTS["B"]
        panel.letter_buttons["C"].click()
        assert panel.illustration.image.isVisible()
        assert panel._large_illustration.image.isVisible()
    finally:
        panel._large_dialog.close()
        panel.close()


def test_ui_pages_offscreen() -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    from PySide6.QtWidgets import QApplication
    from signflow.ui.main_window import SignFlowWindow
    from signflow.ui.widgets.signing_guide import SigningGuideDialog

    app = QApplication.instance() or QApplication([])
    win = SignFlowWindow()
    win.show()
    for page_key in ("live", "history", "performance", "settings"):
        win.sidebar.set_active_page(page_key, emit=True)
        app.processEvents()
    dlg = SigningGuideDialog(win)
    dlg.show()
    app.processEvents()
    dlg.close()
    win.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_stabilizer_suppresses_jitter_and_flicker()
        test_detector_and_overlay()
        test_session_store_and_config_roundtrip(tmp)
        test_tts_worker_lifecycle()
        test_illustrated_signing_guide()
        test_ui_pages_offscreen()
    print("All SignFlow tests passed!")
