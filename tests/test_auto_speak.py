"""Auto-speak regression tests. No webcam, audio output or saved settings needed."""

import os
import unittest
from threading import Event
from unittest.mock import Mock, call, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QMessageBox

from signflow.config import AppConfig
from signflow.core.tts import TTSWorker
from signflow.ui.main_window import SignFlowWindow


class TestAutoSpeak(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_live_toggle_and_settings_stay_in_sync(self):
        cfg = AppConfig(auto_speak_words=True)
        with (
            patch.object(AppConfig, "load", return_value=cfg),
            patch.object(AppConfig, "save"),
            patch.object(QMessageBox, "information"),
            patch.object(SignFlowWindow, "_init_vision_engine"),
            patch.object(TTSWorker, "start"),
            patch.object(TTSWorker, "speak") as speak,
        ):
            window = SignFlowWindow()
            self.addCleanup(window.close)
            button = window.viewport.auto_speak_btn
            page = window.settings_page
            button.click()
            self.assertFalse(page.auto_speak_chk.isChecked())
            page._apply()
            self.assertFalse(button.isChecked())
            window._append_letter("A")
            window.space_btn.click()
            speak.assert_not_called()

            button.click()
            self.assertTrue(page.auto_speak_chk.isChecked())
            page._apply()
            self.assertTrue(button.isChecked())
            for letter in "CAT":
                window._append_letter(letter)
            speak.assert_not_called()
            window.space_btn.click()
            window.space_btn.click()
            speak.assert_called_once_with("CAT", interrupt_pending=False)

            page.auto_speak_chk.setChecked(False)
            page._apply()
            self.assertFalse(button.isChecked())
            window.speak_btn.click()
            speak.assert_called_with("A CAT ", interrupt_pending=True)

    def test_windows_reuses_one_loop_and_preserves_queued_words(self):
        engine = Mock()
        # Prime the loop, then process one busy iteration per word.
        engine.isBusy.side_effect = [True, False] * 4
        finished = Event()
        engine.iterate.side_effect = lambda: (
            finished.set() if engine.say.call_count == 4 else None
        )
        worker = TTSWorker()
        words = ["HELLO", "WORLD", "GOOD", "MORNING"]
        with (
            patch("pyttsx3.init", return_value=engine),
            patch("signflow.core.tts.sys") as platform,
            patch.object(worker, "_fallback_sapi") as fallback,
        ):
            platform.platform = "win32"
            try:
                for word in words:
                    worker.speak(word, interrupt_pending=False)
                self.assertTrue(finished.wait(timeout=5))
            finally:
                worker.stop()
            engine.startLoop.assert_called_once_with(False)
            engine.endLoop.assert_called_once_with()
            engine.runAndWait.assert_not_called()
            self.assertEqual(engine.say.call_args_list, [call(w) for w in words])
            self.assertEqual(engine.iterate.call_count, 5)
            fallback.assert_not_called()


if __name__ == "__main__":
    unittest.main()
