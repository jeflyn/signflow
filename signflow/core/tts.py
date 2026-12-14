"""Non-blocking Text-to-Speech (TTS) worker for ASL translation output."""

from __future__ import annotations

import queue
import sys
import threading
import time
from typing import Optional


class TTSWorker:
    """Runs speech synthesis on a dedicated background thread so UI & video never stall."""

    def __init__(self, enabled: bool = True, rate: int = 170, volume: float = 0.9) -> None:
        self.enabled = enabled
        self.rate = rate
        self.volume = volume
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=8)
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        # On Windows, pyttsx3 uses SAPI5 COM objects which need STA initialization per thread.
        com_initialized = False
        try:
            import pythoncom  # type: ignore

            pythoncom.CoInitialize()
            com_initialized = True
        except Exception:
            pass

        engine = None
        use_external_loop = sys.platform == "win32"
        try:
            import pyttsx3

            engine = pyttsx3.init()
            if use_external_loop:
                # Restarting the SAPI5 loop for each word can stop the next
                # utterance early. Prime one loop for the worker's lifetime.
                engine.startLoop(False)
                engine.iterate()
        except Exception:
            engine = None

        while self._running:
            try:
                text = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue

            if text is None:
                break

            if not self.enabled or not text.strip():
                continue

            if engine is not None:
                try:
                    engine.setProperty("rate", self.rate)
                    engine.setProperty("volume", self.volume)
                    engine.say(text)
                    if use_external_loop:
                        while self._running and engine.isBusy():
                            engine.iterate()
                            time.sleep(0.01)
                    else:
                        engine.runAndWait()
                    continue
                except Exception:
                    pass

            # Lightweight fallback via Windows System.Speech if pyttsx3 failed
            self._fallback_sapi(text)

        if engine is not None:
            try:
                if use_external_loop:
                    engine.endLoop()
                else:
                    engine.stop()
            except Exception:
                pass
        if com_initialized:
            try:
                import pythoncom  # type: ignore

                pythoncom.CoUninitialize()
            except Exception:
                pass

    @staticmethod
    def _fallback_sapi(text: str) -> None:
        try:
            import subprocess

            safe = text.replace("'", " ")
            cmd = (
                "Add-Type -AssemblyName System.Speech; "
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                f"$s.Speak('{safe}')"
            )
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", cmd],
                capture_output=True,
                timeout=8,
                check=False,
            )
        except Exception:
            pass

    def speak(self, text: str, interrupt_pending: bool = True) -> None:
        if not self.enabled or not text.strip():
            return
        if not self._running:
            self.start()
        if interrupt_pending:
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        try:
            self._queue.put_nowait(text.strip())
        except queue.Full:
            pass

    def stop(self) -> None:
        self._running = False
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
