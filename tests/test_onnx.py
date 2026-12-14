"""CPU model selection, conversion parity and live performance measurements."""

import ast
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from signflow.config import AppConfig, MODELS_DIR
from signflow.core.detector import VisionDetector
from signflow.core.pipeline import SessionStats, TranslationPipeline
from signflow.core.stabilizer import Detection


class TestOnnx(unittest.TestCase):
    def test_auto_fallback_and_explicit_selection(self):
        model = VisionDetector()
        pt = Path("asl_yolov8s.pt")
        onnx = pt.with_suffix(".onnx")
        models = {path.name: path for path in (pt, onnx)}
        with (
            patch("signflow.core.detector.discover_local_models", return_value=models),
            patch.object(model, "check_hardware", return_value=(False, "")) as hardware,
            patch.object(model, "_load_file", side_effect=lambda path, *_: path == pt) as load,
            patch.object(Path, "exists", return_value=True),
        ):
            self.assertTrue(model.load_engine("auto"))
            self.assertEqual([c.args[0] for c in load.call_args_list], [onnx, pt])
            load.reset_mock()
            self.assertTrue(model.load_engine("pt:asl_yolov8s.pt"))
            load.assert_called_once_with(pt, "pt:asl_yolov8s.pt", True)
            load.reset_mock()
            hardware.return_value = (True, "GPU")
            self.assertTrue(model.load_engine("auto"))
            load.assert_called_once_with(pt, "pt:asl_yolov8s.pt", True)

    def test_export_matches_original(self):
        import torch
        import onnxruntime as ort
        from ultralytics import YOLO

        pt = YOLO(str(MODELS_DIR / "asl_yolov8s.pt"), task="detect")
        onnx = ort.InferenceSession(
            str(MODELS_DIR / "asl_yolov8s.onnx"), providers=["CPUExecutionProvider"]
        )
        self.assertEqual(ast.literal_eval(onnx.get_modelmeta().custom_metadata_map["names"]), pt.names)
        pt.model.eval()
        rng = np.random.default_rng(42)
        for height, width in ((256, 320), (192, 256)):
            x = rng.random((1, 3, height, width), dtype=np.float32)
            with torch.inference_mode():
                expected = pt.model(torch.from_numpy(x))[0].numpy()
            actual = onnx.run(None, {onnx.get_inputs()[0].name: x})[0]
            np.testing.assert_allclose(actual[:, :4], expected[:, :4], atol=0.01, rtol=1e-4)
            np.testing.assert_allclose(actual[:, 4:], expected[:, 4:], atol=1e-5, rtol=1e-4)

    def test_save_after_model_switch_uses_the_finished_run(self):
        from signflow.ui.main_window import SignFlowWindow

        detector = Mock(device_label="CPU")
        pipeline = TranslationPipeline(AppConfig(), detector)
        window = Mock(pipeline=pipeline, detector=detector)
        window._transcript_text.return_value = "YES"
        frame = np.zeros((48, 64, 3), dtype=np.uint8)
        pipeline.frame_ready.connect(lambda packet: pipeline.stop_pipeline())
        with patch("signflow.core.pipeline.WebcamStream") as webcam:
            stream = webcam.return_value
            stream.capture_fps = 30.0
            for active, selected, latency in (
                ("model.onnx", "model.pt", 25.0),
                ("model.pt", "model.onnx", 90.0),
            ):
                detector.model_path = Path(active)
                detector.predict.return_value = (None, latency)
                stream.read_latest.side_effect = [(1, frame, 0.0)]
                pipeline.run()
                detector.model_path = Path(selected)
                SignFlowWindow._save_current_session(window, silent=True)
                saved = window.store.add_session.call_args.kwargs
                self.assertEqual(saved["engine_name"], active)
                self.assertEqual(saved["avg_latency_ms"], latency)

    def test_session_includes_early_frames_and_stalls(self):
        stats = SessionStats(started=10)
        hand = Detection("A", 0.9, (0, 0, 70, 80))
        for i in range(150):
            stats.record(10 + i / 30, 1 if i == 10 else 0, 50 if i < 30 else 25, hand)
        self.assertEqual(stats.min_fps, 30)
        stats.record(17.2, 60, 30, None)
        stats.stop(18)
        duration, fps, latency, confidence = stats.summary()
        self.assertEqual(stats.min_fps, 0)
        self.assertEqual(stats.skipped, 61)
        self.assertEqual(duration, 8)
        self.assertAlmostEqual(fps, 151 / 8)
        self.assertAlmostEqual(latency, 30)
        self.assertAlmostEqual(confidence, 90)


if __name__ == "__main__":
    unittest.main()
