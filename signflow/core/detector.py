"""YOLOv8 / YOLO11 / ONNX vision engine and stabilized frame overlay renderer."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from signflow.config import ASL_LETTERS, MODELS_DIR
from signflow.core.stabilizer import Detection


@dataclass
class EngineInfo:
    key: str
    display_name: str
    short_label: str
    device: str
    model_path: Optional[Path] = None
    description: str = ""


def discover_local_models() -> dict[str, Path]:
    """Scan models/ directory for trained ASL weights (.pt or .onnx)."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    found: dict[str, Path] = {}
    for ext in ("*.pt", "*.onnx"):
        for p in sorted(MODELS_DIR.glob(ext)):
            found[p.name] = p
    return found


class VisionDetector:
    """Wraps Ultralytics YOLO (.pt / .onnx) ASL alphabet inference."""

    def __init__(self) -> None:
        self._model = None
        self._device: str = "cpu"
        self._use_half: bool = False
        self._engine_key: str = ""
        self._class_names: dict[int, str] = {}
        self._load_error: str = ""
        self._model_path: Optional[Path] = None

        # Pre-check CUDA availability lazily when loading torch
        self._cuda_available: Optional[bool] = None
        self._gpu_name: str = ""

    @property
    def engine_key(self) -> str:
        return self._engine_key

    @property
    def is_ready(self) -> bool:
        return self._model is not None

    @property
    def device_label(self) -> str:
        if self._model is None:
            return "No model loaded"
        if self._device.startswith("cuda") and self._gpu_name:
            return f"CUDA ({self._gpu_name})"
        if self._model_path and self._model_path.suffix.lower() == ".onnx":
            return "ONNX · CPU"
        return self._device.upper()

    @property
    def load_error(self) -> str:
        return self._load_error

    @property
    def model_path(self) -> Optional[Path]:
        return self._model_path

    def check_hardware(self) -> tuple[bool, str]:
        if self._cuda_available is None:
            try:
                import torch

                self._cuda_available = bool(torch.cuda.is_available())
                if self._cuda_available:
                    self._gpu_name = torch.cuda.get_device_name(0)
            except Exception:
                self._cuda_available = False
                self._gpu_name = ""
        return self._cuda_available, self._gpu_name

    def available_engines(self) -> list[EngineInfo]:
        """Build list of selectable engines for the top-right Vision engine menu."""
        cuda_ok, gpu_name = self.check_hardware()
        dev_str = f"CUDA · {gpu_name}" if cuda_ok else "CPU"
        local_models = discover_local_models()
        engines: list[EngineInfo] = []

        preferred_pt = self._pick_preferred_pt(local_models)

        if preferred_pt is not None:
            engines.append(
                EngineInfo(
                    key=f"pt:{preferred_pt.name}",
                    display_name=f"PyTorch ({preferred_pt.stem})",
                    short_label=preferred_pt.stem,
                    device=dev_str,
                    model_path=preferred_pt,
                    description=f"Trained PyTorch weights on {dev_str}",
                )
            )

        # Include any additional .pt or .onnx weights discovered in models/
        for fname, path in local_models.items():
            if preferred_pt is not None and path == preferred_pt:
                continue
            kind = "onnx" if path.suffix.lower() == ".onnx" else "pt"
            label_prefix = "ONNX" if kind == "onnx" else "PyTorch"
            engines.append(
                EngineInfo(
                    key=f"{kind}:{fname}",
                    display_name=f"{label_prefix} ({path.stem})",
                    short_label=path.stem,
                    device=dev_str if kind == "pt" else "ONNX Runtime",
                    model_path=path,
                    description=f"Local model file: {fname}",
                )
            )

        return engines

    @staticmethod
    def _pick_preferred_pt(local_models: dict[str, Path]) -> Optional[Path]:
        priority = [
            "asl_yolov8n.pt",
            "asl_yolov8s.pt",
            "asl_yolo11n.pt",
            "asl_yolo11s.pt",
            "best.pt",
        ]
        for name in priority:
            if name in local_models:
                return local_models[name]
        for path in local_models.values():
            if path.suffix.lower() == ".pt":
                return path
        return None

    @staticmethod
    def _pick_preferred_onnx(local_models: dict[str, Path]) -> Optional[Path]:
        for path in local_models.values():
            if path.suffix.lower() == ".onnx":
                return path
        return None

    def load_engine(self, engine_key: str, custom_path: str = "", use_half: bool = True) -> bool:
        """Load the requested vision engine ('auto', 'pt:<file>', 'onnx:<file>', 'custom')."""
        self._load_error = ""
        local_models = discover_local_models()

        if engine_key in ("auto", "demo", ""):
            pt = self._pick_preferred_pt(local_models)
            onnx_p = self._pick_preferred_onnx(local_models)
            if pt is not None:
                # Prefer a CPU export only when it belongs to the preferred model.
                paired = local_models.get(pt.with_suffix(".onnx").name)
                if paired and not self.check_hardware()[0]:
                    if self._load_file(paired, f"onnx:{paired.name}", use_half):
                        return True
                    # The original checkpoint remains usable if ONNX fails to load.
                engine_key = f"pt:{pt.name}"
            elif onnx_p is not None:
                engine_key = f"onnx:{onnx_p.name}"
            else:
                self._load_error = (
                    "No trained ASL weights found in models/. "
                    "Download weights from Performance or train with train_asl.py."
                )
                return False

        target_path: Optional[Path] = None
        if engine_key == "custom" and custom_path:
            target_path = Path(custom_path)
        elif ":" in engine_key:
            _, fname = engine_key.split(":", 1)
            target_path = local_models.get(fname) or (MODELS_DIR / fname)
        elif custom_path:
            target_path = Path(custom_path)

        if target_path is None or not target_path.exists():
            self._load_error = f"Model file not found: {target_path}"
            return False

        return self._load_file(target_path, engine_key, use_half)

    def _load_file(self, target_path: Path, engine_key: str, use_half: bool) -> bool:
        try:
            from ultralytics import YOLO

            cuda_ok, _ = self.check_hardware()
            device = "cuda:0" if (cuda_ok and target_path.suffix.lower() == ".pt") else "cpu"
            half = bool(use_half and device.startswith("cuda"))

            model = YOLO(str(target_path), task="detect")
            # Warm up the default 4:3 camera path before starting the worker.
            if target_path.suffix.lower() == ".pt":
                model.to(device)

            dummy = np.zeros((480, 640, 3), dtype=np.uint8)
            model.predict(
                dummy,
                imgsz=320,
                conf=0.5,
                verbose=False,
                device=device,
                quantize="fp16" if half else None,
            )

            class_names = {
                int(k): self._normalize_label(str(v))
                for k, v in (model.names or {}).items()
            }
            self._model = model
            self._device = device
            self._use_half = half
            self._model_path = target_path
            self._class_names = class_names
            self._engine_key = engine_key
            self._load_error = ""
            return True
        except Exception as exc:
            self._load_error = f"Failed to load {target_path.name}: {exc}"
            return False

    @staticmethod
    def _normalize_label(raw_label: str) -> str:
        clean = raw_label.strip().upper()
        if len(clean) == 1 and clean.isalpha():
            return clean
        for token in clean.replace("-", "_").split("_"):
            if len(token) == 1 and token.isalpha():
                return token
        return clean[:3] if clean else "?"

    def predict(
        self,
        frame_bgr: np.ndarray,
        imgsz: int = 320,
        conf: float = 0.45,
        iou: float = 0.45,
    ) -> tuple[Optional[Detection], float]:
        """Run inference on a single BGR frame. Returns (top_detection, inference_ms)."""
        t0 = time.perf_counter()

        if self._model is None:
            return None, (time.perf_counter() - t0) * 1000.0

        results = self._model.predict(
            frame_bgr,
            imgsz=imgsz,
            conf=conf,
            iou=iou,
            max_det=2,
            verbose=False,
            device=self._device,
            quantize="fp16" if self._use_half else None,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return None, elapsed_ms

        boxes = results[0].boxes
        confs = boxes.conf.detach().cpu().numpy()
        best_idx = int(np.argmax(confs))
        best_conf = float(confs[best_idx])
        cls_id = int(boxes.cls[best_idx].item())
        xyxy = boxes.xyxy[best_idx].detach().cpu().numpy()
        label = self._class_names.get(cls_id, ASL_LETTERS[cls_id % len(ASL_LETTERS)])

        return (
            Detection(
                label=label,
                confidence=best_conf,
                bbox=(float(xyxy[0]), float(xyxy[1]), float(xyxy[2]), float(xyxy[3])),
            ),
            elapsed_ms,
        )


def draw_detection_overlay(
    frame_bgr: np.ndarray,
    detection: Optional[Detection],
    auto_add_enabled: bool = False,
) -> np.ndarray:
    """Draw stabilized, anti-aliased SignFlow bounding box and letter badge onto frame."""
    if detection is None:
        return frame_bgr

    annotated = frame_bgr.copy()
    h, w = annotated.shape[:2]
    x1, y1, x2, y2 = detection.bbox
    ix1 = max(2, min(w - 4, int(round(x1))))
    iy1 = max(2, min(h - 4, int(round(y1))))
    ix2 = max(ix1 + 4, min(w - 2, int(round(x2))))
    iy2 = max(iy1 + 4, min(h - 2, int(round(y2))))

    # Colors in BGR
    primary = (40, 175, 245) if detection.is_ghost else (110, 165, 16)

    # Subtle translucent fill inside bounding box
    region = annotated[iy1:iy2 + 1, ix1:ix2 + 1]
    original = frame_bgr[iy1:iy2 + 1, ix1:ix2 + 1]
    cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), primary, thickness=-1)
    cv2.addWeighted(region, 0.08, original, 0.92, 0, region)

    # Crisp thin main border
    cv2.rectangle(annotated, (ix1, iy1), (ix2, iy2), primary, thickness=2, lineType=cv2.LINE_AA)

    # Modern corner brackets for visual stability
    corner_len = max(14, min(28, int(min(ix2 - ix1, iy2 - iy1) * 0.22)))
    t = 4
    cv2.line(annotated, (ix1, iy1), (ix1 + corner_len, iy1), primary, t, cv2.LINE_AA)
    cv2.line(annotated, (ix1, iy1), (ix1, iy1 + corner_len), primary, t, cv2.LINE_AA)
    cv2.line(annotated, (ix2, iy1), (ix2 - corner_len, iy1), primary, t, cv2.LINE_AA)
    cv2.line(annotated, (ix2, iy1), (ix2, iy1 + corner_len), primary, t, cv2.LINE_AA)
    cv2.line(annotated, (ix1, iy2), (ix1 + corner_len, iy2), primary, t, cv2.LINE_AA)
    cv2.line(annotated, (ix1, iy2), (ix1, iy2 - corner_len), primary, t, cv2.LINE_AA)
    cv2.line(annotated, (ix2, iy2), (ix2 - corner_len, iy2), primary, t, cv2.LINE_AA)
    cv2.line(annotated, (ix2, iy2), (ix2, iy2 - corner_len), primary, t, cv2.LINE_AA)

    # Label pill above bounding box
    conf_pct = int(round(detection.confidence * 100))
    tag = f"{detection.label}  {conf_pct}%"

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.68
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(tag, font, font_scale, thickness)
    pill_w = tw + 22
    pill_h = th + baseline + 14
    pill_x1 = ix1
    pill_y2 = max(pill_h + 4, iy1 - 6)
    pill_y1 = pill_y2 - pill_h
    pill_x2 = min(w - 4, pill_x1 + pill_w)

    cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x2, pill_y2), primary, thickness=-1)
    cv2.putText(
        annotated,
        tag,
        (pill_x1 + 11, pill_y2 - baseline - 6),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )

    # Dwell auto-add progress bar along bottom edge of bounding box
    if auto_add_enabled and detection.dwell_progress > 0.02:
        bar_w = int((ix2 - ix1) * min(1.0, detection.dwell_progress))
        cv2.rectangle(
            annotated,
            (ix1, max(0, iy2 - 5)),
            (ix1 + bar_w, iy2),
            (255, 255, 255),
            thickness=-1,
        )

    return annotated
