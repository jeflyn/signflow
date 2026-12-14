"""YOLOv8 ASL alphabet fine-tuning, ONNX export, and pretrained weight fetcher.

Usage (CLI):
    python -m signflow.training.train_asl --data data/asl_yolo/data.yaml --epochs 35 --imgsz 416
    python -m signflow.training.train_asl --download-pretrained
    python -m signflow.training.train_asl --export-onnx models/asl_yolov8s.pt --imgsz 320
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path
from typing import Callable, Optional

from signflow.config import DATA_DIR, MODELS_DIR


def download_pretrained_asl_model(
    target_dir: Path = MODELS_DIR,
    variant: str = "yolov8s",
    progress_cb: Optional[Callable[[str], None]] = None,
) -> Path:
    """Download an open-source pre-trained ASL YOLO model from Hugging Face Hub.

    Repos:
      - atalaydenknalbant/asl-yolo-models (yolo11s.pt / yolo11n.pt)
      - ajdanoff/asl-gesture-yolo11n-mp (best.pt)
    """
    import os
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from huggingface_hub import hf_hub_download, list_repo_files

    target_dir.mkdir(parents=True, exist_ok=True)
    log = progress_cb or print

    if variant == "ajdanoff":
        repo_id = "ajdanoff/asl-gesture-yolo11n-mp"
        log(f"Checking files in Hugging Face repo {repo_id}...")
        files = list_repo_files(repo_id)
        pt_files = [f for f in files if f.endswith(".pt")]
        if not pt_files:
            raise FileNotFoundError(f"No .pt weights found in {repo_id}")
        filename = "best.pt" if "best.pt" in pt_files else pt_files[0]
        local_name = "asl_yolo11n_mp.pt"
    else:
        repo_id = "atalaydenknalbant/asl-yolo-models"
        log(f"Checking files in Hugging Face repo {repo_id}...")
        files = list_repo_files(repo_id)
        pt_files = [f for f in files if f.endswith(".pt")]
        if not pt_files:
            raise FileNotFoundError(f"No .pt weights found in {repo_id}")
        preferred = f"{variant}.pt"
        filename = preferred if preferred in pt_files else pt_files[0]
        local_name = f"asl_{Path(filename).name}"

    log(f"Downloading {filename} from {repo_id}...")
    cached = Path(hf_hub_download(repo_id=repo_id, filename=filename))
    dest = target_dir / local_name
    shutil.copy2(cached, dest)
    log(f"Saved ASL model weights to {dest}")
    return dest


def export_onnx_model(weights: Path, imgsz: int = 320) -> Path:
    """Export FP32 weights for all input sizes supported by the camera settings."""
    import onnxruntime as ort
    from ultralytics import YOLO

    if weights.suffix.lower() != ".pt" or not weights.is_file():
        raise ValueError(f"Expected an existing PyTorch .pt file: {weights}")
    target = weights.with_suffix(".onnx")
    # Validate the export before replacing any existing, working model.
    with tempfile.TemporaryDirectory(dir=weights.parent) as folder:
        source = Path(folder) / weights.name
        shutil.copyfile(weights, source)
        exported = Path(YOLO(str(source), task="detect").export(
            format="onnx", imgsz=imgsz, device="cpu", dynamic=True,
            simplify=False, opset=17,
        ))
        session = ort.InferenceSession(str(exported), providers=["CPUExecutionProvider"])
        if "names" not in session.get_modelmeta().custom_metadata_map:
            raise ValueError("The exported model has no letter labels.")
        del session
        exported.replace(target)
    return target


def train_yolov8_asl(
    data_yaml: Path,
    base_model: str = "yolov8n.pt",
    epochs: int = 35,
    imgsz: int = 416,
    batch: int = 16,
    export_onnx: bool = True,
    output_name: str = "asl_yolov8n",
) -> Path:
    """Fine-tune a pre-trained YOLOv8 model on an ASL alphabet YOLO dataset.

    Key ASL-specific choices:
      - fliplr=0.0: disabled horizontal flipping so asymmetrical signs and hand
        chirality remain consistent.
      - imgsz=416: optimal balance between finger detail and >=15 FPS real-time speed.
      - amp=True: automatic mixed precision on CUDA GPUs.
    """
    import torch
    from ultralytics import YOLO

    if not data_yaml.exists():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml}")

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(base_model)

    results = model.train(
        data=str(data_yaml.resolve()),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        amp=torch.cuda.is_available(),
        project=str((DATA_DIR / "runs").resolve()),
        name=output_name,
        exist_ok=True,
        # ASL-tuned augmentations
        fliplr=0.0,
        flipud=0.0,
        degrees=12.0,
        translate=0.1,
        scale=0.30,
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.35,
        mosaic=0.4,
        patience=10,
        workers=2,
    )

    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    if not best_pt.exists():
        raise FileNotFoundError(f"Training completed but {best_pt} was not produced.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final_pt = MODELS_DIR / f"{output_name}.pt"
    shutil.copy2(best_pt, final_pt)
    print(f"Saved fine-tuned weights to {final_pt}")

    if export_onnx:
        final_onnx = export_onnx_model(final_pt, imgsz)
        print(f"Exported ONNX model to {final_onnx}")

    return final_pt


def benchmark_model(weights_path: Path, imgsz: int = 320, runs: int = 60) -> dict[str, float]:
    """Time synthetic frames using the same inference backend as the live camera."""
    import time
    import numpy as np
    from signflow.core.detector import VisionDetector

    detector = VisionDetector()
    if not detector.load_engine("custom", str(weights_path)):
        raise RuntimeError(detector.load_error)
    dummy = np.random.default_rng(42).integers(0, 256, (480, 640, 3), dtype=np.uint8)

    # Warm-up
    for _ in range(5):
        detector.predict(dummy, imgsz=imgsz)

    t0 = time.perf_counter()
    for _ in range(runs):
        detector.predict(dummy, imgsz=imgsz)
    elapsed = time.perf_counter() - t0
    avg_ms = (elapsed / runs) * 1000.0
    fps = runs / max(elapsed, 1e-6)
    return {"avg_ms": round(avg_ms, 2), "fps": round(fps, 1), "imgsz": float(imgsz)}


def main() -> None:
    parser = argparse.ArgumentParser(description="SignFlow YOLOv8 ASL Training & Setup")
    parser.add_argument("--data", type=Path, default=DATA_DIR / "asl_yolo" / "data.yaml")
    parser.add_argument("--model", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--name", type=str, default="asl_yolov8n")
    parser.add_argument("--no-onnx", action="store_true")
    parser.add_argument(
        "--download-pretrained",
        action="store_true",
        help="Download verified open-source ASL YOLO weights from Hugging Face",
    )
    parser.add_argument("--benchmark", type=Path, default=None)
    parser.add_argument("--export-onnx", type=Path, help="Convert existing .pt weights without training")
    args = parser.parse_args()

    if args.export_onnx:
        print(f"Exported {export_onnx_model(args.export_onnx, args.imgsz)}")
        return

    if args.download_pretrained:
        dest = download_pretrained_asl_model()
        stats = benchmark_model(dest, imgsz=args.imgsz)
        print(f"Benchmark ({dest.name}): {stats['fps']} FPS ({stats['avg_ms']} ms/frame)")
        return

    if args.benchmark is not None:
        stats = benchmark_model(args.benchmark, imgsz=args.imgsz)
        print(f"Benchmark ({args.benchmark.name}): {stats['fps']} FPS ({stats['avg_ms']} ms/frame)")
        return

    final_pt = train_yolov8_asl(
        data_yaml=args.data,
        base_model=args.model,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        export_onnx=not args.no_onnx,
        output_name=args.name,
    )
    stats = benchmark_model(final_pt, imgsz=args.imgsz)
    print(f"Final benchmark: {stats['fps']} FPS ({stats['avg_ms']} ms/frame)")


if __name__ == "__main__":
    main()
