"""ASL Alphabet dataset preparation and YOLO-format conversion utilities."""

from __future__ import annotations

import random
import shutil
from pathlib import Path
from typing import Iterable, Optional

import cv2
import numpy as np

from signflow.config import ASL_LETTERS, DATA_DIR


def generate_data_yaml(
    dataset_dir: Path,
    classes: Optional[list[str]] = None,
) -> Path:
    """Write an Ultralytics-compatible data.yaml inside dataset_dir."""
    names = classes or ASL_LETTERS
    yaml_path = dataset_dir / "data.yaml"
    lines = [
        f"path: {dataset_dir.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "",
        f"nc: {len(names)}",
        "names:",
    ]
    for idx, name in enumerate(names):
        lines.append(f"  {idx}: {name}")

    yaml_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return yaml_path


def estimate_hand_yolo_box(img_bgr: np.ndarray) -> tuple[float, float, float, float]:
    """Estimate a normalized YOLO bbox (xc, yc, w, h) around the hand in a cropped/static ASL sample.

    Used when converting folder-per-letter ASL classification datasets (e.g. Kaggle ASL Alphabet)
    into YOLO object-detection labels.
    """
    h, w = img_bgr.shape[:2]
    ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, (0, 130, 75), (255, 178, 132))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8), iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(largest)
        if area > (w * h * 0.04):
            x, y, bw, bh = cv2.boundingRect(largest)
            pad_x = int(bw * 0.10)
            pad_y = int(bh * 0.10)
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(w, x + bw + pad_x)
            y2 = min(h, y + bh + pad_y)
            xc = ((x1 + x2) / 2.0) / w
            yc = ((y1 + y2) / 2.0) / h
            nw = (x2 - x1) / w
            nh = (y2 - y1) / h
            return (
                round(min(0.98, max(0.05, xc)), 6),
                round(min(0.98, max(0.05, yc)), 6),
                round(min(0.98, max(0.10, nw)), 6),
                round(min(0.98, max(0.10, nh)), 6),
            )

    # Fallback: centered hand region
    return (0.5, 0.5, 0.78, 0.78)


def convert_folder_dataset_to_yolo(
    source_root: Path,
    output_dir: Path = DATA_DIR / "asl_yolo",
    val_split: float = 0.15,
    max_per_class: int = 300,
    seed: int = 42,
) -> Path:
    """Convert a folder-per-letter ASL image directory into a YOLO detection dataset.

    Expected source_root layout:
        source_root/
          A/ *.jpg
          B/ *.jpg
          ...
    """
    rng = random.Random(seed)
    classes: list[str] = []
    for letter in ASL_LETTERS:
        if (source_root / letter).is_dir():
            classes.append(letter)
    if not classes:
        raise FileNotFoundError(
            f"No A-Z class subfolders found under {source_root}."
        )

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for cls_id, letter in enumerate(classes):
        files = [
            p
            for p in (source_root / letter).iterdir()
            if p.is_file() and p.suffix.lower() in exts
        ]
        rng.shuffle(files)
        if max_per_class > 0:
            files = files[:max_per_class]

        val_count = max(1, int(len(files) * val_split))
        for idx, img_path in enumerate(files):
            split = "val" if idx < val_count else "train"
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            xc, yc, nw, nh = estimate_hand_yolo_box(img)
            stem = f"{letter}_{idx:05d}"
            dst_img = output_dir / "images" / split / f"{stem}.jpg"
            dst_lbl = output_dir / "labels" / split / f"{stem}.txt"

            cv2.imwrite(str(dst_img), img)
            dst_lbl.write_text(f"{cls_id} {xc} {yc} {nw} {nh}\n", encoding="utf-8")

    return generate_data_yaml(output_dir, classes=classes)


def ensure_yolo_dataset_structure(
    dataset_dir: Path = DATA_DIR / "asl_yolo",
    classes: Iterable[str] = ASL_LETTERS,
) -> Path:
    """Initialize an empty YOLO dataset skeleton ready for webcam sample capture."""
    for split in ("train", "val"):
        (dataset_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (dataset_dir / "labels" / split).mkdir(parents=True, exist_ok=True)
    return generate_data_yaml(dataset_dir, classes=list(classes))
