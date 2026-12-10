"""Interactive OpenCV webcam ASL dataset collector for YOLOv8 fine-tuning.

Captures labeled hand images and auto-estimates YOLO bounding box annotations
(xc, yc, w, h) into data/asl_yolo/{images,labels}/{train,val}/.

Usage:
    .venv/Scripts/python.exe -m signflow.training.collect_data --letter A --count 40
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from signflow.config import ASL_LETTERS, DATA_DIR
from signflow.training.dataset import ensure_yolo_dataset_structure, estimate_hand_yolo_box


def collect_samples(
    letter: str,
    count: int = 40,
    camera_index: int = 0,
    val_ratio: float = 0.15,
    dataset_dir: Path = DATA_DIR / "asl_yolo",
) -> int:
    letter = letter.strip().upper()
    if letter not in ASL_LETTERS:
        raise ValueError(f"Expected a single ASL letter A-Z, got {letter!r}")

    ensure_yolo_dataset_structure(dataset_dir)
    cls_id = ASL_LETTERS.index(letter)

    cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera #{camera_index}")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    saved = 0
    capturing = False
    last_save = 0.0
    print(f"[SignFlow Collector] Letter '{letter}' | Press SPACE to start/pause, Q to quit.")

    try:
        while saved < count:
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frame = cv2.flip(frame, 1)
            preview = frame.copy()

            xc, yc, nw, nh = estimate_hand_yolo_box(frame)
            h, w = frame.shape[:2]
            x1 = int((xc - nw / 2) * w)
            y1 = int((yc - nh / 2) * h)
            x2 = int((xc + nw / 2) * w)
            y2 = int((yc + nh / 2) * h)

            cv2.rectangle(preview, (x1, y1), (x2, y2), (16, 165, 110), 2)
            status = "CAPTURING" if capturing else "PAUSED (Press SPACE)"
            cv2.putText(
                preview,
                f"Sign: {letter} | {saved}/{count} | {status}",
                (16, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.imshow("SignFlow Dataset Collector", preview)

            now = time.perf_counter()
            if capturing and (now - last_save) >= 0.14:
                split = "val" if (saved % max(1, int(round(1.0 / val_ratio)))) == 0 else "train"
                stamp = f"{letter}_{int(time.time() * 1000)}_{saved:03d}"
                img_out = dataset_dir / "images" / split / f"{stamp}.jpg"
                lbl_out = dataset_dir / "labels" / split / f"{stamp}.txt"
                cv2.imwrite(str(img_out), frame)
                lbl_out.write_text(f"{cls_id} {xc} {yc} {nw} {nh}\n", encoding="utf-8")
                saved += 1
                last_save = now

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                capturing = not capturing
            elif key in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"[SignFlow Collector] Saved {saved} labeled samples for '{letter}' in {dataset_dir}")
    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect labeled ASL hand samples via webcam")
    parser.add_argument("--letter", required=True, help="ASL alphabet letter (A-Z)")
    parser.add_argument("--count", type=int, default=40)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    collect_samples(letter=args.letter, count=args.count, camera_index=args.camera)


if __name__ == "__main__":
    main()
