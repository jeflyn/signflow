# SignFlow — Real-Time Sign Language Alphabet Translator

SignFlow is a real-time American Sign Language (ASL) alphabet translator desktop application built with **YOLOv8 / YOLO11 (Ultralytics)**, **OpenCV**, **PySide6**, and **offline Text-to-Speech (Windows SAPI5 / pyttsx3)**.

## Features
- **Live ASL Recognition**: Real-time webcam capture (`cv2.VideoCapture` threaded zero-queue buffer) feeding frames to CUDA/CPU YOLO object detection.
- **Flicker & Jitter Suppression**: Velocity-adaptive **One-Euro Filter** on bounding-box coordinates (`x1, y1, x2, y2`), confidence-weighted temporal majority voting, and grace-frame persistence to maintain stable boxes >= 15 FPS.
- **Hands-Free & Manual Transcription**: Add detected letters manually or enable **Auto-add** dwell timer (`1.1s` default), undo/space/clear, copy to clipboard, and save session logs.
- **Text-to-Speech Audio**: Non-blocking background TTS worker for speaking single words or full transcripts aloud.
- **End-to-End Fine-Tuning Pipeline**: Includes dataset conversion, webcam sample collector, YOLOv8 fine-tuning (`fliplr=0.0` ASL-safe augmentations), ONNX export, and 60-frame FPS benchmarking.

## Quick Start

Launch the desktop application:

```powershell
.\.venv\Scripts\python.exe run_signflow.py
```
