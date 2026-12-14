# SignFlow — Real-Time Sign Language Alphabet Translator

SignFlow is a real-time American Sign Language (ASL) alphabet translator desktop application built with **YOLOv8 / YOLO11 (Ultralytics)**, **OpenCV**, **PySide6**, and **offline Text-to-Speech (Windows SAPI5 / pyttsx3)**.

## Features
- [26 ASL alphabet illustrations (A–Z)](signflow/assets/asl/)
- **Live ASL Recognition**: Uses a webcam to capture hand signs and recognise American Sign Language (ASL) letters instantly.
- **Stable Detection**: Reduces shaking and flickering of detection boxes so that recognised hand signs appear more smoothly and clearly.
- **Automatic and Manual Text Input**: Users can add recognised letters manually or turn on Auto-add to automatically add a letter after a short waiting time. Users can also undo, add spaces, clear text, copy text and save their transcription history.
- **Text-to-Speech**: Converts recognised letters or completed sentences into spoken audio, allowing users to hear the transcribed text.
- **Model Training and Testing**: Includes tools to prepare training images, collect webcam samples, train the recognition model, convert it into different formats and test its recognition speed and performance.

## Quick Start

Launch the desktop application:

```powershell
.\.venv\Scripts\python.exe run_signflow.py
```
