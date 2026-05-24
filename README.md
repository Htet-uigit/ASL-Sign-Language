---
title: ASL Real-Time Translator
colorFrom: green
colorTo: teal
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# ✋ ASL Real-Time Translator

A real-time **American Sign Language (ASL)** letter recognition app powered by **MobileNetV2**.

## Features
- Upload hand sign images for prediction
- Capture directly from your webcam
- Auto-build sentences letter by letter

## Classes
Recognizes all 26 ASL alphabet letters + `space`, `del`, and `nothing`.

## Model
- Architecture: MobileNetV2 (transfer learning)
- Input size: 200×200 RGB
- Training dataset: ASL Alphabet Dataset
