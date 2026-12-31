---
title: NovaASR
emoji: 🎙️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
short_description: Try NovaASR 1.5 English transcription on CPU
models:
- novatsingh9/NovaASR-Base-EN
---
# NovaASR · English transcription

Upload an English speech sample up to 300 seconds or 30 MB. The browser mixes channels to mono, resamples to 16 kHz and sends PCM to this Space only after you press Transcribe. Do not submit sensitive speech. The app stores no recordings or transcripts on disk. Hosting providers may log requests. Each request starts a new native NovaASR worker. The timer includes process startup and model loading. The browser’s decoding and transfer time are excluded.

This is a CPU demonstration. It needs x86-64 with AVX2, F16C and FMA. One request runs at a time. Use the [offline release](https://github.com/novatsingh/NovaASR#start-with-the-cpu) for private recordings. The engine uses the [FUTO ACFT Whisper Base.en](https://huggingface.co/futo-org/acft-whisper-base.en) checkpoint with NovaASR quantization, segmentation, inference and decoding. No new training was performed for this release. Transcripts may contain omissions and incorrect names, numbers or words.

The complete Space upload folder contains the model, the engine sources and the hosting files. When starting from GitHub, use the staging script in the project root.
