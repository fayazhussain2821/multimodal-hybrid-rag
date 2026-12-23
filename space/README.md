---
title: Multimodal RAG GPU
emoji: 📄
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.34.0
python_version: "3.12"
app_file: app.py
startup_duration_timeout: 1h
preload_from_hub:
  - vidore/colqwen2-v1.0-hf
  - Qwen/Qwen2.5-VL-3B-Instruct
---

The GPU part of [multimodal-hybrid-rag](https://github.com/fayazhussain2821/multimodal-hybrid-rag).
It runs two models: ColQwen2 turns pages and questions into vectors. Qwen2.5-VL answers
questions from page pictures and rewrites follow-up questions. Only the backend calls it.
