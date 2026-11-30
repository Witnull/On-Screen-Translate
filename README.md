# ScreenHelper

![Platform: Windows 10+](https://img.shields.io/badge/platform-Windows%2010%2B-0078D4?style=flat-square)
![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![UI: PyQt6](https://img.shields.io/badge/UI-PyQt6-41CD52?style=flat-square&logo=qt&logoColor=white)
![OCR: RapidOCR](https://img.shields.io/badge/OCR-RapidOCR-5965E0?style=flat-square)
![Inference: llama.cpp](https://img.shields.io/badge/inference-llama.cpp-232323?style=flat-square)

Translate screen text into **Vietnamese or English** with OCR and local or API-based language models. Built for manga, PDFs, games, and text you can’t select.

## Demo


<div align="center">
  <video src="https://github.com/user-attachments/assets/c0dd9d29-5c83-47bf-9bb2-5b27dc85f87b" width="600" controls></video>
</div>

## Features

- Snip a region or watch it for text changes.
- Read translations in an overlay or floating card.
- Translate typed or pasted text with streaming output.
- Use local GGUF models or OpenAI-compatible APIs.
- Group OCR lines into paragraphs and speech bubbles.

## Quick start

Requires **Windows 10+** and **Python 3.10+**.

1. Run [`setup.bat`](./setup.bat).
2. Configure a backend in [`config.json`](./config.json):
   - **Local:** set `api.provider` to `local` and configure the server and GGUF model paths. Supply binaries and models separately.
   - **API:** select a preset, set its model, and add the key named by `api_key_env` to `.env`.
3. Run [`run.bat`](./run.bat) and press **Alt + Q** to translate a region.

## Controls

| Control | Action |
| --- | --- |
| `Alt + Q` / `Ctrl + Alt + S` | Snip to translate |
| `Alt + W` | Start or stop watching a region |
| `Ctrl + Alt + M` | Switch Overlay / Point mode |
| `Ctrl + Alt + L` | Switch Vietnamese / English |
| `Ctrl + Alt + C` | Clear translations and stop watching |
| `Esc` / right-click | Cancel selection |
| HUD **Text** | Translate typed or pasted text |
| HUD close / tray **Exit** | Quit |
