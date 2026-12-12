# ScreenHelper

![Platform: Windows 10+](https://img.shields.io/badge/platform-Windows%2010%2B-0078D4?style=flat-square)
![Python: 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)
![UI: PyQt6](https://img.shields.io/badge/UI-PyQt6-41CD52?style=flat-square&logo=qt&logoColor=white)
![OCR: RapidOCR](https://img.shields.io/badge/OCR-RapidOCR-5965E0?style=flat-square)

Translate screen text into **any language** (English, Vietnamese, Japanese, Chinese, Korean, Spanish, French, German, and more) with OCR and local or API-based language models. Built for manga, PDFs, games, and text you can’t select.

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

Requires **Windows 10+** (Python 3.10+ will be auto-installed if missing).

1. **Double-click [`setup.bat`](./setup.bat)** — it installs everything automatically, lets you choose an API provider (e.g. Gemini, OpenRouter, OpenAI) or Local GPU, pastes & tests your API key, and can create a Desktop shortcut.
2. **Start ScreenHelper** using the Desktop shortcut, [`run_background.vbs`](./run_background.vbs) (silent), or [`run.bat`](./run.bat) (console), then press **Alt + Q** to translate any region on screen.

> **Using Local GPU?** Place `llama-server.exe` in `exe\llama-windows-x64-cuda12.4\` and your `.gguf` model in `model\` — `setup.bat` will detect it automatically. View and build it yourself [llama.cpp](https://github.com/ggml-org/llama.cpp) or you can use my prebuilt [here](https://github.com/Witnull/llama.cpp/actions/workflows/build-llama.yml) (p/s: it compatible with CUDA 12.x)

## Tested Spec

With 6GB vram (gemma4-mtp) nmax 4: in 0.5-3s depend - for manga ~1s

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
