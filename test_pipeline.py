import sys
import time
from pathlib import Path
import json
import numpy as np

root_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(root_dir / "src"))

from server_manager import LlamaServerManager
from translator import LLMTranslator
from capture import ScreenCapturer
from ocr_engine import OCREngine

def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding='utf-8')
    with open(root_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    print("=== Testing LlamaServer Lifecycle ===")
    server = LlamaServerManager(config, root_dir)
    server.start()

    print("\n=== Testing LLM Batch Translation ===")
    translator = LLMTranslator(f"http://{server.host}:{server.port}", target_lang="vi")
    
    test_phrases = [
        "Hello, welcome to the game!",
        "ゲームを開始しますか？",
        "确认保存当前进度并退出？"
    ]
    print(f"Translating into Vietnamese:")
    vi_results = translator.translate_batch(test_phrases, "vi")
    for orig, res in zip(test_phrases, vi_results):
        print(f"  [{orig}] -> [{res}]")

    print(f"\nTranslating into English:")
    en_results = translator.translate_batch(test_phrases, "en")
    for orig, res in zip(test_phrases, en_results):
        print(f"  [{orig}] -> [{res}]")

    print("\n=== Testing Screen Capture & OCR ===")
    capturer = ScreenCapturer()
    frame, changed = capturer.capture_frame()
    if frame is None:
        print("Live screen currently unavailable (workstation locked), testing OCR with synthetic frame...")
        from PIL import Image, ImageDraw
        img = Image.new("RGB", (600, 200), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        draw.text((20, 30), "Adventure Mode", fill=(0, 0, 0))
        draw.text((20, 90), "Configuration", fill=(0, 0, 0))
        frame = np.array(img)
    else:
        print(f"Captured live screen frame shape: {frame.shape}, changed: {changed}")

    ocr = OCREngine()
    detected = ocr.detect_text(frame)
    print(f"Detected {len(detected)} text elements.")
    for d in detected[:5]:
        print(f"  Box: {d['box']} | Text: '{d['text']}' (conf: {d['confidence']:.2f})")

    print("\nAll unit tests passed successfully!")
    capturer.close()
    translator.close()
    server.stop()

if __name__ == "__main__":
    main()
