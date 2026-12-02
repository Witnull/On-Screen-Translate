"""
Interactive, non-coder-friendly setup wizard called by setup.bat.
Configures backend (API key or Local GGUF), target language, tests API connectivity,
and optionally creates a Desktop shortcut.
"""
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import load_config, load_dotenv, resolve_provider_settings, save_config
from translator import LLMTranslator


PROVIDER_MENU = [
    ("1", "gemini", "Google Gemini API (fast, free tier at aistudio.google.com)"),
    ("2", "openrouter", "OpenRouter API (many free & paid models at openrouter.ai)"),
    ("3", "openai", "OpenAI API (gpt-4o-mini at platform.openai.com)"),
    ("4", "megallm", "MegaLLM API"),
    ("5", "ollama", "Ollama Cloud API"),
    ("6", "ollama_local", "Ollama Local (http://127.0.0.1:11434 — no key needed)"),
    ("7", "local", "Local GPU (offline llama.cpp + GGUF model in model\\)"),
]


def _set_env_var(env_path: Path, key: str, value: str) -> None:
    """Safely updates or appends KEY=VALUE in .env without touching other keys."""
    lines = []
    found = False
    if env_path.exists():
        lines = env_path.read_text(encoding="utf-8-sig").splitlines()

    new_lines = []
    for line in lines:
        stripped = line.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            k = stripped.split("=", 1)[0].strip()
            if k == key:
                new_lines.append(f"{key}={value}")
                found = True
                continue
        new_lines.append(line)

    if not found:
        new_lines.append(f"{key}={value}")

    env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
    os.environ[key] = value


def _ensure_env_file() -> Path:
    env_path = ROOT_DIR / ".env"
    example_path = ROOT_DIR / ".env.example"
    if not env_path.exists() and example_path.exists():
        env_path.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")
    return env_path


def _create_desktop_shortcut() -> bool:
    if os.name != "nt":
        return False
    vbs_target = ROOT_DIR / "run_background.vbs"
    ps_script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        "$desk = [Environment]::GetFolderPath('Desktop'); "
        "$sc = $ws.CreateShortcut((Join-Path $desk 'ScreenHelper.lnk')); "
        f"$sc.TargetPath = 'wscript.exe'; "
        f"$sc.Arguments = '\"{vbs_target}\"'; "
        f"$sc.WorkingDirectory = '{ROOT_DIR}'; "
        "$sc.Description = 'ScreenHelper - Screen Translator'; "
        "$sc.Save()"
    )
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=10,
        )
        return res.returncode == 0
    except Exception:
        return False


def _configure_local_model(cfg: dict) -> None:
    model_dir = ROOT_DIR / "model"
    exe_rel = cfg.get("server", {}).get("exe_path", "exe\\llama-windows-x64-cuda12.4\\llama-server.exe")
    exe_path = (ROOT_DIR / exe_rel).resolve()

    if exe_path.exists():
        print(f"  [OK] llama-server found: {exe_rel}")
    else:
        print(f"  [!] llama-server.exe not found at: {exe_rel}")
        print("      Download a Windows llama.cpp release and place it in the exe\\ folder.")

    ggufs = sorted(
        [
            p for p in (model_dir.glob("*.gguf") if model_dir.exists() else [])
            if not p.name.lower().startswith("mtp-") and "draft" not in p.name.lower()
        ],
        key=lambda p: p.stat().st_size,
        reverse=True,
    )
    if ggufs:
        chosen = ggufs[0]
        rel = os.path.relpath(chosen, ROOT_DIR)
        cfg.setdefault("server", {})["model_path"] = rel
        print(f"  [OK] Selected local model: {chosen.name}")
    else:
        print("  [!] No .gguf model found in model\\ folder yet.")
        print("      Place a .gguf model file inside the model\\ folder before starting Local mode.")


def run_wizard() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    _ensure_env_file()
    load_dotenv(ROOT_DIR)
    cfg = load_config(ROOT_DIR)

    cur_provider = cfg.get("api", {}).get("provider", "local")
    cur_lang = cfg.get("translation", {}).get("target_language", "vi")

    print()
    print("--------------------------------------------------")
    print("  Quick Configuration (press Enter to keep current)")
    print("--------------------------------------------------")
    print(f"  Current backend : {cur_provider}")
    print(f"  Current language: {cur_lang.upper()}")
    print()
    print("Choose how you want ScreenHelper to translate:")
    for num, key, desc in PROVIDER_MENU:
        mark = " (current)" if key == cur_provider else ""
        print(f"  [{num}] {desc}{mark}")
    print("  [Enter] Keep current backend")
    print()

    choice = input("Your choice (1-7 or Enter): ").strip()
    selected_provider = cur_provider
    for num, key, _ in PROVIDER_MENU:
        if choice == num:
            selected_provider = key
            break

    cfg.setdefault("api", {})["provider"] = selected_provider

    if selected_provider == "local":
        _configure_local_model(cfg)
    else:
        base_url, model, existing_key, key_env = resolve_provider_settings(cfg, selected_provider)
        if key_env:
            masked = (existing_key[:4] + "..." + existing_key[-4:]) if len(existing_key) >= 10 else ("set" if existing_key else "not set")
            print(f"\n  API key ({key_env}) is currently: {masked}")
            new_key = input(f"  Paste your {key_env} (or press Enter to keep current): ").strip()
            if new_key:
                _set_env_var(ROOT_DIR / ".env", key_env, new_key)
                existing_key = new_key
                print("  [OK] Saved API key to .env")

        if base_url and (existing_key or not key_env):
            print(f"\n  Testing connection to {selected_provider} ({model or 'default'})...")
            tr = LLMTranslator(
                base_url=base_url,
                provider=selected_provider,
                model=model,
                api_key=existing_key,
            )
            try:
                ok, dt, err = tr.test_connection(timeout_s=12.0)
                if ok:
                    print(f"  [OK] Connection verified in {dt:.2f}s!")
                else:
                    print(f"  [WARN] Connection test failed: {err.detail if err else 'Unknown error'}")
                    print("         You can still edit .env or config.json later and click Reload Config in the tray.")
            finally:
                tr.close()
        elif key_env and not existing_key:
            print(f"  [WARN] No API key set yet. Add {key_env}=your_key to .env before translating.")

    print()
    lang_choice = input(f"Default target language: [1] Vietnamese  [2] English  (Enter = keep {cur_lang.upper()}): ").strip()
    if lang_choice == "1":
        cfg.setdefault("translation", {})["target_language"] = "vi"
    elif lang_choice == "2":
        cfg.setdefault("translation", {})["target_language"] = "en"

    save_config(cfg, ROOT_DIR)
    print("  [OK] Saved settings to config.json")

    if os.name == "nt":
        print()
        sc = input("Create a Desktop shortcut for ScreenHelper? (Y/N, default N): ").strip().lower()
        if sc == "y":
            if _create_desktop_shortcut():
                print("  [OK] Desktop shortcut created! (ScreenHelper)")
            else:
                print("  [WARN] Could not create Desktop shortcut automatically.")

    return 0


if __name__ == "__main__":
    raise SystemExit(run_wizard())
