"""
Interactive, non-coder-friendly setup wizard called by setup.bat.
Configures backend (API key or Local GGUF), lets users use their own llama.cpp
or install prebuilt binaries (official ggml-org/llama.cpp or Witnull MTP/DFlash build),
tests API connectivity, and optionally creates a Desktop shortcut.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import webbrowser
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple
import httpx

ROOT_DIR = Path(__file__).parent.parent.resolve()
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import load_config, load_dotenv, resolve_provider_settings, save_config, set_env_var
from languages import LANG_NAMES, normalize_lang_code
from server_manager import detect_gpu_vram_mb
from translator import LLMTranslator

WITNULL_BUILD_URL = "https://github.com/Witnull/llama.cpp/actions/runs/48510870064"
OFFICIAL_RELEASES_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"

PROVIDER_MENU = [
    ("1", "gemini", "Google Gemini API (fast, free tier at aistudio.google.com)"),
    ("2", "openrouter", "OpenRouter API (many free & paid models at openrouter.ai)"),
    ("3", "openai", "OpenAI API (gpt-4o-mini at platform.openai.com)"),
    ("4", "megallm", "MegaLLM API"),
    ("5", "ollama", "Ollama Cloud API"),
    ("6", "ollama_local", "Ollama Local (http://127.0.0.1:11434 — no key needed)"),
    ("7", "local", "Local GPU (offline llama.cpp + GGUF model)"),
]


def _ensure_env_file() -> Path:
    env_path = ROOT_DIR / ".env"
    example_path = ROOT_DIR / ".env.example"
    if not env_path.exists() and example_path.exists():
        env_path.write_text(example_path.read_text(encoding="utf-8"), encoding="utf-8")
    return env_path


def select_prebuilt_assets(assets: List[dict], has_nvidia: bool) -> List[Tuple[str, str]]:
    """
    Picks the best Windows x64 llama.cpp release zip(s) from GitHub release assets:
    - NVIDIA GPU: CUDA 12.4 bin zip + matching cudart zip (if published separately).
    - Non-NVIDIA GPU: Vulkan x64 zip (fallback to CPU x64 zip).
    Returns list of (filename, download_url).
    """
    picked: List[Tuple[str, str]] = []
    zips = [
        (a.get("name", ""), a.get("browser_download_url", ""))
        for a in assets
        if a.get("name", "").lower().endswith(".zip") and a.get("browser_download_url")
    ]

    if has_nvidia:
        cuda_bin = next(
            ((n, u) for n, u in zips if "win-cuda-12.4-x64" in n.lower() and "cudart" not in n.lower()),
            None,
        ) or next(
            ((n, u) for n, u in zips if "win-cuda" in n.lower() and "x64" in n.lower() and "cudart" not in n.lower()),
            None,
        )
        if cuda_bin:
            picked.append(cuda_bin)
            cudart = next(
                ((n, u) for n, u in zips if "cudart" in n.lower() and "12.4" in n.lower() and "x64" in n.lower()),
                None,
            ) or next(
                ((n, u) for n, u in zips if "cudart" in n.lower() and "x64" in n.lower()),
                None,
            )
            if cudart:
                picked.append(cudart)
            return picked

    vulkan = next(((n, u) for n, u in zips if "win-vulkan-x64" in n.lower()), None)
    if vulkan:
        return [vulkan]

    cpu = next(((n, u) for n, u in zips if "win-cpu-x64" in n.lower()), None)
    if cpu:
        return [cpu]

    return picked


def _extract_llama_zip(zip_path: Path, dest_dir: Path) -> Optional[Path]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    found = next(dest_dir.rglob("llama-server.exe"), None)
    return found.resolve() if found else None


def _download_official_prebuilt() -> Optional[Path]:
    has_nvidia = detect_gpu_vram_mb() is not None
    print(f"\n  Fetching latest official llama.cpp release ({'NVIDIA CUDA' if has_nvidia else 'Vulkan / CPU'})...")
    try:
        resp = httpx.get(OFFICIAL_RELEASES_API, timeout=15.0, follow_redirects=True)
        if resp.status_code != 200:
            print(f"  [ERROR] GitHub API returned HTTP {resp.status_code}.")
            return None
        data = resp.json()
        tag = data.get("tag_name", "latest")
        selected = select_prebuilt_assets(data.get("assets", []), has_nvidia=has_nvidia)
        if not selected:
            print("  [ERROR] Could not find a matching Windows x64 zip in the latest release.")
            return None

        dest_dir = ROOT_DIR / "exe" / f"llama-{tag}-{'cuda' if has_nvidia else 'vulkan'}"
        dest_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for name, url in selected:
                print(f"  Downloading {name} ...")
                zip_file = tmp_dir / name
                with httpx.stream("GET", url, timeout=120.0, follow_redirects=True) as stream:
                    stream.raise_for_status()
                    with open(zip_file, "wb") as fp:
                        for chunk in stream.iter_bytes(chunk_size=1024 * 256):
                            fp.write(chunk)
                print(f"  Extracting {name} ...")
                with zipfile.ZipFile(zip_file, "r") as zf:
                    zf.extractall(dest_dir)

        exe = next(dest_dir.rglob("llama-server.exe"), None)
        if exe:
            print(f"  [OK] Installed llama-server.exe -> {exe}")
            return exe.resolve()
        print("  [WARN] Extracted archive, but llama-server.exe was not found inside.")
        return None
    except Exception as e:
        print(f"  [ERROR] Download failed: {e}")
        return None


def _setup_llama_binary(cfg: dict) -> None:
    exe_rel = cfg.get("server", {}).get("exe_path", "exe\\llama-windows-x64-cuda12.4\\llama-server.exe")
    exe_path = (ROOT_DIR / exe_rel).resolve()

    if exe_path.exists():
        print(f"  [OK] llama-server found: {exe_rel}")
        change = input("  Keep this llama-server.exe? (Y/N, default Y): ").strip().lower()
        if change != "n":
            return
    else:
        print(f"  [!] llama-server.exe not found at: {exe_rel}")

    print("\n  Choose how to set up llama.cpp:")
    print("    [1] Use my own llama-server.exe (or local .zip archive)")
    print("    [2] Open Witnull custom prebuilt (MTP + DFlash) in browser")
    print("    [3] Auto-download official prebuilt (ggml-org/llama.cpp)")
    print("    [Enter] Skip for now")
    pick = input("  Your choice (1-3 or Enter): ").strip()

    if pick == "1":
        raw = input("  Paste full path to llama-server.exe or downloaded .zip: ").strip().strip('"')
        if raw:
            p = Path(raw)
            if p.exists() and p.suffix.lower() == ".zip":
                dest = ROOT_DIR / "exe" / p.stem
                found = _extract_llama_zip(p, dest)
                if found:
                    cfg.setdefault("server", {})["exe_path"] = os.path.relpath(found, ROOT_DIR)
                    print(f"  [OK] Extracted and configured: {found}")
                else:
                    print("  [WARN] llama-server.exe not found inside that zip.")
            elif p.exists():
                cfg.setdefault("server", {})["exe_path"] = str(p.resolve())
                print(f"  [OK] Configured llama-server: {p}")
            else:
                print(f"  [WARN] File not found: {raw}")
    elif pick == "2":
        print(f"  Opening {WITNULL_BUILD_URL} ...")
        try:
            webbrowser.open(WITNULL_BUILD_URL)
        except Exception:
            pass
        print("  Download the Windows artifact zip from GitHub Actions, then paste its path below (or Enter to do later).")
        raw = input("  Path to downloaded .zip or llama-server.exe (optional): ").strip().strip('"')
        if raw:
            p = Path(raw)
            if p.exists() and p.suffix.lower() == ".zip":
                dest = ROOT_DIR / "exe" / "llama-witnull-prebuilt"
                found = _extract_llama_zip(p, dest)
                if found:
                    cfg.setdefault("server", {})["exe_path"] = os.path.relpath(found, ROOT_DIR)
                    print(f"  [OK] Extracted and configured: {found}")
            elif p.exists():
                cfg.setdefault("server", {})["exe_path"] = str(p.resolve())
                print(f"  [OK] Configured llama-server: {p}")
    elif pick == "3":
        installed = _download_official_prebuilt()
        if installed:
            cfg.setdefault("server", {})["exe_path"] = os.path.relpath(installed, ROOT_DIR)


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
    _setup_llama_binary(cfg)

    cur_model = cfg.get("server", {}).get("model_path", "")
    if cur_model and (ROOT_DIR / cur_model).exists():
        print(f"  [OK] Local model configured: {Path(cur_model).name}")
        return

    model_dir = ROOT_DIR / "model"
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
        print("      Place a .gguf model in model\\ or pick one anytime via Settings (⚙) -> Local GPU -> Browse.")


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
                set_env_var(key_env, new_key, ROOT_DIR)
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
                    print("         You can adjust keys/models anytime via the Settings (⚙) button.")
            finally:
                tr.close()
        elif key_env and not existing_key:
            print(f"  [WARN] No API key set yet. Add {key_env}=your_key in Settings (⚙) before translating.")

    print()
    lang_choice = input(
        f"Default target language code (e.g. en, vi, ja, ko, zh, es, fr, de; Enter = keep {cur_lang.upper()}): "
    ).strip().lower()
    if lang_choice:
        code = normalize_lang_code(lang_choice)
        cfg.setdefault("translation", {})["target_language"] = code
        if code in LANG_NAMES:
            print(f"  [OK] Target language: {LANG_NAMES[code]} ({code.upper()})")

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
