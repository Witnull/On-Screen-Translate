import copy
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Tuple

if getattr(sys, "frozen", False):
    ROOT_DIR = Path(sys.executable).parent.resolve()
else:
    ROOT_DIR = Path(__file__).parent.parent.resolve()

DEFAULT_CONFIG: Dict[str, Any] = {
    "api": {
        "provider": "local",
        "base_url": "",
        "model": "",
        "api_key": "",
        "api_key_env": "",
        "presets": {},
    },
    "server": {
        "exe_path": "exe\\llama-windows-x64-cuda12.4\\llama-server.exe",
        "model_path": "model\\gemma-4-E4B-it-qat-UD-Q4_K_XL.gguf",
        "draft_model_path": "",
        "spec_type": "draft-mtp",
        "spec_draft_n_max": 4,
        "host": "127.0.0.1",
        "port": 8080,
        "gpu_layers": "auto",
        "ctx_size": 4096,
        "threads": "auto",
        "parallel_slots": "auto",
        "kv_cache_type": "q8_0",
        "cache_reuse": 256,
        "reasoning": "off",
    },
    "translation": {
        "target_language": "vi",
        "supported_languages": ["vi", "en"],
        "temperature": 0.4,
        "style": "natural",
        "max_batch_size": 12,
        "cache_size": 2000,
    },
    "live": {
        "poll_interval_ms": 250,
        "api_min_interval_s": 1.2,
        "api_settle_ticks": 2,
        "api_timeout_s": 25.0,
        "similarity_threshold": 0.88,
        "fuzzy_cache_threshold": 0.92,
    },
    "ocr": {
        "min_box_confidence": 0.45,
        "min_text_len": 2,
    },
    "overlay": {
        "display_mode": "overlay",
        "font_size": 13,
        "font_family": "Segoe UI",
        "bg_color": [18, 22, 30, 225],
        "text_color": [255, 255, 255, 255],
        "border_color": [70, 130, 240, 180],
        "border_radius": 6,
        "padding": 5,
    },
    "hotkeys": {
        "snip": "alt+q",
        "live_snip": "alt+w",
        "snip_alt": "ctrl+alt+s",
        "switch_mode": "ctrl+alt+m",
        "switch_language": "ctrl+alt+l",
        "clear_overlay": "ctrl+alt+c",
    },
}


def _deep_merge(defaults: Dict[str, Any], user: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(defaults)
    for k, v in user.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_dotenv(root_dir: Path = ROOT_DIR) -> None:
    """Loads KEY=VALUE pairs from .env into os.environ (zero external dependencies)."""
    env_path = root_dir / ".env"
    if not env_path.exists():
        return
    try:
        with open(env_path, "r", encoding="utf-8-sig") as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, val = line.split("=", 1)
                key = key.strip()
                val = val.strip()
                if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
                    val = val[1:-1]
                if key:
                    os.environ[key] = val
    except Exception:
        pass


def set_env_var(key: str, value: str, root_dir: Path = ROOT_DIR) -> bool:
    """Safely updates or appends KEY=VALUE in .env without disturbing other keys."""
    if not key:
        return False
    env_path = root_dir / ".env"
    try:
        lines = env_path.read_text(encoding="utf-8-sig").splitlines() if env_path.exists() else []
        new_lines = []
        found = False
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
        return True
    except Exception:
        return False


def load_config(root_dir: Path = ROOT_DIR) -> Dict[str, Any]:
    load_dotenv(root_dir)
    cfg_path = root_dir / "config.json"
    user_cfg: Dict[str, Any] = {}
    if cfg_path.exists():
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    user_cfg = loaded
        except Exception:
            user_cfg = {}
    return _deep_merge(DEFAULT_CONFIG, user_cfg)


def save_config(config: Dict[str, Any], root_dir: Path = ROOT_DIR) -> bool:
    """Atomically writes config.json to avoid partial/corrupted writes on crash."""
    cfg_path = root_dir / "config.json"
    try:
        cfg_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=".config_", suffix=".tmp", dir=str(cfg_path.parent)
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
                f.write("\n")
            os.replace(tmp_name, cfg_path)
            return True
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            return False
    except Exception:
        return False


def resolve_provider_settings(
    config: Dict[str, Any], provider: str
) -> Tuple[str, str, str, str]:
    """
    Resolves (base_url, model, api_key, key_env) for a given API provider preset.
    Avoids leaking a top-level api.api_key or api.model into unrelated presets:
    preset fields always take priority when a matching preset exists.
    """
    api_cfg = config.get("api", {})
    presets = api_cfg.get("presets", {})
    provider_key = (provider or "local").strip().lower()
    preset = presets.get(provider_key, {}) if isinstance(presets, dict) else {}

    if preset:
        base_url = (preset.get("base_url") or "").strip()
        model = (preset.get("model") or "").strip()
        key_env = (preset.get("api_key_env") or "").strip()
        preset_key = (preset.get("api_key") or "").strip()
        env_key = os.environ.get(key_env, "").strip() if key_env else ""
        # Only fall back to top-level api.api_key if this provider is the configured default provider
        default_provider = (api_cfg.get("provider") or "").strip().lower()
        fallback_key = (
            (api_cfg.get("api_key") or "").strip()
            if provider_key == default_provider
            else ""
        )
        api_key = preset_key or env_key or fallback_key
    else:
        base_url = (api_cfg.get("base_url") or "").strip()
        model = (api_cfg.get("model") or "").strip()
        key_env = (api_cfg.get("api_key_env") or "").strip()
        env_key = os.environ.get(key_env, "").strip() if key_env else ""
        api_key = (api_cfg.get("api_key") or env_key).strip()

    return base_url, model, api_key, key_env
