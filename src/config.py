import json
import os
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent.resolve()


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


def load_config(root_dir: Path = ROOT_DIR) -> dict:
    load_dotenv(root_dir)
    cfg_path = root_dir / "config.json"
    if cfg_path.exists():
        with open(cfg_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}
