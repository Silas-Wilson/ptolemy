# settings.py
import json
from pathlib import Path

SETTINGS_FILE = Path.home() / ".ptolemy_settings.json"

def load_last_directory() -> str | None:
    if not SETTINGS_FILE.exists():
        return None
    try:
        return json.loads(SETTINGS_FILE.read_text()).get("last_directory")
    except (json.JSONDecodeError, OSError):
        return None

def save_last_directory(path: str):
    SETTINGS_FILE.write_text(json.dumps({"last_directory": path}))