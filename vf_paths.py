"""Environment overrides optional local settings, then repository defaults."""
import json
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent


def resource_dir(key, default):
    settings = PROJECT / ".vf-local.json"
    value = os.getenv(key)
    if not value and settings.is_file():
        value = json.loads(settings.read_text(encoding="utf-8-sig")).get(key)
    return (PROJECT / Path(value or default).expanduser()).resolve()
