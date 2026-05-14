from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

_cache_lock = threading.Lock()


def cache_key(model: str, prompt: str) -> str:
    """Stable file name fragment from model + user prompt."""
    payload = f"{model}\n{prompt}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_cached_raw(cache_dir: Path, key: str) -> str | None:
    path = cache_dir / f"{key}.json"
    if not path.is_file():
        return None
    with _cache_lock:
        try:
            data: Any = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    if not isinstance(data, dict):
        return None
    raw = data.get("content")
    if raw is None:
        return None
    return str(raw)


def write_cached_raw(cache_dir: Path, key: str, model: str, content: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"{key}.json"
    tmp = path.with_suffix(".json.tmp")
    payload = json.dumps({"model": model, "content": content}, ensure_ascii=False)
    with _cache_lock:
        tmp.write_text(payload, encoding="utf-8")
        tmp.replace(path)
