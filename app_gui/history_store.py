from __future__ import annotations

import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from runtime_paths import user_data_path


class ConversionHistoryStore:
    """Persistent history for ImageToWord conversions.

    The history intentionally stores only file paths / display metadata. API keys
    and other secrets are never written here.
    """

    def __init__(self, path: Path | None = None, max_entries: int = 300):
        self.path = Path(path) if path else user_data_path("conversion_history.json")
        self.max_entries = max(20, int(max_entries))
        self._lock = threading.Lock()

    def load(self) -> list[dict[str, Any]]:
        with self._lock:
            return self._load_unlocked()

    def append(self, entry: dict[str, Any]) -> None:
        clean = self._normalize_entry(entry)
        with self._lock:
            items = self._load_unlocked()
            items.insert(0, clean)
            self._write_unlocked(items[: self.max_entries])

    def clear(self) -> None:
        with self._lock:
            self._write_unlocked([])

    def _load_unlocked(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return []

        if isinstance(payload, dict):
            payload = payload.get("items", [])
        if not isinstance(payload, list):
            return []

        result: list[dict[str, Any]] = []
        for item in payload:
            if isinstance(item, dict):
                result.append(self._normalize_entry(item))
        return result[: self.max_entries]

    def _write_unlocked(self, items: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "items": items}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def _normalize_entry(entry: dict[str, Any]) -> dict[str, Any]:
        created_at = str(entry.get("created_at", "") or "").strip()
        if not created_at:
            created_at = datetime.now().isoformat(timespec="seconds")

        return {
            "created_at": created_at,
            "source_name": str(entry.get("source_name", "") or "").strip(),
            "source_path": str(entry.get("source_path", "") or "").strip(),
            "status": str(entry.get("status", "") or "").strip(),
            "output_path": str(entry.get("output_path", "") or "").strip(),
            "mode": str(entry.get("mode", "") or "").strip(),
            "api_profile": str(entry.get("api_profile", "") or "").strip(),
            "elapsed": float(entry.get("elapsed", 0.0) or 0.0),
            "error": str(entry.get("error", "") or "").strip(),
        }
