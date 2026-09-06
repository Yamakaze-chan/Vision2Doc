from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from runtime_paths import APP_DIR, BUNDLE_DIR, external_or_bundled


DEFAULT_CONFIG: dict[str, Any] = {
    "app_name": "Image to Word",
    "tagline": "Chuyển ảnh tài liệu thành file Word",
    "window": {
        "width": 1180,
        "height": 760,
        "min_width": 980,
        "min_height": 640,
    },
    "paths": {
        "output_dir": "output_app",
        "received_dir": "received",
    },
    "branding": {
        "icon": "assets/branding/app_icon.ico",
        "logo": "assets/branding/logo.png",
        "splash_image": "assets/branding/splash.gif",
    },
    "splash": {
        "show": True,
        "width": 760,
        "height": 440,
        "min_duration_ms": 700,
    },
    "ui": {
        "show_technical_log": False,
        "notify_when_done": True,
        "open_result_after_finish": False,
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


@dataclass
class AppConfig:
    root_dir: Path
    data: dict[str, Any]

    @classmethod
    def load(cls, root_dir: Path | None = None) -> "AppConfig":
        # Ưu tiên config cạnh exe để người dùng có thể sửa sau khi build.
        # Nếu chưa có thì đọc bản mặc định được add-data trong PyInstaller.
        root_dir = APP_DIR if root_dir is None else Path(root_dir).resolve()
        candidates = [
            root_dir / "config" / "app.json",
            BUNDLE_DIR / "config" / "app.json",
        ]
        user_data: dict[str, Any] = {}
        for config_path in candidates:
            if not config_path.exists():
                continue
            try:
                user_data = json.loads(config_path.read_text(encoding="utf-8"))
                break
            except Exception:
                continue
        return cls(root_dir=root_dir, data=_deep_merge(DEFAULT_CONFIG, user_data))

    def get(self, *keys: str, default: Any = None) -> Any:
        current: Any = self.data
        for key in keys:
            if not isinstance(current, dict) or key not in current:
                return default
            current = current[key]
        return current

    def path(self, *keys: str, default: str = "") -> Path:
        value = self.get(*keys, default=default) or default
        path = Path(str(value))
        if path.is_absolute():
            return path

        # Branding là resource chỉ đọc: ưu tiên file cạnh exe, fallback bundle.
        if keys and keys[0] == "branding":
            return external_or_bundled(*path.parts)

        # output/received và các path vận hành khác luôn thuộc APP_DIR.
        return self.root_dir / path
