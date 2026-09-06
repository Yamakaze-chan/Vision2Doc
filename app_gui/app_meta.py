from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import tkinter as tk


@dataclass(frozen=True)
class AppMeta:
    name: str = "Img2Word"
    window_title: str = "Img2Word"
    version: str = "1.0.0"
    publisher: str = ""
    description: str = "Chuyển ảnh thành file Word nhanh chóng."
    icon: str = "assets/app.ico"
    app_id: str = "Img2Word.Desktop"
    copyright: str = ""


def load_app_meta(project_root: Path) -> AppMeta:
    project_root = Path(project_root).resolve()
    config_path = project_root / "config" / "app_meta.json"
    defaults = AppMeta()
    if not config_path.exists():
        return defaults

    try:
        payload = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        return defaults

    def value(key: str, default: str) -> str:
        raw = payload.get(key, default)
        return str(raw).strip() if raw is not None else default

    return AppMeta(
        name=value("name", defaults.name) or defaults.name,
        window_title=value("window_title", defaults.window_title) or defaults.window_title,
        version=value("version", defaults.version) or defaults.version,
        publisher=value("publisher", defaults.publisher),
        description=value("description", defaults.description) or defaults.description,
        icon=value("icon", defaults.icon),
        app_id=value("app_id", defaults.app_id) or defaults.app_id,
        copyright=value("copyright", defaults.copyright),
    )


def set_windows_app_id(meta: AppMeta) -> None:
    """Give the taskbar/window a stable application identity on Windows."""
    if sys.platform != "win32" or not meta.app_id:
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(meta.app_id)
    except Exception:
        pass


def apply_window_icon(window: tk.Misc, project_root: Path, meta: AppMeta) -> None:
    """Apply .ico or .png icon when present; silently keep Tk default otherwise."""
    if not meta.icon:
        return
    icon_path = (Path(project_root).resolve() / meta.icon).resolve()
    if not icon_path.exists():
        return

    try:
        if icon_path.suffix.lower() == ".ico":
            window.iconbitmap(default=str(icon_path))
            return
    except Exception:
        pass

    try:
        photo = tk.PhotoImage(file=str(icon_path))
        window.iconphoto(True, photo)
        # Keep a Python reference or Tk may release the image.
        setattr(window, "_img2word_app_icon", photo)
    except Exception:
        pass
