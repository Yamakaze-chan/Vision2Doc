from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

APP_NAME = "ImageToWord"
IS_FROZEN = bool(getattr(sys, "frozen", False))

# APP_DIR: thư mục người dùng nhìn thấy, chứa ImageToWord.exe khi build.
# Đây là nơi dành cho config/assets/models/output dạng portable.
if IS_FROZEN:
    APP_DIR = Path(sys.executable).resolve().parent
else:
    APP_DIR = Path(__file__).resolve().parent

# BUNDLE_DIR: nơi PyInstaller đặt resource đã bundle (_MEIPASS/_internal).
if IS_FROZEN and hasattr(sys, "_MEIPASS"):
    BUNDLE_DIR = Path(sys._MEIPASS).resolve()
else:
    BUNDLE_DIR = APP_DIR


def _windows_local_appdata() -> Path:
    value = os.environ.get("LOCALAPPDATA")
    if value:
        return Path(value).expanduser().resolve()
    return Path.home() / "AppData" / "Local"


if sys.platform == "win32":
    USER_DATA_DIR = _windows_local_appdata() / APP_NAME
else:
    USER_DATA_DIR = Path.home() / f".{APP_NAME.lower()}"

USER_DATA_DIR.mkdir(parents=True, exist_ok=True)


def app_path(*parts: str) -> Path:
    """File/thư mục nằm cạnh executable và có thể được người dùng thay đổi."""
    return APP_DIR.joinpath(*parts)


def bundle_path(*parts: str) -> Path:
    """Resource được đóng gói bên trong PyInstaller."""
    return BUNDLE_DIR.joinpath(*parts)


def user_data_path(*parts: str) -> Path:
    """Dữ liệu/cache cần ghi an toàn theo user."""
    path = USER_DATA_DIR.joinpath(*parts)
    return path


def first_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path and Path(path).exists():
            return Path(path)
    return None


def external_or_bundled(*parts: str) -> Path:
    """Ưu tiên resource cạnh exe; nếu không có thì dùng bản bundle."""
    external = app_path(*parts)
    if external.exists():
        return external
    return bundle_path(*parts)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def writable_app_dir(*parts: str, fallback_parts: tuple[str, ...] | None = None) -> Path:
    """Ưu tiên thư mục portable cạnh exe; fallback LOCALAPPDATA nếu không ghi được."""
    target = app_path(*parts)
    try:
        target.mkdir(parents=True, exist_ok=True)
        probe = target / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return target
    except Exception:
        fallback = fallback_parts or parts
        target = user_data_path(*fallback)
        target.mkdir(parents=True, exist_ok=True)
        return target



def resolve_vietocr_config(filename: str) -> Path:
    path = first_existing(
        app_path("lib", "vietocr", "config", filename),
        bundle_path("lib", "vietocr", "config", filename),
    )
    if path is None:
        raise FileNotFoundError(
            f"Không tìm thấy cấu hình VietOCR: lib/vietocr/config/{filename}"
        )
    return path


def resolve_vietocr_weight(model_name: str = "vgg_transformer") -> Path | None:
    filename = f"{model_name}.pth"
    return first_existing(
        # Vị trí release khuyến nghị.
        app_path("models", "vietocr", filename),
        # Tương thích project cũ nếu user đặt weight trong lib.
        app_path("lib", "vietocr", "weights", filename),
        # Tương thích PyInstaller nếu weight được add-data vào bundle.
        bundle_path("lib", "vietocr", "weights", filename),
        bundle_path("models", "vietocr", filename),
    )


def _bundled_paddlex_cache_ready() -> bool:
    root = app_path("models", "paddlex", "official_models")
    # Cả layout và formula đều được app dùng ngay khi startup.
    required = (
        root / "PP-DocLayout_plus-L",
        root / "PP-FormulaNet_plus-S",
    )
    return all(path.exists() for path in required)


def configure_runtime_environment() -> None:
    """Thiết lập cache path trước khi PaddleX/VietOCR được import.

    - Khi release có models/paddlex cạnh exe, PaddleX dùng thẳng model đó.
    - Nếu không có model đi kèm, bản frozen dùng LOCALAPPDATA để có quyền ghi.
    - VietOCR download fallback cũng dùng cache ổn định, không dùng Windows Temp.
    """
    if _bundled_paddlex_cache_ready():
        paddlex_home = app_path("models", "paddlex")
    elif IS_FROZEN:
        paddlex_home = ensure_dir(user_data_path("paddlex"))
    else:
        # Dev: không ép cache mới để tiếp tục tận dụng ~/.paddlex hiện có.
        paddlex_home = None

    if paddlex_home is not None:
        os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(paddlex_home))

    local_vietocr = resolve_vietocr_weight("vgg_transformer")
    if local_vietocr is not None:
        vietocr_cache = local_vietocr.parent
    else:
        vietocr_cache = ensure_dir(user_data_path("models", "vietocr"))
    os.environ.setdefault("IMG2WORD_VIETOCR_CACHE", str(vietocr_cache))

    # Tránh thay đổi working directory toàn process. Mọi path quan trọng đều
    # được resolve tuyệt đối qua module này.


def copy_if_missing(src: Path, dst: Path) -> bool:
    """Helper dùng cho script/migration, không overwrite file người dùng."""
    if not src.exists() or dst.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True
