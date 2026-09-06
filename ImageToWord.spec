# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for ImageToWord.

Mục tiêu:
- Build dạng onedir.
- Bundle Python/runtime vào _internal.
- KHÔNG bundle thư mục models; build script copy models ra cạnh EXE.
- Bundle assets/config làm fallback; build script cũng copy bản external cạnh EXE.
- Thu thập CustomTkinter, Paddle/PaddleX, OpenCV, pypdfium2 và VietOCR resources.

Biến môi trường:
    IMG2WORD_CONSOLE=0/1
    IMG2WORD_BUILD_NAME=ImageToWord

Release:
    set IMG2WORD_CONSOLE=0
    set IMG2WORD_BUILD_NAME=ImageToWord
    python -m PyInstaller --noconfirm --clean ImageToWord.spec

Debug:
    set IMG2WORD_CONSOLE=1
    set IMG2WORD_BUILD_NAME=ImageToWord
    python -m PyInstaller --noconfirm --clean ImageToWord.spec
"""

from __future__ import annotations

import os
from importlib.metadata import PackageNotFoundError
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_all,
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
    copy_metadata,
)


ROOT = Path(SPECPATH).resolve()

APP_NAME = os.environ.get("IMG2WORD_BUILD_NAME", "ImageToWord").strip() or "ImageToWord"
CONSOLE = os.environ.get("IMG2WORD_CONSOLE", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def extend_unique(target: list, values) -> None:
    """Append while avoiding exact duplicate PyInstaller tuples/strings."""
    for value in values:
        if value not in target:
            target.append(value)


def safe_copy_metadata(distribution_name: str):
    """Copy package metadata only when the distribution is installed."""
    try:
        return copy_metadata(distribution_name)
    except PackageNotFoundError:
        print(f"[SPEC] Metadata not found, skipped: {distribution_name}")
        return []
    except Exception as exc:
        print(f"[SPEC] Metadata warning for {distribution_name}: {exc}")
        return []


datas: list = []
binaries: list = []
hiddenimports: list[str] = []


# -----------------------------------------------------------------------------
# CustomTkinter
# -----------------------------------------------------------------------------
ctk_datas, ctk_binaries, ctk_hidden = collect_all("customtkinter")
extend_unique(datas, ctk_datas)
extend_unique(binaries, ctk_binaries)
extend_unique(hiddenimports, ctk_hidden)


# -----------------------------------------------------------------------------
# Paddle / PaddleX
# -----------------------------------------------------------------------------
extend_unique(datas, collect_data_files("paddlex"))
extend_unique(binaries, collect_dynamic_libs("paddle"))


# -----------------------------------------------------------------------------
# pypdfium2
# -----------------------------------------------------------------------------
pdf_datas, pdf_binaries, pdf_hidden = collect_all("pypdfium2")
extend_unique(datas, pdf_datas)
extend_unique(binaries, pdf_binaries)
extend_unique(hiddenimports, pdf_hidden)
extend_unique(datas, safe_copy_metadata("pypdfium2"))


# -----------------------------------------------------------------------------
# OpenCV
# -----------------------------------------------------------------------------
cv_datas, cv_binaries, cv_hidden = collect_all("cv2")
extend_unique(datas, cv_datas)
extend_unique(binaries, cv_binaries)
extend_unique(hiddenimports, cv_hidden)

# PaddleX/runtime environments may have either distribution installed.
extend_unique(datas, safe_copy_metadata("opencv-contrib-python"))
extend_unique(datas, safe_copy_metadata("opencv-python"))


# -----------------------------------------------------------------------------
# Local VietOCR package
# -----------------------------------------------------------------------------
try:
    extend_unique(hiddenimports, collect_submodules("lib.vietocr"))
except Exception as exc:
    print(f"[SPEC] collect_submodules('lib.vietocr') warning: {exc}")

vietocr_config = ROOT / "lib" / "vietocr" / "config"
if vietocr_config.exists():
    extend_unique(datas, [(str(vietocr_config), "lib/vietocr/config")])
else:
    print(f"[SPEC] WARNING: VietOCR config directory not found: {vietocr_config}")


# -----------------------------------------------------------------------------
# Bundled fallback resources
# -----------------------------------------------------------------------------
for folder_name in ("assets", "config"):
    source = ROOT / folder_name
    if source.exists():
        extend_unique(datas, [(str(source), folder_name)])
    else:
        print(f"[SPEC] WARNING: resource directory not found: {source}")


# -----------------------------------------------------------------------------
# App icon
#
# Dùng đúng MỘT nguồn icon. Không truyền icon lần thứ hai qua **kwargs.
# Build script cũng kiểm tra chính file này.
# -----------------------------------------------------------------------------
ICON_PATH = ROOT / "assets" / "branding" / "app_icon.ico"

if not ICON_PATH.is_file():
    raise FileNotFoundError(
        "[SPEC] Missing app icon: "
        f"{ICON_PATH}\n"
        "Put a real .ico file at assets/branding/app_icon.ico before building."
    )

print(f"[SPEC] App name : {APP_NAME}")
print(f"[SPEC] Console  : {CONSOLE}")
print(f"[SPEC] EXE icon : {ICON_PATH}")


analysis = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)

pyz = PYZ(analysis.pure)

exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=CONSOLE,
    icon=str(ICON_PATH),
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name=APP_NAME,
)
