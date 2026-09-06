from __future__ import annotations

import base64
import ctypes
import json
import os
import sys
from ctypes import wintypes
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from runtime_paths import user_data_path


@dataclass
class APIProfile:
    name: str
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    api_style: str = "auto"
    extra_headers: dict[str, str] | None = None
    batch_size: int = 8
    timeout_seconds: float = 60.0
    max_retries: int = 1
    max_tokens: int = 0


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_byte))]


def _blob_from_bytes(data: bytes) -> tuple[_DATA_BLOB, Any]:
    if not data:
        data = b"\x00"
    buf = ctypes.create_string_buffer(data, len(data))
    blob = _DATA_BLOB(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_byte)))
    return blob, buf


def _protect_windows(text: str) -> str:
    raw = text.encode("utf-8")
    in_blob, in_buf = _blob_from_bytes(raw)
    out_blob = _DATA_BLOB()
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptProtectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB), ctypes.c_wchar_p, ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptProtectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        ctypes.c_wchar_p("ImageToWord API Key"),
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    )
    _ = in_buf
    if not ok:
        raise ctypes.WinError()
    try:
        encrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return "dpapi:" + base64.b64encode(encrypted).decode("ascii")
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def _unprotect_windows(value: str) -> str:
    payload = base64.b64decode(value[len("dpapi:"):])
    in_blob, in_buf = _blob_from_bytes(payload)
    out_blob = _DATA_BLOB()
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    crypt32.CryptUnprotectData.argtypes = [
        ctypes.POINTER(_DATA_BLOB), ctypes.POINTER(ctypes.c_wchar_p), ctypes.POINTER(_DATA_BLOB),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DATA_BLOB),
    ]
    crypt32.CryptUnprotectData.restype = wintypes.BOOL
    kernel32.LocalFree.argtypes = [ctypes.c_void_p]
    kernel32.LocalFree.restype = ctypes.c_void_p
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    )
    _ = in_buf
    if not ok:
        raise ctypes.WinError()
    try:
        raw = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return raw.decode("utf-8")
    finally:
        if out_blob.pbData:
            kernel32.LocalFree(out_blob.pbData)


def protect_secret(text: str) -> str:
    text = text or ""
    if not text:
        return ""
    if sys.platform == "win32":
        try:
            return _protect_windows(text)
        except Exception:
            # Không ghi plaintext nếu DPAPI gặp lỗi.
            return ""
    # Dev/non-Windows fallback chỉ để app vẫn chạy; không coi đây là encryption.
    return "plain64:" + base64.b64encode(text.encode("utf-8")).decode("ascii")


def unprotect_secret(value: str) -> str:
    value = value or ""
    if not value:
        return ""
    try:
        if value.startswith("dpapi:") and sys.platform == "win32":
            return _unprotect_windows(value)
        if value.startswith("plain64:"):
            return base64.b64decode(value[len("plain64:"):]).decode("utf-8")
    except Exception:
        return ""
    return ""


class UserSettingsStore:
    """Persistent per-user preferences.

    API keys are stored protected with Windows DPAPI. Other values are normal JSON.
    """

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else user_data_path("user_settings.json")

    def load(self) -> dict[str, Any]:
        default = {
            "output_dir": "",
            "ocr_mode": "offline",
            "selected_api_profile": "",
            "api_profiles": [],
            "preprocess": {
                "mode": "auto",
                "brightness": 0.0,
                "contrast": 1.0,
                "rotation": 0.0,
                "quarter_turn": 0,
                "perspective_mode": "auto",
                "illumination": True,
                "clahe": True,
                "sharpen": True,
                "denoise": False,
                "resize": True,
            },
        }
        if not self.path.exists():
            return default
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                return default
        except Exception:
            return default

        result = dict(default)
        result.update({k: payload.get(k, v) for k, v in default.items() if k not in {"api_profiles", "preprocess"}})
        preprocess = dict(default["preprocess"])
        if isinstance(payload.get("preprocess"), dict):
            preprocess.update(payload.get("preprocess") or {})
        result["preprocess"] = preprocess
        profiles: list[dict[str, Any]] = []
        for item in payload.get("api_profiles", []) or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            protected_headers = unprotect_secret(str(item.get("extra_headers_protected", "")))
            try:
                extra_headers = json.loads(protected_headers) if protected_headers else {}
                if not isinstance(extra_headers, dict):
                    extra_headers = {}
            except Exception:
                extra_headers = {}
            profiles.append({
                "name": name,
                "base_url": str(item.get("base_url", "")).strip(),
                "api_key": unprotect_secret(str(item.get("api_key_protected", ""))),
                "model": str(item.get("model", "")).strip(),
                "api_style": str(item.get("api_style", "auto") or "auto").strip(),
                "extra_headers": {str(k): str(v) for k, v in extra_headers.items()},
                "batch_size": max(1, int(item.get("batch_size", 8) or 8)),
                "timeout_seconds": float(item.get("timeout_seconds", 60.0) or 60.0),
                "max_retries": max(0, int(item.get("max_retries", 1) or 0)),
                "max_tokens": max(0, int(item.get("max_tokens", 0) or 0)),
            })
        result["api_profiles"] = profiles
        return result

    def save(self, settings: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        profiles_out = []
        for item in settings.get("api_profiles", []) or []:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if not name:
                continue
            extra_headers = item.get("extra_headers", {}) or {}
            if not isinstance(extra_headers, dict):
                extra_headers = {}
            profiles_out.append({
                "name": name,
                "base_url": str(item.get("base_url", "")).strip(),
                "api_key_protected": protect_secret(str(item.get("api_key", ""))),
                "model": str(item.get("model", "")).strip(),
                "api_style": str(item.get("api_style", "auto") or "auto").strip(),
                # Protect the full header map because custom providers sometimes put
                # secondary auth tokens in non-standard headers.
                "extra_headers_protected": protect_secret(json.dumps(extra_headers, ensure_ascii=False)),
                "batch_size": max(1, int(item.get("batch_size", 8) or 8)),
                "timeout_seconds": float(item.get("timeout_seconds", 60.0) or 60.0),
                "max_retries": max(0, int(item.get("max_retries", 1) or 0)),
                "max_tokens": max(0, int(item.get("max_tokens", 0) or 0)),
            })

        preprocess = settings.get("preprocess", {}) or {}
        if not isinstance(preprocess, dict):
            preprocess = {}
        payload = {
            "output_dir": str(settings.get("output_dir", "") or ""),
            "ocr_mode": "api" if settings.get("ocr_mode") == "api" else "offline",
            "selected_api_profile": str(settings.get("selected_api_profile", "") or ""),
            "api_profiles": profiles_out,
            "preprocess": {
                "mode": str(preprocess.get("mode", "auto") or "auto"),
                "brightness": float(preprocess.get("brightness", 0.0) or 0.0),
                "contrast": float(preprocess.get("contrast", 1.0) or 1.0),
                "rotation": float(preprocess.get("rotation", 0.0) or 0.0),
                "quarter_turn": int(preprocess.get("quarter_turn", 0) or 0),
                "perspective_mode": str(preprocess.get("perspective_mode", "auto") or "auto"),
                "illumination": bool(preprocess.get("illumination", True)),
                "clahe": bool(preprocess.get("clahe", True)),
                "sharpen": bool(preprocess.get("sharpen", True)),
                "denoise": bool(preprocess.get("denoise", False)),
                "resize": bool(preprocess.get("resize", True)),
            },
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    @staticmethod
    def find_profile(settings: dict[str, Any], name: str) -> dict[str, Any] | None:
        target = (name or "").strip()
        for item in settings.get("api_profiles", []) or []:
            if str(item.get("name", "")).strip() == target:
                return item
        return None
