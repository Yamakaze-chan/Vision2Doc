from __future__ import annotations

import json
import os
import re
import shlex
from dataclasses import dataclass, field
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


_DATA_FLAGS = {"-d", "--data", "--data-raw", "--data-binary", "--data-ascii"}
_HEADER_FLAGS = {"-H", "--header"}
_METHOD_FLAGS = {"-X", "--request"}
_URL_FLAGS = {"--url"}


@dataclass
class CurlImportResult:
    url: str
    api_key: str = ""
    model: str = ""
    api_style: str = "auto"
    extra_headers: dict[str, str] = field(default_factory=dict)
    body: dict = field(default_factory=dict)
    name: str = ""
    warnings: list[str] = field(default_factory=list)


def _normalize_command(command: str) -> str:
    value = (command or "").strip()
    # Bash, CMD and PowerShell line continuations commonly found in copied docs.
    value = re.sub(r"\\\s*\r?\n", " ", value)
    value = re.sub(r"\^\s*\r?\n", " ", value)
    value = re.sub(r"`\s*\r?\n", " ", value)
    return value.strip()


def _shell_split(command: str) -> list[str]:
    normalized = _normalize_command(command)
    if not normalized:
        raise ValueError("cURL đang trống.")
    try:
        return shlex.split(normalized, posix=True)
    except ValueError:
        # Fallback hữu ích cho một số lệnh cURL copy từ Windows CMD có quote lẻ.
        return shlex.split(normalized, posix=False)


def _resolve_env_token(value: str) -> tuple[str, bool]:
    raw = (value or "").strip()
    patterns = [
        r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$",
        r"^\$([A-Za-z_][A-Za-z0-9_]*)$",
        r"^%([A-Za-z_][A-Za-z0-9_]*)%$",
        r"^\$env:([A-Za-z_][A-Za-z0-9_]*)$",
    ]
    for pattern in patterns:
        match = re.match(pattern, raw, flags=re.IGNORECASE)
        if not match:
            continue
        env_name = match.group(1)
        resolved = os.environ.get(env_name, "")
        return resolved, bool(resolved)
    return raw, True


def _parse_json_body(raw_body: str) -> dict:
    value = (raw_body or "").strip()
    if not value:
        return {}
    try:
        payload = json.loads(value)
        return payload if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        # Model inference still works for shell-spliced snippets that are not
        # valid JSON until shell variables are expanded.
        model_match = re.search(r'["\']model["\']\s*:\s*["\']([^"\']+)["\']', value)
        return {"model": model_match.group(1)} if model_match else {}


def _strip_key_from_url(url: str) -> tuple[str, str, bool]:
    try:
        parts = urlsplit(url)
    except Exception:
        return url, "", True
    pairs = parse_qsl(parts.query, keep_blank_values=True)
    key = ""
    key_resolved = True
    kept: list[tuple[str, str]] = []
    for name, value in pairs:
        if name.lower() == "key" and not key:
            key, key_resolved = _resolve_env_token(value)
        else:
            kept.append((name, value))
    if len(kept) == len(pairs):
        return url, key, key_resolved
    clean = urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(kept, doseq=True), parts.fragment))
    return clean, key, key_resolved


def infer_api_style(url: str, body: dict | None = None) -> str:
    lower = (url or "").lower()
    payload = body or {}
    if "/interactions" in lower or ("input" in payload and "generativelanguage.googleapis.com" in lower):
        return "gemini_interactions"
    if ":generatecontent" in lower or "contents" in payload:
        return "gemini_generate_content"
    return "openai_chat"


def _default_name(url: str, model: str, style: str) -> str:
    host = (urlsplit(url).hostname or "API").lower()
    if "generativelanguage.googleapis.com" in host:
        provider = "Gemini"
    elif "openrouter.ai" in host:
        provider = "OpenRouter"
    elif "openai.com" in host:
        provider = "OpenAI"
    else:
        provider = host.split(".")[0].title() if host else "API"
    return f"{provider} · {model}" if model else provider


def parse_curl(command: str) -> CurlImportResult:
    tokens = _shell_split(command)
    if tokens and tokens[0].lower() in {"curl", "curl.exe"}:
        tokens = tokens[1:]

    url = ""
    headers: dict[str, str] = {}
    body_raw = ""
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if token in _METHOD_FLAGS:
            i += 2
            continue
        if token in _URL_FLAGS:
            if i + 1 >= len(tokens):
                raise ValueError(f"Thiếu URL sau {token}.")
            url = tokens[i + 1]
            i += 2
            continue
        if token.startswith("--url="):
            url = token.split("=", 1)[1]
            i += 1
            continue
        if token in _HEADER_FLAGS:
            if i + 1 >= len(tokens):
                raise ValueError(f"Thiếu giá trị sau {token}.")
            raw_header = tokens[i + 1]
            if ":" in raw_header:
                name, value = raw_header.split(":", 1)
                headers[name.strip()] = value.strip()
            i += 2
            continue
        if token.startswith("--header="):
            raw_header = token.split("=", 1)[1]
            if ":" in raw_header:
                name, value = raw_header.split(":", 1)
                headers[name.strip()] = value.strip()
            i += 1
            continue
        if token in _DATA_FLAGS:
            if i + 1 >= len(tokens):
                raise ValueError(f"Thiếu JSON/body sau {token}.")
            body_raw = tokens[i + 1]
            i += 2
            continue
        matched_data_flag = next((flag for flag in _DATA_FLAGS if token.startswith(flag + "=")), None)
        if matched_data_flag:
            body_raw = token.split("=", 1)[1]
            i += 1
            continue
        if token.startswith("http://") or token.startswith("https://"):
            url = token
        i += 1

    if not url:
        raise ValueError("Không tìm thấy URL trong lệnh cURL.")

    url, url_key, url_key_resolved = _strip_key_from_url(url)
    body = _parse_json_body(body_raw)
    style = infer_api_style(url, body)
    model = str(body.get("model", "") or "").strip()

    api_key = url_key
    key_resolved = url_key_resolved
    auth_header_names: set[str] = set()
    for name, value in list(headers.items()):
        lower = name.lower()
        if lower == "x-goog-api-key":
            parsed, resolved = _resolve_env_token(value)
            api_key = parsed
            key_resolved = resolved
            auth_header_names.add(name)
        elif lower == "authorization":
            match = re.match(r"^Bearer\s+(.+)$", value, flags=re.IGNORECASE)
            if match:
                parsed, resolved = _resolve_env_token(match.group(1).strip())
                api_key = parsed
                key_resolved = resolved
                auth_header_names.add(name)

    extra_headers: dict[str, str] = {}
    for name, value in headers.items():
        if name in auth_header_names:
            continue
        if name.lower() in {"content-type", "accept", "user-agent"}:
            continue
        extra_headers[name] = value

    warnings: list[str] = []
    if not model:
        warnings.append("Không tìm thấy model trong JSON của cURL; hãy nhập model thủ công.")
    if not api_key and not key_resolved:
        warnings.append(
            "cURL đang dùng biến môi trường cho API key nhưng biến đó chưa có trên máy; "
            "hãy thay placeholder bằng key thật hoặc khai báo biến môi trường rồi nhập lại."
        )
    elif not api_key:
        warnings.append("Không tìm thấy API key trong header/query của cURL.")

    return CurlImportResult(
        url=url.strip(),
        api_key=api_key.strip(),
        model=model,
        api_style=style,
        extra_headers=extra_headers,
        body=body,
        name=_default_name(url, model, style),
        warnings=warnings,
    )
