from __future__ import annotations

import base64
import hashlib
import json
import threading
import time
from dataclasses import dataclass, field
from typing import Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import cv2
import numpy as np


@dataclass
class AIOCRConfig:
    """Cấu hình OCR AI cho OpenAI-compatible và Gemini REST.

    Provider không bị hard-code. Người dùng desktop có thể nhập thủ công hoặc
    import cURL để app tự nhận endpoint, API key, model và kiểu request.
    API key chỉ sống trong object ở RAM, trừ khi app bên ngoài chủ động lưu nó.

    ``max_tokens <= 0`` nghĩa là không gửi giới hạn output token. Đây là mặc
    định để tương thích tốt với router động/reasoning model (ví dụ
    ``openrouter/free``), nơi một giới hạn quá nhỏ có thể bị reasoning dùng hết
    trước khi model sinh ``message.content``.
    """

    enabled: bool = False
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout_seconds: float = 60.0
    max_retries: int = 1
    max_tokens: int = 0
    batch_size: int = 8
    batch_line_height: int = 56
    batch_max_width: int = 1600
    extra_headers: dict[str, str] = field(default_factory=dict)
    api_style: str = "auto"
    log_requests: bool = True

    def resolved_api_style(self) -> str:
        explicit = (self.api_style or "auto").strip().lower()
        if explicit in {"openai_chat", "gemini_interactions", "gemini_generate_content"}:
            return explicit
        value = (self.base_url or "").strip().lower()
        if "/interactions" in value:
            return "gemini_interactions"
        if ":generatecontent" in value:
            return "gemini_generate_content"
        return "openai_chat"

    def endpoint_url(self) -> str:
        value = (self.base_url or "").strip().rstrip("/")
        if not value:
            return ""
        lower = value.lower()
        # cURL import stores the exact endpoint. Keep known complete endpoints intact.
        if lower.endswith("/chat/completions") or "/interactions" in lower or ":generatecontent" in lower:
            return value
        if self.resolved_api_style() == "openai_chat":
            return value + "/chat/completions"
        return value

    def validate(self) -> None:
        if not self.enabled:
            return
        if not self.base_url.strip():
            raise ValueError("Chưa nhập Base URL cho AI OCR.")
        if not self.api_key.strip():
            raise ValueError("Chưa nhập API Key cho AI OCR.")
        if not self.model.strip():
            raise ValueError("Chưa nhập model cho AI OCR.")
        if not self.base_url.strip().lower().startswith(("http://", "https://")):
            raise ValueError("Base URL phải bắt đầu bằng http:// hoặc https://")

    def public_dict(self) -> dict:
        key = self.api_key.strip()
        if not key:
            masked = ""
        elif len(key) <= 8:
            masked = "*" * len(key)
        else:
            masked = key[:4] + "..." + key[-4:]
        return {
            "enabled": self.enabled,
            "base_url": self.base_url,
            "endpoint": self.endpoint_url(),
            "model": self.model,
            "api_style": self.resolved_api_style(),
            "api_key_masked": masked,
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "max_tokens": self.max_tokens,
            "batch_size": self.batch_size,
        }


class CompatibleVisionOCR:
    """OCR text-line qua OpenAI-compatible hoặc Gemini REST.

    - OpenAI-compatible dùng Chat Completions.
    - Gemini hỗ trợ Interactions API và generateContent.
    - Request chính dùng JSON hoàn chỉnh; SSE vẫn được parse cho gateway cũ.
    - Nếu request lỗi hoặc không có content, ``recognize`` trả ``None`` để
      caller fallback sang VietOCR.
    - Không phụ thuộc package ``openai``.
    """

    # Prompt rất ngắn vì crop đã chỉ chứa đúng một dòng chữ.
    # Mục tiêu: giảm input text token lặp lại trên hàng chục/hàng trăm request.
    OCR_PROMPT = (
        "OCR verbatim. Preserve Vietnamese diacritics, case, spacing and punctuation. "
        "Output text only."
    )

    BATCH_PROMPT = (
        "OCR the {count} text strips top-to-bottom. Return exactly {count} lines, "
        "one transcription per strip. Verbatim; preserve Vietnamese diacritics, "
        "case, spacing and punctuation. No numbering or commentary."
    )


    TEST_PROMPT = (
        "This is a vision OCR connection test. Read the text in the attached "
        "image exactly. Return only the visible text and nothing else."
    )

    def __init__(self, config: Optional[AIOCRConfig] = None):
        self.config = config or AIOCRConfig()
        self._cache: dict[str, str] = {}
        self._lock = threading.Lock()
        self.calls = 0
        self.cache_hits = 0
        self.failures = 0
        self.lines_via_ai = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.reported_cost = 0.0

    def update_config(self, config: AIOCRConfig) -> None:
        with self._lock:
            self.config = config
            self._cache.clear()
            self.calls = 0
            self.cache_hits = 0
            self.failures = 0
            self.lines_via_ai = 0
            self.prompt_tokens = 0
            self.completion_tokens = 0
            self.reasoning_tokens = 0
            self.reported_cost = 0.0

    @staticmethod
    def _resize_line_for_batch(
        image_bgr: np.ndarray,
        target_height: int = 56,
        max_width: int = 1600,
    ) -> np.ndarray:
        """Chuẩn hóa line crop cho contact-sheet nhưng không làm chữ quá nhỏ."""
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Crop batch OCR đang rỗng.")
        h, w = image_bgr.shape[:2]
        if h <= 0 or w <= 0:
            raise ValueError("Crop batch OCR không hợp lệ.")

        target_height = max(32, int(target_height))
        scale = target_height / float(h)
        new_w = max(1, int(round(w * scale)))
        new_h = target_height
        if new_w > max_width:
            scale2 = max_width / float(new_w)
            new_w = max_width
            new_h = max(24, int(round(new_h * scale2)))

        if new_w == w and new_h == h:
            return image_bgr.copy()
        interpolation = cv2.INTER_AREA if new_w < w or new_h < h else cv2.INTER_CUBIC
        return cv2.resize(image_bgr, (new_w, new_h), interpolation=interpolation)

    @classmethod
    def _make_contact_sheet(
        cls,
        images: list[np.ndarray],
        target_height: int = 56,
        max_width: int = 1600,
    ) -> np.ndarray:
        """Ghép nhiều text-line thành *một* ảnh để giảm fixed vision overhead/request."""
        if not images:
            raise ValueError("Batch OCR không có ảnh.")
        strips = [
            cls._resize_line_for_batch(img, target_height=target_height, max_width=max_width)
            for img in images
        ]
        width = max(img.shape[1] for img in strips)
        gap = 5
        total_h = sum(img.shape[0] for img in strips) + gap * (len(strips) - 1)
        sheet = np.full((total_h, width, 3), 255, dtype=np.uint8)
        y = 0
        for idx, img in enumerate(strips):
            if img.ndim == 2:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            h, w = img.shape[:2]
            sheet[y:y+h, 0:w] = img
            y += h
            if idx + 1 < len(strips):
                # Separator rất nhạt, không có số thứ tự để model không OCR nhầm ID.
                cv2.line(sheet, (0, y + gap // 2), (width - 1, y + gap // 2), (230, 230, 230), 1)
                y += gap
        return sheet

    @staticmethod
    def _encode_png(image_bgr: np.ndarray) -> tuple[bytes, str]:
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Crop gửi AI OCR đang rỗng.")
        ok, encoded = cv2.imencode(".png", image_bgr)
        if not ok:
            raise RuntimeError("Không thể encode crop OCR thành PNG.")
        raw = encoded.tobytes()
        data_url = "data:image/png;base64," + base64.b64encode(raw).decode("ascii")
        return raw, data_url

    @staticmethod
    def _clean_output(value: str | None) -> str:
        text = str(value or "").strip()
        if not text:
            return ""
        if text.startswith("```") and text.endswith("```"):
            lines = text.splitlines()
            if len(lines) >= 3:
                text = "\n".join(lines[1:-1]).strip()
        text = " ".join(part.strip() for part in text.splitlines() if part.strip())
        if len(text) >= 2 and text[0] == text[-1] and text[0] in {'"', "'"}:
            text = text[1:-1].strip()
        return text

    @staticmethod
    def _content_to_text(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str):
                        parts.append(text)
                    elif isinstance(text, dict):
                        value = text.get("value")
                        if isinstance(value, str):
                            parts.append(value)
            return " ".join(parts)
        return str(content or "")

    @classmethod
    def _extract_content(cls, payload: dict) -> str:
        """Đọc text từ OpenAI-compatible, Gemini Interactions và generateContent."""
        # Gemini Interactions (schema mới): steps -> model_output -> content[].text
        steps = payload.get("steps") or []
        if isinstance(steps, list):
            parts: list[str] = []
            for step in steps:
                if not isinstance(step, dict) or step.get("type") != "model_output":
                    continue
                for item in step.get("content") or []:
                    if isinstance(item, dict) and item.get("type") == "text":
                        text = item.get("text")
                        if isinstance(text, str) and text:
                            parts.append(text)
            if parts:
                return "\n".join(parts)

        # Một số Interactions preview cũ từng trả outputs.
        outputs = payload.get("outputs") or []
        if isinstance(outputs, list):
            parts = []
            for output in outputs:
                if not isinstance(output, dict):
                    continue
                content = output.get("content") or []
                text = cls._content_to_text(content)
                if text:
                    parts.append(text)
            if parts:
                return "\n".join(parts)

        # Gemini generateContent.
        candidates = payload.get("candidates") or []
        if isinstance(candidates, list) and candidates:
            candidate = candidates[0] or {}
            content = candidate.get("content") or {}
            if isinstance(content, dict):
                parts = []
                for part in content.get("parts") or []:
                    if isinstance(part, dict):
                        text = part.get("text")
                        if isinstance(text, str) and text:
                            parts.append(text)
                if parts:
                    return "\n".join(parts)

        # OpenAI-compatible Chat Completions.
        choices = payload.get("choices") or []
        if choices:
            choice = choices[0] or {}
            message = choice.get("message") or {}
            content = cls._content_to_text(message.get("content", ""))
            if content:
                return content

            delta = choice.get("delta") or {}
            content = cls._content_to_text(delta.get("content", ""))
            if content:
                return content
            text = choice.get("text")
            if isinstance(text, str) and text:
                return text

        output_text = payload.get("output_text")
        if isinstance(output_text, str) and output_text:
            return output_text

        error = payload.get("error")
        if error:
            raise RuntimeError(f"AI API trả lỗi: {error}")
        return ""

    def _record_usage(self, payload: dict, line_count: int = 1) -> None:
        usage = payload.get("usage") or payload.get("usageMetadata") or payload.get("usage_metadata") or {}
        if not isinstance(usage, dict):
            usage = {}
        prompt = (
            usage.get("prompt_tokens", usage.get("input_tokens", 0))
            or usage.get("promptTokenCount", usage.get("prompt_token_count", 0))
            or 0
        )
        completion = (
            usage.get("completion_tokens", usage.get("output_tokens", 0))
            or usage.get("candidatesTokenCount", usage.get("candidates_token_count", 0))
            or usage.get("total_output_tokens", 0)
            or 0
        )
        details = usage.get("completion_tokens_details") or usage.get("output_tokens_details") or {}
        reasoning = (
            usage.get("thoughtsTokenCount", usage.get("thoughts_token_count", 0))
            or usage.get("reasoning_tokens", 0)
            or 0
        )
        if not reasoning and isinstance(details, dict):
            reasoning = details.get("reasoning_tokens", details.get("reasoning", 0)) or 0
        cost = usage.get("cost", 0) or 0
        with self._lock:
            self.calls += 1
            self.lines_via_ai += max(0, int(line_count))
            try:
                self.prompt_tokens += int(prompt)
                self.completion_tokens += int(completion)
                self.reasoning_tokens += int(reasoning)
                self.reported_cost += float(cost)
            except (TypeError, ValueError):
                pass

    @staticmethod
    def _data_url_base64(data_url: str) -> str:
        return data_url.split(",", 1)[1] if "," in data_url else data_url

    def _request_body(self, data_url: str, prompt: str) -> dict:
        style = self.config.resolved_api_style()
        model = self.config.model.strip()
        if style == "gemini_interactions":
            return {
                "model": model,
                "input": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image",
                        "mime_type": "image/png",
                        "data": self._data_url_base64(data_url),
                    },
                ],
            }

        if style == "gemini_generate_content":
            return {
                "contents": [
                    {
                        "role": "user",
                        "parts": [
                            {"text": prompt},
                            {
                                "inlineData": {
                                    "mimeType": "image/png",
                                    "data": self._data_url_base64(data_url),
                                }
                            },
                        ],
                    }
                ]
            }

        body = {
            "model": model,
            "stream": False,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        if int(self.config.max_tokens or 0) > 0:
            body["max_tokens"] = int(max(16, self.config.max_tokens))

        if "openrouter.ai" in (self.config.base_url or "").lower():
            body["usage"] = {"include": True}
        return body

    @classmethod
    def _parse_sse(cls, raw_text: str) -> dict:
        """Gộp OpenAI-compatible SSE chunks thành một payload non-stream."""
        parts: list[str] = []
        model = ""
        finish_reason = None
        last_error = None
        seen_event = False

        for raw_line in raw_text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if line.startswith("data:"):
                line = line[5:].strip()
            else:
                # Không phải SSE data line.
                continue

            if line == "[DONE]":
                seen_event = True
                break
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue

            seen_event = True
            if chunk.get("error"):
                last_error = chunk.get("error")
            if chunk.get("model"):
                model = str(chunk.get("model"))

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            content = cls._content_to_text(delta.get("content", ""))
            if content:
                parts.append(content)
            if choice.get("finish_reason") is not None:
                finish_reason = choice.get("finish_reason")

        if not seen_event:
            raise json.JSONDecodeError("Không tìm thấy SSE data event", raw_text, 0)
        if last_error and not parts:
            raise RuntimeError(f"AI API stream trả lỗi: {last_error}")

        return {
            "model": model,
            "choices": [
                {
                    "message": {"role": "assistant", "content": "".join(parts)},
                    "finish_reason": finish_reason,
                }
            ],
        }

    @classmethod
    def _decode_response(cls, response_bytes: bytes, content_type: str = "") -> dict:
        raw_text = response_bytes.decode("utf-8", errors="replace").strip()
        if not raw_text:
            return {}

        is_sse = "text/event-stream" in (content_type or "").lower()
        if not is_sse:
            try:
                payload = json.loads(raw_text)
                if isinstance(payload, dict):
                    return payload
            except json.JSONDecodeError:
                pass

        # Fallback: một số gateway trả SSE nhưng Content-Type không chuẩn.
        return cls._parse_sse(raw_text)

    def _post(self, body: dict) -> dict:
        self.config.validate()
        encoded_body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "img2word-ai-ocr/2.2",
        }
        style = self.config.resolved_api_style()
        extra_lower = {str(key).lower() for key in (self.config.extra_headers or {})}
        if style in {"gemini_interactions", "gemini_generate_content"}:
            if "x-goog-api-key" not in extra_lower and self.config.api_key.strip():
                headers["x-goog-api-key"] = self.config.api_key.strip()
        elif "authorization" not in extra_lower:
            headers["Authorization"] = f"Bearer {self.config.api_key.strip()}"

        for key, value in (self.config.extra_headers or {}).items():
            if key and value is not None:
                headers[str(key)] = str(value)

        attempts = max(1, int(self.config.max_retries) + 1)
        last_error: Optional[Exception] = None
        for attempt in range(attempts):
            try:
                request = Request(
                    self.config.endpoint_url(),
                    data=encoded_body,
                    headers=headers,
                    method="POST",
                )
                with urlopen(request, timeout=float(self.config.timeout_seconds)) as response:
                    response_bytes = response.read()
                    content_type = response.headers.get("Content-Type", "")
                return self._decode_response(response_bytes, content_type)
            except HTTPError as exc:
                try:
                    detail = exc.read().decode("utf-8", errors="replace")[:1200]
                except Exception:
                    detail = ""
                last_error = RuntimeError(
                    f"HTTP {exc.code}" + (f": {detail}" if detail else "")
                )
            except (URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_error = exc
            except Exception as exc:
                last_error = exc

            if attempt + 1 < attempts:
                time.sleep(min(1.5, 0.35 * (attempt + 1)))

        raise last_error or RuntimeError("AI OCR request thất bại.")

    def recognize(self, image_bgr: np.ndarray) -> Optional[str]:
        if not self.config.enabled:
            return None
        try:
            self.config.validate()
            raw, data_url = self._encode_png(image_bgr)
            cache_key = hashlib.sha256(
                raw
                + self.config.endpoint_url().encode("utf-8")
                + self.config.model.encode("utf-8")
            ).hexdigest()

            with self._lock:
                if cache_key in self._cache:
                    self.cache_hits += 1
                    return self._cache[cache_key]

            payload = self._post(self._request_body(data_url, self.OCR_PROMPT))
            text = self._clean_output(self._extract_content(payload))
            self._record_usage(payload, line_count=1)
            with self._lock:
                self._cache[cache_key] = text

            if not text:
                # Blank không được xem là lỗi chết app: caller sẽ fallback VietOCR.
                if self.config.log_requests:
                    selected_model = payload.get("model") or self.config.model
                    finish = ((payload.get("choices") or [{}])[0] or {}).get("finish_reason")
                    suffix = f", finish_reason={finish}" if finish is not None else ""
                    print(
                        "  [AI OCR] ⚠ API trả content rỗng "
                        f"(model={selected_model}{suffix}); fallback VietOCR."
                    )
                return None
            return text
        except Exception as exc:
            with self._lock:
                self.failures += 1
            if self.config.log_requests:
                # Không log API key hoặc request headers.
                print(f"  [AI OCR] ⚠ {type(exc).__name__}: {exc}")
            return None

    def recognize_batch(self, images_bgr: list[np.ndarray]) -> Optional[list[str]]:
        """OCR nhiều text-line bằng một request.

        Dùng contact-sheet một ảnh để giảm số request và fixed image overhead.
        Nếu model không trả đúng số dòng, trả None để caller fallback offline;
        không retry từng line bằng API vì mục tiêu của mode này là tiết kiệm token.
        """
        if not self.config.enabled:
            return None
        if not images_bgr:
            return []
        if len(images_bgr) == 1:
            value = self.recognize(images_bgr[0])
            return [value or ""] if value is not None else None

        try:
            self.config.validate()
            sheet = self._make_contact_sheet(
                images_bgr,
                target_height=self.config.batch_line_height,
                max_width=self.config.batch_max_width,
            )
            raw, data_url = self._encode_png(sheet)
            prompt = self.BATCH_PROMPT.format(count=len(images_bgr))
            payload = self._post(self._request_body(data_url, prompt))
            raw_text = self._extract_content(payload)
            text = str(raw_text or "").strip()
            if text.startswith("```") and text.endswith("```"):
                lines0 = text.splitlines()
                if len(lines0) >= 3:
                    text = "\n".join(lines0[1:-1]).strip()

            lines = [line.rstrip("\r") for line in text.split("\n")]
            # Bỏ blank đầu/cuối do model format, nhưng giữ blank ở giữa nếu có.
            while lines and not lines[0].strip():
                lines.pop(0)
            while lines and not lines[-1].strip():
                lines.pop()

            if len(lines) != len(images_bgr):
                if self.config.log_requests:
                    print(
                        "  [AI OCR BATCH] ⚠ Sai số dòng "
                        f"({len(lines)}/{len(images_bgr)}); fallback VietOCR cho batch."
                    )
                self._record_usage(payload, line_count=0)
                return None

            cleaned = [self._clean_output(line) for line in lines]
            self._record_usage(payload, line_count=len(cleaned))

            # Cache theo từng crop để nếu bbox bị gọi lại (title fallback/debug) không tốn API.
            for img, value in zip(images_bgr, cleaned):
                raw_i, _ = self._encode_png(img)
                key = hashlib.sha256(
                    raw_i
                    + self.config.endpoint_url().encode("utf-8")
                    + self.config.model.encode("utf-8")
                ).hexdigest()
                with self._lock:
                    self._cache[key] = value

            if self.config.log_requests:
                selected_model = payload.get("model") or self.config.model
                print(
                    f"  [AI OCR BATCH] ✓ {len(cleaned)} dòng / 1 request "
                    f"(model={selected_model})"
                )
            return cleaned
        except Exception as exc:
            with self._lock:
                self.failures += 1
            if self.config.log_requests:
                print(f"  [AI OCR BATCH] ⚠ {type(exc).__name__}: {exc}")
            return None

    def test_connection(self) -> tuple[bool, str]:
        """Test auth/endpoint/model và *thực sự* kiểm tra image input."""
        try:
            self.config.validate()

            # Dùng ảnh có chữ thật thay vì ảnh trắng 16x16; nhờ vậy test xác nhận
            # model đã nhìn thấy image chứ không chỉ xác nhận HTTP 200.
            canvas = np.full((96, 420, 3), 255, dtype=np.uint8)
            cv2.putText(
                canvas,
                "OCR TEST 123",
                (18, 62),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.25,
                (0, 0, 0),
                2,
                cv2.LINE_AA,
            )
            _, data_url = self._encode_png(canvas)
            payload = self._post(self._request_body(data_url, self.TEST_PROMPT))
            text = self._clean_output(self._extract_content(payload))
            selected_model = str(payload.get("model") or self.config.model)

            if not text:
                choice = ((payload.get("choices") or [{}])[0] or {})
                finish = choice.get("finish_reason")
                detail = f"; finish_reason={finish}" if finish is not None else ""
                return False, (
                    "Endpoint/auth hợp lệ nhưng model không trả text "
                    f"(model={selected_model}{detail}). Hãy thử lại hoặc chọn "
                    "một model vision cụ thể."
                )

            normalized = "".join(ch.upper() for ch in text if ch.isalnum())
            expected = "OCRTEST123"
            if expected not in normalized:
                return False, (
                    "API có trả text nhưng test vision chưa đạt. "
                    f"Model={selected_model}; phản hồi={text[:160]!r}"
                )

            return True, f"Kết nối + vision thành công. Model thực tế: {selected_model}"
        except Exception as exc:
            return False, f"{type(exc).__name__}: {exc}"

    def stats(self) -> dict:
        data = self.config.public_dict()
        data.update(
            {
                "calls": self.calls,
                "cache_hits": self.cache_hits,
                "failures": self.failures,
                "lines_via_ai": self.lines_via_ai,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "reported_cost": self.reported_cost,
            }
        )
        return data
