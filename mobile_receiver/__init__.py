from __future__ import annotations

import html
import io
import os
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_ALLOWED_MIME = {"image/jpeg", "image/png", "image/bmp", "image/webp"}
_MAX_UPLOAD_BYTES = 120 * 1024 * 1024


@dataclass(frozen=True)
class ReceiverInfo:
    url: str
    receive_dir: Path
    host: str
    port: int


def _local_ip() -> str:
    """Best-effort LAN address without sending application data."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()

    try:
        for candidate in socket.gethostbyname_ex(socket.gethostname())[2]:
            if candidate and not candidate.startswith("127."):
                return candidate
    except OSError:
        pass
    return "127.0.0.1"


def _safe_image_name(filename: str, content_type: str) -> str:
    original = Path(filename or "image").name
    stem = "".join(ch for ch in Path(original).stem if ch.isalnum() or ch in "-_ ").strip()
    stem = stem[:60] or "image"
    ext = Path(original).suffix.lower()
    if ext not in _ALLOWED_EXTENSIONS:
        ext = {
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/bmp": ".bmp",
            "image/webp": ".webp",
        }.get(content_type.lower(), ".jpg")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    return f"{stem}_{stamp}_{uuid.uuid4().hex[:6]}{ext}"


def _upload_page(app_name: str, message: str = "") -> bytes:
    safe_name = html.escape(app_name)
    safe_message = html.escape(message)
    body = f"""<!doctype html>
<html lang="vi"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<title>{safe_name}</title>
<style>
*{{box-sizing:border-box}}body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:0;background:#f6f8fb;color:#172033}}
main{{max-width:560px;margin:0 auto;padding:28px 18px}}.card{{background:#fff;border:1px solid #e5e9f0;border-radius:20px;padding:22px;box-shadow:0 10px 32px #17203312}}
h1{{font-size:24px;margin:0 0 8px}}p{{line-height:1.5;color:#667085}}input{{display:block;width:100%;padding:16px;border:1px dashed #98a2b3;border-radius:14px;background:#f9fafb}}
button{{width:100%;margin-top:14px;padding:14px 18px;border:0;border-radius:12px;background:#2563eb;color:white;font-weight:700;font-size:16px}}.ok{{background:#ecfdf3;color:#067647;border-radius:10px;padding:10px 12px;margin-bottom:14px}}
small{{display:block;margin-top:14px;color:#98a2b3}}
</style></head><body><main><div class="card"><h1>Gửi ảnh tới {safe_name}</h1>
<p>Chọn ảnh trong thư viện hoặc chụp trực tiếp bằng camera. Có thể chọn nhiều ảnh cùng lúc.</p>
{f'<div class="ok">{safe_message}</div>' if safe_message else ''}
<form method="post" enctype="multipart/form-data">
<label><strong>Chọn từ thư viện</strong></label><input name="images" type="file" accept="image/*" multiple>
<p style="text-align:center;margin:10px 0">hoặc</p>
<label><strong>Chụp ảnh mới</strong></label><input name="images" type="file" accept="image/*" capture="environment">
<button type="submit">Gửi ảnh</button></form><small>Điện thoại và máy tính cần ở cùng mạng Wi‑Fi.</small></div></main></body></html>"""
    return body.encode("utf-8")


class MobileReceiver:
    def __init__(
        self,
        project_root: Path,
        receive_dir: Path,
        app_name: str = "ImageToWord",
        event_callback: Callable[[dict], None] | None = None,
        host: str = "0.0.0.0",
        port: int = 0,
    ):
        self.project_root = Path(project_root).resolve()
        self.receive_dir = Path(receive_dir).resolve()
        self.app_name = str(app_name or "ImageToWord")
        self.event_callback = event_callback or (lambda payload: None)
        self.host = host
        self.port = int(port)
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def _emit(self, event_type: str, **payload) -> None:
        try:
            self.event_callback({"type": event_type, **payload})
        except Exception:
            # A UI callback must never be allowed to crash the HTTP server.
            pass

    def start(self) -> ReceiverInfo:
        if self._server is not None:
            host, port = self._server.server_address[:2]
            lan_ip = _local_ip()
            return ReceiverInfo(f"http://{lan_ip}:{port}/", self.receive_dir, str(host), int(port))

        self.receive_dir.mkdir(parents=True, exist_ok=True)
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "ImageToWordReceiver/1.0"

            def log_message(self, fmt: str, *args) -> None:
                return

            def _send_html(self, content: bytes, status: int = 200) -> None:
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(content)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(content)

            def do_GET(self) -> None:
                if urlparse(self.path).path not in {"/", "/index.html"}:
                    self.send_error(404)
                    return
                receiver._emit("client_connected", address=self.client_address[0])
                self._send_html(_upload_page(receiver.app_name))

            def do_POST(self) -> None:
                if urlparse(self.path).path != "/":
                    self.send_error(404)
                    return

                try:
                    content_length = int(self.headers.get("Content-Length", "0") or 0)
                except ValueError:
                    content_length = 0
                if content_length <= 0 or content_length > _MAX_UPLOAD_BYTES:
                    self._send_html(_upload_page(receiver.app_name, "Kích thước upload không hợp lệ."), status=413)
                    return

                content_type = self.headers.get("Content-Type", "")
                if "multipart/form-data" not in content_type.lower():
                    self._send_html(_upload_page(receiver.app_name, "Định dạng upload không được hỗ trợ."), status=400)
                    return

                receiver._emit("upload_started", address=self.client_address[0])
                try:
                    body = self.rfile.read(content_length)
                    # email.parser handles multipart boundaries correctly and is
                    # available on Python 3.10+ (unlike deprecated cgi in 3.13).
                    raw = (
                        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8")
                        + body
                    )
                    message = BytesParser(policy=default).parsebytes(raw)
                    saved: list[str] = []
                    for part in message.iter_parts() if message.is_multipart() else []:
                        if part.get_content_disposition() != "form-data":
                            continue
                        filename = part.get_filename()
                        if not filename:
                            continue
                        mime = str(part.get_content_type() or "").lower()
                        payload = part.get_payload(decode=True) or b""
                        ext = Path(filename).suffix.lower()
                        if not payload or (not mime.startswith("image/") and ext not in _ALLOWED_EXTENSIONS):
                            continue

                        if ext in _ALLOWED_EXTENSIONS or mime in _ALLOWED_MIME:
                            target = receiver.receive_dir / _safe_image_name(filename, mime)
                            target.write_bytes(payload)
                        else:
                            # Some phone browsers send camera captures with an
                            # unusual/no extension. If Pillow can decode it,
                            # normalize to JPEG so the desktop OCR pipeline can
                            # consume it with OpenCV. HEIC still requires a
                            # Pillow HEIF plugin on the machine; otherwise this
                            # item is skipped cleanly instead of corrupting input.
                            try:
                                from PIL import Image
                                image = Image.open(io.BytesIO(payload)).convert("RGB")
                                normalized_name = str(Path(filename).with_suffix(".jpg"))
                                target = receiver.receive_dir / _safe_image_name(normalized_name, "image/jpeg")
                                image.save(target, format="JPEG", quality=94)
                            except Exception:
                                continue
                        saved.append(str(target))

                    if not saved:
                        receiver._emit("upload_error", error="Không có ảnh hợp lệ")
                        self._send_html(_upload_page(receiver.app_name, "Không tìm thấy ảnh hợp lệ. Hãy thử chọn ảnh khác."), status=400)
                        return

                    receiver._emit("files_received", paths=saved)
                    self._send_html(_upload_page(receiver.app_name, f"Đã nhận {len(saved)} ảnh. Bạn có thể gửi thêm."))
                except Exception as exc:
                    receiver._emit("upload_error", error=str(exc))
                    self._send_html(_upload_page(receiver.app_name, f"Upload thất bại: {exc}"), status=500)

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._server.daemon_threads = True
        actual_port = int(self._server.server_address[1])
        self._thread = threading.Thread(target=self._server.serve_forever, name="img2word-mobile-receiver", daemon=True)
        self._thread.start()

        lan_ip = _local_ip()
        return ReceiverInfo(
            url=f"http://{lan_ip}:{actual_port}/",
            receive_dir=self.receive_dir,
            host=lan_ip,
            port=actual_port,
        )

    def stop(self) -> None:
        server = self._server
        self._server = None
        if server is not None:
            try:
                server.shutdown()
            finally:
                server.server_close()
        thread = self._thread
        self._thread = None
        if thread and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.5)
        self._emit("server_stopped")


__all__ = ["MobileReceiver", "ReceiverInfo"]
