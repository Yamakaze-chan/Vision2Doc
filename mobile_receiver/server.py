from __future__ import annotations

import html
import json
import mimetypes
import socket
import threading
import time
import uuid
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable


MAX_UPLOAD_BYTES = 120 * 1024 * 1024
_ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
_MIME_TO_EXT = {
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/bmp": ".bmp",
    "image/webp": ".webp",
}


@dataclass(frozen=True)
class ReceiverInfo:
    url: str
    receive_dir: Path
    host: str
    port: int


def _local_ip() -> str:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # UDP connect does not send packets; it lets the OS choose the active LAN interface.
        sock.connect(("8.8.8.8", 80))
        ip = sock.getsockname()[0]
        if ip and not ip.startswith("127."):
            return ip
    except OSError:
        pass
    finally:
        sock.close()

    try:
        infos = socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)
        for info in infos:
            ip = info[4][0]
            if ip and not ip.startswith("127."):
                return ip
    except OSError:
        pass
    return "127.0.0.1"


def _safe_filename(original: str, mime_type: str) -> tuple[str, str]:
    raw = Path(original or "image").name
    stem = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in Path(raw).stem).strip("_")
    stem = stem[:70] or "image"
    ext = Path(raw).suffix.lower()
    if ext == ".jpeg":
        ext = ".jpg"
    mime_ext = _MIME_TO_EXT.get((mime_type or "").lower(), "")
    if mime_ext:
        ext = mime_ext
    if ext not in _ALLOWED_EXTENSIONS:
        ext = mime_ext or ".jpg"
    unique = time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    return f"{stem}_{unique}{ext}", ext


def _upload_page(app_name: str) -> bytes:
    title = html.escape(app_name)
    page = f"""<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Gửi ảnh • {title}</title>
<style>
:root {{ color-scheme: light; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; }}
* {{ box-sizing: border-box; }}
body {{ margin: 0; background: #f6f8fc; color: #172033; }}
.wrap {{ max-width: 560px; margin: 0 auto; padding: 22px 16px 36px; }}
.card {{ background: white; border: 1px solid #e6ebf2; border-radius: 18px; padding: 22px; box-shadow: 0 8px 28px rgba(16,24,40,.06); }}
h1 {{ font-size: 24px; margin: 0 0 6px; }}
p {{ color: #667085; line-height: 1.5; margin: 0 0 18px; }}
.btn {{ width: 100%; min-height: 52px; border: 0; border-radius: 12px; padding: 13px 16px; font-size: 16px; font-weight: 700; cursor: pointer; }}
.primary {{ background: #2f6fed; color: white; }}
.secondary {{ background: #eef4ff; color: #2457c5; margin-top: 10px; }}
input[type=file] {{ display:none; }}
#status {{ margin-top: 16px; padding: 12px; border-radius: 10px; background:#f2f4f7; color:#475467; min-height: 44px; white-space: pre-wrap; }}
.small {{ font-size: 13px; color:#98a2b3; margin-top: 14px; }}
</style>
</head>
<body>
<div class="wrap"><div class="card">
<h1>Gửi ảnh sang {title}</h1>
<p>Máy tính và điện thoại cần cùng Wi‑Fi hoặc cùng điểm phát sóng. Ảnh gửi xong sẽ tự xuất hiện trong ứng dụng.</p>
<label class="btn primary" for="cameraInput">📷 Chụp ảnh</label>
<input id="cameraInput" type="file" accept="image/*" capture="environment">
<label class="btn secondary" for="libraryInput">🖼️ Chọn ảnh từ thư viện</label>
<input id="libraryInput" type="file" accept="image/*" multiple>
<div id="status">Sẵn sàng nhận ảnh.</div>
<div class="small">Ảnh từ camera sẽ được chuẩn hóa sang JPEG trước khi gửi khi trình duyệt hỗ trợ, giúp tránh lỗi định dạng HEIC/HEIF.</div>
</div></div>
<script>
const statusBox = document.getElementById('status');
const cameraInput = document.getElementById('cameraInput');
const libraryInput = document.getElementById('libraryInput');

function setStatus(text) {{ statusBox.textContent = text; }}

async function normalizeImage(file) {{
  if (!file.type || !file.type.startsWith('image/')) return file;
  try {{
    const bitmap = await createImageBitmap(file, {{ imageOrientation: 'from-image' }});
    const maxSide = 4096;
    let w = bitmap.width, h = bitmap.height;
    const scale = Math.min(1, maxSide / Math.max(w, h));
    w = Math.max(1, Math.round(w * scale));
    h = Math.max(1, Math.round(h * scale));
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    canvas.getContext('2d').drawImage(bitmap, 0, 0, w, h);
    bitmap.close?.();
    const blob = await new Promise((resolve, reject) => canvas.toBlob(b => b ? resolve(b) : reject(new Error('Không đổi được ảnh')), 'image/jpeg', 0.94));
    const base = (file.name || 'camera').replace(/[.][^.]+$/, '');
    return new File([blob], base + '.jpg', {{type:'image/jpeg', lastModified: Date.now()}});
  }} catch (e) {{
    return file;
  }}
}}

async function sendFiles(fileList) {{
  const files = Array.from(fileList || []);
  if (!files.length) return;
  setStatus(`Đang chuẩn bị ${{files.length}} ảnh...`);
  const form = new FormData();
  for (let i = 0; i < files.length; i++) {{
    setStatus(`Đang chuẩn bị ảnh ${{i + 1}}/${{files.length}}...`);
    const normalized = await normalizeImage(files[i]);
    form.append('files', normalized, normalized.name || `image_${{i + 1}}.jpg`);
  }}
  setStatus('Đang gửi sang máy tính...');
  try {{
    const response = await fetch('/upload', {{method:'POST', body: form}});
    const data = await response.json();
    if (!response.ok || !data.ok) throw new Error(data.error || `HTTP ${{response.status}}`);
    setStatus(`✓ Đã gửi ${{data.count}} ảnh thành công.\nBạn có thể tiếp tục chụp hoặc chọn thêm ảnh.`);
  }} catch (e) {{
    setStatus('✗ Gửi ảnh thất bại: ' + e.message);
  }} finally {{
    cameraInput.value = '';
    libraryInput.value = '';
  }}
}}

cameraInput.addEventListener('change', e => sendFiles(e.target.files));
libraryInput.addEventListener('change', e => sendFiles(e.target.files));
</script>
</body></html>"""
    return page.encode("utf-8")


class MobileReceiver:
    def __init__(
        self,
        project_root: Path,
        event_callback: Callable[[dict], None] | None = None,
        receive_dir: Path | None = None,
        app_name: str = "ImageToWord",
    ):
        self.project_root = Path(project_root).resolve()
        self.receive_dir = Path(receive_dir).resolve() if receive_dir else self.project_root / "received"
        self.event_callback = event_callback
        self.app_name = app_name
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._info: ReceiverInfo | None = None

    def _emit(self, payload: dict) -> None:
        callback = self.event_callback
        if callback is None:
            return
        try:
            callback(payload)
        except Exception:
            pass

    def start(self) -> ReceiverInfo:
        if self._server is not None and self._info is not None:
            return self._info
        self.receive_dir.mkdir(parents=True, exist_ok=True)
        owner = self
        page = _upload_page(self.app_name)

        class Handler(BaseHTTPRequestHandler):
            server_version = "ImageToWordReceiver/2.0"

            def log_message(self, format, *args):
                return

            def _json(self, status: int, payload: dict):
                raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                if self.path.split("?", 1)[0] != "/":
                    self.send_error(404)
                    return
                owner._emit({"type": "client_connected", "address": self.client_address[0]})
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(page)

            def do_POST(self):
                if self.path.split("?", 1)[0] != "/upload":
                    self.send_error(404)
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                except ValueError:
                    length = 0
                if length <= 0:
                    self._json(400, {"ok": False, "error": "Không có dữ liệu upload."})
                    return
                if length > MAX_UPLOAD_BYTES:
                    self._json(413, {"ok": False, "error": "Tổng dung lượng ảnh quá lớn."})
                    return

                content_type = self.headers.get("Content-Type", "")
                if "multipart/form-data" not in content_type.lower():
                    self._json(415, {"ok": False, "error": "Định dạng upload không được hỗ trợ."})
                    return

                owner._emit({"type": "upload_started", "address": self.client_address[0]})
                try:
                    body = self.rfile.read(length)
                    pseudo_message = (
                        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
                    )
                    message = BytesParser(policy=policy.default).parsebytes(pseudo_message)
                    saved: list[str] = []
                    for part in message.iter_parts():
                        filename = part.get_filename()
                        if not filename:
                            continue
                        mime = (part.get_content_type() or "").lower()
                        ext = Path(filename).suffix.lower()
                        if ext == ".jpeg":
                            ext = ".jpg"
                        if not mime.startswith("image/") and ext not in _ALLOWED_EXTENSIONS:
                            continue
                        data = part.get_payload(decode=True) or b""
                        if not data:
                            continue
                        safe_name, _ = _safe_filename(filename, mime)
                        target = owner.receive_dir / safe_name
                        target.write_bytes(data)
                        saved.append(str(target))

                    if not saved:
                        raise ValueError("Không có ảnh hợp lệ trong dữ liệu gửi lên.")
                    owner._emit({"type": "files_received", "paths": saved, "address": self.client_address[0]})
                    self._json(200, {"ok": True, "count": len(saved), "paths": [Path(p).name for p in saved]})
                except Exception as exc:
                    owner._emit({"type": "upload_error", "error": str(exc), "address": self.client_address[0]})
                    self._json(400, {"ok": False, "error": str(exc)})

        self._server = ThreadingHTTPServer(("0.0.0.0", 0), Handler)
        self._server.daemon_threads = True
        port = int(self._server.server_address[1])
        host = _local_ip()
        self._info = ReceiverInfo(
            url=f"http://{host}:{port}/",
            receive_dir=self.receive_dir,
            host=host,
            port=port,
        )
        self._thread = threading.Thread(target=self._server.serve_forever, name="mobile-receiver", daemon=True)
        self._thread.start()
        return self._info

    def stop(self) -> None:
        server = self._server
        self._server = None
        self._info = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        self._emit({"type": "server_stopped"})
