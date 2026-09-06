from __future__ import annotations

import io
import sys
import threading
from pathlib import Path
from typing import Callable, Optional


FRIENDLY_PATTERNS = (
    ("[PREPROCESS]", "Đang làm rõ ảnh tài liệu...", 18),
    ("[LAYOUT INPUT]", "Đang phân tích bố cục trang...", 28),
    ("[LAYOUT", "Đang nhận diện các vùng nội dung...", 38),
    ("[TEXT BLOCK]", "Đang đọc nội dung văn bản...", 52),
    (" LINE ", "Đang đọc từng dòng văn bản...", 60),
    ("[FORMULA", "Đang nhận diện công thức...", 70),
    ("TABLE", "Đang xử lý bảng...", 78),
    ("[DOC_TITLE", "Đang hoàn thiện nội dung...", 84),
    ("[DOCX]", "Đang tạo file Word...", 94),
)


def friendly_status_from_log(line: str) -> tuple[str, int] | None:
    upper = line.upper()
    for token, text, progress in FRIENDLY_PATTERNS:
        if token.upper() in upper:
            return text, progress
    return None


class TeeLineWriter(io.TextIOBase):
    """Nhận stdout/stderr theo từng dòng và đẩy thẳng sang UI.

    ``log_path`` là tùy chọn. Nếu được truyền vào thì log vẫn được lưu âm thầm
    để hỗ trợ debug, nhưng giao diện không cần phải mở file .log mới xem được.
    """

    def __init__(
        self,
        log_path: Path | None = None,
        on_line: Optional[Callable[[str], None]] = None,
        passthrough=None,
    ):
        super().__init__()
        self.log_path = Path(log_path) if log_path is not None else None
        if self.log_path is not None:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.on_line = on_line
        self.passthrough = passthrough
        self._buffer = ""
        self._lock = threading.RLock()

    def writable(self) -> bool:
        return True

    def write(self, value: str) -> int:
        if not value:
            return 0

        with self._lock:
            if self.passthrough is not None:
                try:
                    self.passthrough.write(value)
                    self.passthrough.flush()
                except Exception:
                    pass

            if self.log_path is not None:
                try:
                    with self.log_path.open("a", encoding="utf-8", errors="replace") as f:
                        f.write(value)
                except Exception:
                    # Việc lưu log không được phép làm hỏng luồng OCR.
                    pass

            self._buffer += value
            while "\n" in self._buffer:
                line, self._buffer = self._buffer.split("\n", 1)
                self._emit(line.rstrip("\r"))

        return len(value)

    def flush(self) -> None:
        with self._lock:
            # Một số print không kết thúc bằng \n. Khi flush, vẫn đưa phần còn
            # lại lên UI để người dùng thấy log gần như realtime.
            if self._buffer:
                pending = self._buffer
                self._buffer = ""
                self._emit(pending.rstrip("\r"))

            if self.passthrough is not None:
                try:
                    self.passthrough.flush()
                except Exception:
                    pass

    def _emit(self, line: str) -> None:
        if self.on_line is None:
            return
        try:
            self.on_line(line)
        except Exception:
            # Callback UI không được phép làm vỡ stdout/stderr của pipeline.
            pass


class RedirectedOutput:
    def __init__(self, writer: TeeLineWriter):
        self.writer = writer
        self._stdout = None
        self._stderr = None

    def __enter__(self):
        self._stdout, self._stderr = sys.stdout, sys.stderr
        sys.stdout = self.writer
        sys.stderr = self.writer
        return self.writer

    def __exit__(self, exc_type, exc_val, exc_tb):
        try:
            self.writer.flush()
        except Exception:
            pass
        sys.stdout = self._stdout
        sys.stderr = self._stderr
        return False
