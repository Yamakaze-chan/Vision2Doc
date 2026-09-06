from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import ImageTk

from .styles import MUTED, configure_styles
from .utils import open_path


class MobileReceiverDialog:
    def __init__(
        self,
        master: tk.Tk,
        project_root: Path,
        event_queue,
        app_name: str = "Img2Word",
        receive_dir: Path | None = None,
    ):
        self.app_name = app_name
        self.master = master
        self.project_root = Path(project_root).resolve()
        self.event_queue = event_queue
        self.receive_dir = Path(receive_dir).resolve() if receive_dir else self.project_root / "received"
        self.receiver: object | None = None
        self.info = None
        self._photo = None
        self._closed = False

        self.window = tk.Toplevel(master)
        self.window.title(f"Nhận ảnh từ điện thoại • {self.app_name}")
        self.window.geometry("650x660")
        self.window.minsize(580, 590)
        self.window.transient(master)
        self.window.protocol("WM_DELETE_WINDOW", self.close)
        configure_styles(self.window)

        self.status_var = tk.StringVar(value="Đang chuẩn bị kết nối...")
        self.url_var = tk.StringVar(value="")
        self.connection_var = tk.StringVar(value="● Đang chờ điện thoại kết nối")
        self.received_var = tk.StringVar(value="0 ảnh đã nhận")
        self.folder_var = tk.StringVar(value="")

        self._build_ui()
        self._start_receiver()

    @property
    def is_open(self) -> bool:
        try:
            return bool(self.window.winfo_exists())
        except tk.TclError:
            return False

    def focus(self) -> None:
        if self.is_open:
            self.window.deiconify()
            self.window.lift()
            self.window.focus_force()

    def _build_ui(self) -> None:
        outer = ttk.Frame(self.window, style="App.TFrame", padding=(22, 20))
        outer.pack(fill="both", expand=True)

        ttk.Label(outer, text="Nhận ảnh từ điện thoại", style="Title.TLabel").pack(anchor="w")
        ttk.Label(
            outer,
            text="Điện thoại và máy tính cần ở cùng Wi‑Fi hoặc cùng điểm phát sóng.",
            style="Subtitle.TLabel",
        ).pack(anchor="w", pady=(4, 16))

        card = ttk.Frame(outer, style="Card.TFrame", padding=18)
        card.pack(fill="both", expand=True)

        self.qr_label = tk.Label(
            card,
            text="Đang tạo QR...",
            bg="white",
            fg=MUTED,
            width=30,
            height=14,
            anchor="center",
        )
        self.qr_label.pack(pady=(0, 12))

        ttk.Label(card, textvariable=self.connection_var, style="CardTitle.TLabel").pack()
        ttk.Label(card, textvariable=self.received_var, style="Muted.TLabel").pack(pady=(4, 12))

        ttk.Label(card, text="Địa chỉ trên điện thoại", style="Muted.TLabel").pack(anchor="w")
        url_row = ttk.Frame(card, style="Card.TFrame")
        url_row.pack(fill="x", pady=(5, 10))
        url_row.columnconfigure(0, weight=1)
        entry = ttk.Entry(url_row, textvariable=self.url_var, state="readonly")
        entry.grid(row=0, column=0, sticky="ew")
        ttk.Button(url_row, text="Sao chép", style="Secondary.TButton", command=self._copy_url).grid(row=0, column=1, padx=(8, 0))

        ttk.Label(
            card,
            text="Quét QR bằng Camera trên iPhone/Android. Không cần Zalo, Drive hay cài ứng dụng điện thoại.",
            style="Muted.TLabel",
            wraplength=540,
            justify="left",
        ).pack(anchor="w", pady=(0, 12))

        note = tk.Label(
            card,
            textvariable=self.status_var,
            bg="#eff6ff",
            fg="#1d4ed8",
            padx=10,
            pady=8,
            justify="left",
            anchor="w",
            wraplength=540,
        )
        note.pack(fill="x")

        folder_row = ttk.Frame(card, style="Card.TFrame")
        folder_row.pack(fill="x", pady=(14, 0))
        ttk.Button(folder_row, text="Mở ảnh đã nhận", style="Secondary.TButton", command=self._open_received).pack(side="left")
        ttk.Button(folder_row, text="Dừng nhận", style="Danger.TButton", command=self.close).pack(side="right")

    def _start_receiver(self) -> None:
        try:
            from mobile_receiver import MobileReceiver

            self.receiver = MobileReceiver(
                project_root=self.project_root,
                receive_dir=self.receive_dir,
                app_name=self.app_name,
                event_callback=lambda payload: self.event_queue.put(("mobile", (payload,))),
            )
            self.info = self.receiver.start()
            self.url_var.set(self.info.url)
            self.folder_var.set(str(self.info.receive_dir))
            self.status_var.set(
                "Sẵn sàng nhận ảnh. Hãy quét mã QR trên điện thoại; "
                "ảnh gửi xong sẽ tự xuất hiện trong danh sách của ứng dụng."
            )
            self._render_qr()
        except Exception as exc:
            self.status_var.set(f"Không thể chuẩn bị kết nối: {exc}")
            self.connection_var.set("● Không hoạt động")
            messagebox.showerror(self.app_name, f"Không thể mở chức năng nhận ảnh từ điện thoại:\n{exc}")

    def _render_qr(self) -> None:
        if self.info is None:
            return
        try:
            from mobile_receiver.qr import make_qr_image
            image = make_qr_image(self.info.url, size=270)
        except Exception:
            image = None
        if image is None:
            self.qr_label.configure(
                image="",
                text="Chưa thể tạo mã QR.\n\nBạn vẫn có thể nhập địa chỉ bên dưới trên điện thoại.",
            )
            return
        self._photo = ImageTk.PhotoImage(image)
        self.qr_label.configure(image=self._photo, text="", width=270, height=270)

    def handle_event(self, payload: dict) -> None:
        if not self.is_open:
            return
        kind = payload.get("type")
        if kind == "client_connected":
            address = payload.get("address", "điện thoại")
            self.connection_var.set(f"● Đã kết nối: {address}")
        elif kind == "upload_started":
            self.connection_var.set("● Đang nhận ảnh...")
        elif kind == "files_received":
            paths = payload.get("paths", [])
            self.connection_var.set("● Đã nhận ảnh thành công")
            try:
                current = int(self.received_var.get().split()[0])
            except Exception:
                current = 0
            self.received_var.set(f"{current + len(paths)} ảnh đã nhận")
        elif kind == "upload_error":
            self.connection_var.set("● Upload có lỗi")
        elif kind == "server_stopped":
            self.connection_var.set("● Đã dừng")

    def _copy_url(self) -> None:
        value = self.url_var.get().strip()
        if not value:
            return
        self.window.clipboard_clear()
        self.window.clipboard_append(value)
        self.status_var.set("Đã sao chép địa chỉ. Có thể dán vào trình duyệt trên điện thoại.")

    def _open_received(self) -> None:
        if self.info is None:
            return
        self.info.receive_dir.mkdir(parents=True, exist_ok=True)
        open_path(self.info.receive_dir)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        receiver = self.receiver
        self.receiver = None
        if receiver is not None:
            receiver.stop()
        try:
            self.window.destroy()
        except tk.TclError:
            pass
