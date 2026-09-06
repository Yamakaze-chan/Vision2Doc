from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .log_bridge import RedirectedOutput, TeeLineWriter, friendly_status_from_log


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class MainWindow(tk.Frame):
    def __init__(self, master: tk.Tk, config, model_manager):
        super().__init__(master, bg="#f6f8fb")
        self.master = master
        self.config_data = config
        self.model_manager = model_manager
        self.files: list[Path] = []
        self.item_ids: dict[Path, str] = {}
        self.last_docx: Path | None = None
        self.last_output_dir: Path | None = None
        self.processing = False
        self.ui_queue: queue.Queue = queue.Queue()
        self._log_visible = bool(config.get("ui", "show_technical_log", default=False))
        self._log_window: tk.Toplevel | None = None
        self._log_view: tk.Text | None = None
        self._log_buffer: list[str] = []
        self._session_log = self._make_log_path()
        self._worker_index = 1
        self._worker_total = 1

        self.pack(fill="both", expand=True)
        self._configure_window()
        self._configure_styles()
        self._build_ui()
        self.after(80, self._drain_ui_queue)

    # ------------------------------------------------------------------
    # Window / style
    # ------------------------------------------------------------------
    def _configure_window(self):
        w = int(self.config_data.get("window", "width", default=1180))
        h = int(self.config_data.get("window", "height", default=760))
        mw = int(self.config_data.get("window", "min_width", default=980))
        mh = int(self.config_data.get("window", "min_height", default=640))
        self.master.geometry(f"{w}x{h}")
        self.master.minsize(mw, mh)
        self.master.resizable(True, True)
        self.master.title(self.config_data.get("app_name", default="Image to Word"))
        self.master.configure(bg="#f6f8fb")
        icon = self.config_data.path("branding", "icon")
        if sys.platform.startswith("win") and icon.exists():
            try:
                self.master.iconbitmap(str(icon))
            except Exception:
                pass
        self._center_window(w, h)

    def _configure_styles(self):
        style = ttk.Style(self.master)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure(
            "App.Treeview",
            font=("Segoe UI", 10),
            rowheight=38,
            background="#ffffff",
            fieldbackground="#ffffff",
            foreground="#273043",
            borderwidth=0,
        )
        style.configure(
            "App.Treeview.Heading",
            font=("Segoe UI", 9, "bold"),
            background="#f2f4f7",
            foreground="#667085",
            relief="flat",
            padding=(8, 8),
        )
        style.map("App.Treeview", background=[("selected", "#e8f0ff")], foreground=[("selected", "#1d2939")])
        style.configure(
            "Work.Horizontal.TProgressbar",
            troughcolor="#e9edf4",
            background="#2f6fed",
            thickness=9,
            borderwidth=0,
        )

    def _build_ui(self):
        header = tk.Frame(self, bg="#ffffff", padx=28, pady=20)
        header.pack(fill="x")
        title_wrap = tk.Frame(header, bg="#ffffff")
        title_wrap.pack(side="left", fill="x", expand=True)
        tk.Label(
            title_wrap,
            text=self.config_data.get("app_name", default="Image to Word"),
            bg="#ffffff",
            fg="#172033",
            font=("Segoe UI", 19, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_wrap,
            text="Chọn tài liệu, nhấn Chuyển sang Word và chờ kết quả.",
            bg="#ffffff",
            fg="#667085",
            font=("Segoe UI", 10),
        ).pack(anchor="w", pady=(3, 0))

        ready = tk.Frame(header, bg="#ecfdf3", padx=12, pady=7)
        ready.pack(side="right")
        tk.Label(ready, text="●", bg="#ecfdf3", fg="#12b76a", font=("Segoe UI", 10)).pack(side="left")
        load_text = "Sẵn sàng"
        if self.model_manager.load_seconds is not None:
            load_text = f"Sẵn sàng · {self.model_manager.load_seconds:.1f}s"
        tk.Label(ready, text=load_text, bg="#ecfdf3", fg="#027a48", font=("Segoe UI", 9, "bold")).pack(side="left", padx=(6, 0))

        body = tk.Frame(self, bg="#f6f8fb", padx=28, pady=22)
        body.pack(fill="both", expand=True)

        chooser = self._card(body)
        chooser.pack(fill="x")
        chooser_inner = tk.Frame(chooser, bg="#ffffff", padx=20, pady=18)
        chooser_inner.pack(fill="x")

        tk.Label(chooser_inner, text="1. Chọn tài liệu", bg="#ffffff", fg="#172033", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        tk.Label(
            chooser_inner,
            text="Bạn có thể chọn một ảnh, nhiều ảnh hoặc cả một thư mục.",
            bg="#ffffff",
            fg="#667085",
            font=("Segoe UI", 9),
        ).pack(anchor="w", pady=(3, 13))

        buttons = tk.Frame(chooser_inner, bg="#ffffff")
        buttons.pack(fill="x")
        self._action_button(buttons, "Chọn ảnh", "Một hoặc nhiều ảnh", self.choose_images, primary=True).pack(side="left", fill="x", expand=True, padx=(0, 8))
        self._action_button(buttons, "Chọn thư mục", "Lấy toàn bộ ảnh trong thư mục", self.choose_folder).pack(side="left", fill="x", expand=True, padx=8)
        self._action_button(buttons, "Ảnh đã nhận", "Lấy ảnh từ thư mục điện thoại", self.choose_received).pack(side="left", fill="x", expand=True, padx=(8, 0))

        middle = tk.Frame(body, bg="#f6f8fb")
        middle.pack(fill="both", expand=True, pady=(16, 0))

        list_card = self._card(middle)
        list_card.pack(side="left", fill="both", expand=True)
        list_inner = tk.Frame(list_card, bg="#ffffff", padx=18, pady=16)
        list_inner.pack(fill="both", expand=True)

        list_head = tk.Frame(list_inner, bg="#ffffff")
        list_head.pack(fill="x", pady=(0, 10))
        tk.Label(list_head, text="2. Tài liệu cần chuyển", bg="#ffffff", fg="#172033", font=("Segoe UI", 12, "bold")).pack(side="left")
        self.count_var = tk.StringVar(value="0 tài liệu")
        tk.Label(list_head, textvariable=self.count_var, bg="#ffffff", fg="#667085", font=("Segoe UI", 9)).pack(side="left", padx=(10, 0))
        tk.Button(list_head, text="Xóa danh sách", command=self.clear_files, bg="#ffffff", fg="#667085", relief="flat", cursor="hand2", font=("Segoe UI", 9)).pack(side="right")
        tk.Button(list_head, text="Bỏ mục đã chọn", command=self.remove_selected, bg="#ffffff", fg="#667085", relief="flat", cursor="hand2", font=("Segoe UI", 9)).pack(side="right", padx=(0, 8))

        tree_wrap = tk.Frame(list_inner, bg="#ffffff")
        tree_wrap.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(tree_wrap, columns=("name", "status", "result"), show="headings", style="App.Treeview", selectmode="extended")
        self.tree.heading("name", text="TÀI LIỆU")
        self.tree.heading("status", text="TRẠNG THÁI")
        self.tree.heading("result", text="KẾT QUẢ")
        self.tree.column("name", width=350, minwidth=220, anchor="w")
        self.tree.column("status", width=150, minwidth=130, anchor="w")
        self.tree.column("result", width=210, minwidth=160, anchor="w")
        scroll = ttk.Scrollbar(tree_wrap, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        side = tk.Frame(middle, bg="#f6f8fb", width=330)
        side.pack(side="right", fill="y", padx=(16, 0))
        side.pack_propagate(False)

        process_card = self._card(side)
        process_card.pack(fill="x")
        p = tk.Frame(process_card, bg="#ffffff", padx=18, pady=18)
        p.pack(fill="x")
        tk.Label(p, text="3. Chuyển sang Word", bg="#ffffff", fg="#172033", font=("Segoe UI", 12, "bold")).pack(anchor="w")
        self.status_var = tk.StringVar(value="Chưa có tài liệu")
        tk.Label(p, textvariable=self.status_var, bg="#ffffff", fg="#667085", font=("Segoe UI", 9), wraplength=280, justify="left").pack(anchor="w", pady=(6, 12))
        self.progress = ttk.Progressbar(p, maximum=100, mode="determinate", style="Work.Horizontal.TProgressbar")
        self.progress.pack(fill="x")
        self.progress_label = tk.StringVar(value="0%")
        tk.Label(p, textvariable=self.progress_label, bg="#ffffff", fg="#98a2b3", font=("Segoe UI", 8)).pack(anchor="e", pady=(4, 12))

        self.convert_btn = tk.Button(
            p,
            text="Chuyển sang Word",
            command=self.start_processing,
            state="disabled",
            bg="#2f6fed",
            fg="#ffffff",
            activebackground="#245ecf",
            activeforeground="#ffffff",
            disabledforeground="#ffffff",
            relief="flat",
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 10, "bold"),
            padx=16,
            pady=11,
        )
        self.convert_btn.pack(fill="x")

        result_card = self._card(side)
        result_card.pack(fill="x", pady=(14, 0))
        r = tk.Frame(result_card, bg="#ffffff", padx=18, pady=18)
        r.pack(fill="x")
        tk.Label(r, text="Kết quả", bg="#ffffff", fg="#172033", font=("Segoe UI", 11, "bold")).pack(anchor="w")
        self.result_var = tk.StringVar(value="Sau khi hoàn tất, file Word sẽ xuất hiện ở đây.")
        tk.Label(r, textvariable=self.result_var, bg="#ffffff", fg="#667085", font=("Segoe UI", 9), wraplength=280, justify="left").pack(anchor="w", pady=(6, 12))
        result_buttons = tk.Frame(r, bg="#ffffff")
        result_buttons.pack(fill="x")
        self.open_word_btn = tk.Button(result_buttons, text="Mở file Word", command=self.open_last_docx, state="disabled", bg="#eef4ff", fg="#2457c5", relief="flat", cursor="hand2", padx=10, pady=8)
        self.open_word_btn.pack(side="left", fill="x", expand=True, padx=(0, 5))
        self.open_folder_btn = tk.Button(result_buttons, text="Mở thư mục", command=self.open_last_output, state="disabled", bg="#f2f4f7", fg="#475467", relief="flat", cursor="hand2", padx=10, pady=8)
        self.open_folder_btn.pack(side="left", fill="x", expand=True, padx=(5, 0))

        detail_card = self._card(side)
        detail_card.pack(fill="x", pady=(14, 0))
        d = tk.Frame(detail_card, bg="#ffffff", padx=18, pady=16)
        d.pack(fill="x")

        detail_head = tk.Frame(d, bg="#ffffff")
        detail_head.pack(fill="x")
        tk.Label(
            detail_head,
            text="Chi tiết kỹ thuật",
            bg="#ffffff",
            fg="#172033",
            font=("Segoe UI", 10, "bold"),
        ).pack(side="left")

        tk.Label(
            d,
            text="Chỉ cần mở mục này khi cần kiểm tra lỗi hoặc gửi thông tin cho kỹ thuật viên.",
            bg="#ffffff",
            fg="#667085",
            font=("Segoe UI", 8),
            wraplength=280,
            justify="left",
        ).pack(anchor="w", pady=(6, 12))

        self.log_toggle = tk.Button(
            d,
            text="Mở nhật ký kỹ thuật",
            command=self.toggle_log,
            bg="#f8fafc",
            fg="#344054",
            activebackground="#eef2f6",
            activeforeground="#172033",
            relief="flat",
            bd=0,
            cursor="hand2",
            font=("Segoe UI", 9, "bold"),
            padx=12,
            pady=9,
        )
        self.log_toggle.pack(fill="x")

        if self._log_visible:
            self.after(200, self._open_log_window)

    # ------------------------------------------------------------------
    # File selection
    # ------------------------------------------------------------------
    def choose_images(self):
        if self.processing:
            return
        paths = filedialog.askopenfilenames(
            title="Chọn ảnh tài liệu",
            filetypes=[("Ảnh tài liệu", "*.jpg *.jpeg *.png *.bmp *.webp"), ("Tất cả file", "*.*")],
        )
        self.add_files([Path(p) for p in paths])

    def choose_folder(self):
        if self.processing:
            return
        folder = filedialog.askdirectory(title="Chọn thư mục ảnh")
        if not folder:
            return
        self.add_files(self._images_in_folder(Path(folder)))

    def choose_received(self):
        if self.processing:
            return
        folder = self.config_data.path("paths", "received_dir", default="received")
        if not folder.exists():
            messagebox.showinfo("Chưa có ảnh", f"Chưa tìm thấy thư mục ảnh đã nhận:\n{folder}")
            return
        files = self._images_in_folder(folder)
        if not files:
            messagebox.showinfo("Chưa có ảnh", "Thư mục ảnh đã nhận hiện chưa có ảnh hợp lệ.")
            return
        self.add_files(files)

    def _images_in_folder(self, folder: Path) -> list[Path]:
        return sorted(
            [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS],
            key=lambda p: p.name.lower(),
        )

    def add_files(self, files: list[Path]):
        added = 0
        known = {p.resolve() for p in self.files}
        for path in files:
            path = Path(path)
            if not path.exists() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            resolved = path.resolve()
            if resolved in known:
                continue
            known.add(resolved)
            self.files.append(resolved)
            item_id = self.tree.insert("", "end", values=(resolved.name, "Chờ xử lý", "—"))
            self.item_ids[resolved] = item_id
            added += 1
        if added:
            self.status_var.set("Sẵn sàng chuyển tài liệu sang Word")
        self._sync_file_state()

    def remove_selected(self):
        if self.processing:
            return
        selected = set(self.tree.selection())
        if not selected:
            return
        remaining = []
        for path in self.files:
            item_id = self.item_ids.get(path)
            if item_id in selected:
                self.tree.delete(item_id)
                self.item_ids.pop(path, None)
            else:
                remaining.append(path)
        self.files = remaining
        self._sync_file_state()

    def clear_files(self):
        if self.processing:
            return
        for item in self.tree.get_children():
            self.tree.delete(item)
        self.files.clear()
        self.item_ids.clear()
        self.last_docx = None
        self.last_output_dir = None
        self.result_var.set("Sau khi hoàn tất, file Word sẽ xuất hiện ở đây.")
        self.open_word_btn.configure(state="disabled")
        self.open_folder_btn.configure(state="disabled")
        self._sync_file_state()

    def _sync_file_state(self):
        n = len(self.files)
        self.count_var.set(f"{n} tài liệu")
        self.convert_btn.configure(state="normal" if n and not self.processing else "disabled")
        if n == 0 and not self.processing:
            self.status_var.set("Chưa có tài liệu")
            self.progress["value"] = 0
            self.progress_label.set("0%")

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def start_processing(self):
        if self.processing or not self.files:
            return
        if not self.model_manager.is_ready:
            messagebox.showerror("Chưa sẵn sàng", "Bộ xử lý tài liệu chưa tải xong.")
            return

        self.processing = True
        self.convert_btn.configure(state="disabled", text="Đang chuyển...")
        self.result_var.set("Đang xử lý. Bạn có thể theo dõi trạng thái phía trên.")
        self.open_word_btn.configure(state="disabled")
        self.open_folder_btn.configure(state="disabled")
        threading.Thread(target=self._process_worker, daemon=True).start()

    def _process_worker(self):
        total = len(self.files)
        successes = 0
        failures: list[tuple[Path, str]] = []
        output_root = self.config_data.path("paths", "output_dir", default="output_app")
        output_root.mkdir(parents=True, exist_ok=True)

        writer = TeeLineWriter(self._session_log, on_line=self._on_raw_log)
        with RedirectedOutput(writer):
            for index, image_path in enumerate(list(self.files), 1):
                self._worker_index = index
                self._worker_total = total
                if not image_path.exists():
                    failures.append((image_path, "File không còn tồn tại"))
                    self._post("item", image_path, "Lỗi", "Không tìm thấy file")
                    continue

                base = int(((index - 1) / total) * 100)
                self._post("status", f"Đang xử lý {image_path.name} ({index}/{total})", base)
                self._post("item", image_path, "Đang xử lý", "—")
                started = time.perf_counter()
                try:
                    out_dir = output_root / image_path.stem
                    docx = self.model_manager.process_image(image_path, out_dir)
                    elapsed = time.perf_counter() - started
                    successes += 1
                    self.last_docx = docx
                    self.last_output_dir = out_dir
                    self._post("item", image_path, "Hoàn tất", docx.name)
                    self._post("debug", f"✓ {image_path.name} -> {docx} ({elapsed:.2f}s)")
                except Exception as exc:
                    failures.append((image_path, str(exc)))
                    self._post("item", image_path, "Lỗi", str(exc)[:55])
                    self._post("debug", f"✗ {image_path.name}: {exc}")

                done_percent = int((index / total) * 100)
                self._post("status", f"Đã xử lý {index}/{total} tài liệu", done_percent)

        self._post("finished", successes, failures)

    def _on_raw_log(self, line: str):
        if not line.strip():
            return
        self._post("debug", line)
        friendly = friendly_status_from_log(line)
        if friendly:
            text, local_percent = friendly
            total = max(1, int(self._worker_total))
            index = max(1, int(self._worker_index))
            base = ((index - 1) / total) * 100.0
            span = 100.0 / total
            overall = int(round(base + span * (local_percent / 100.0)))
            self._post("friendly", text, overall)

    # ------------------------------------------------------------------
    # Thread -> UI queue
    # ------------------------------------------------------------------
    def _post(self, kind: str, *payload):
        self.ui_queue.put((kind, payload))

    def _drain_ui_queue(self):
        try:
            while True:
                kind, payload = self.ui_queue.get_nowait()
                if kind == "status":
                    text, percent = payload
                    self._set_progress(text, percent)
                elif kind == "friendly":
                    text, percent = payload
                    current = int(float(self.progress["value"]))
                    self._set_progress(text, max(current, min(96, int(percent))))
                elif kind == "item":
                    path, status, result = payload
                    self._set_item(path, status, result)
                elif kind == "debug":
                    self._append_debug(str(payload[0]))
                elif kind == "finished":
                    self._finish_processing(payload[0], payload[1])
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(80, self._drain_ui_queue)

    def _set_progress(self, text: str, percent: int):
        percent = max(0, min(100, int(percent)))
        self.status_var.set(text)
        self.progress["value"] = percent
        self.progress_label.set(f"{percent}%")

    def _set_item(self, path: Path, status: str, result: str):
        item_id = self.item_ids.get(Path(path))
        if item_id and self.tree.exists(item_id):
            current = self.tree.item(item_id, "values")
            name = current[0] if current else Path(path).name
            self.tree.item(item_id, values=(name, status, result))

    def _finish_processing(self, successes: int, failures: list[tuple[Path, str]]):
        self.processing = False
        self.convert_btn.configure(state="normal" if self.files else "disabled", text="Chuyển sang Word")
        self._set_progress("Hoàn tất" if not failures else "Đã xử lý xong", 100)

        if successes:
            self.open_word_btn.configure(state="normal" if self.last_docx and self.last_docx.exists() else "disabled")
            self.open_folder_btn.configure(state="normal" if self.last_output_dir and self.last_output_dir.exists() else "disabled")

        if failures:
            self.result_var.set(f"Hoàn tất {successes}/{len(self.files)} tài liệu. Có {len(failures)} tài liệu cần kiểm tra lại.")
            if self.config_data.get("ui", "notify_when_done", default=True):
                messagebox.showwarning("Đã xử lý xong", f"Hoàn tất {successes}/{len(self.files)} tài liệu.\nCó {len(failures)} tài liệu bị lỗi. Mở ‘Chi tiết kỹ thuật’ nếu cần kiểm tra.")
        else:
            self.result_var.set(f"Đã tạo thành công {successes} file Word. Bạn có thể mở file gần nhất hoặc thư mục kết quả.")
            try:
                self.master.bell()
            except Exception:
                pass
            if self.config_data.get("ui", "notify_when_done", default=True):
                messagebox.showinfo("Hoàn tất", f"Đã chuyển thành công {successes} tài liệu sang Word.")

        if successes and self.config_data.get("ui", "open_result_after_finish", default=False):
            self.open_last_output()

    # ------------------------------------------------------------------
    # Log / result helpers
    # ------------------------------------------------------------------
    def toggle_log(self):
        if self._log_window is not None and self._log_window.winfo_exists():
            self._log_window.lift()
            self._log_window.focus_force()
            return
        self._open_log_window()

    def _open_log_window(self):
        if self._log_window is not None and self._log_window.winfo_exists():
            self._log_window.lift()
            return

        win = tk.Toplevel(self.master)
        self._log_window = win
        self._log_visible = True
        win.title("Nhật ký kỹ thuật - Image to Word")
        win.geometry("1000x600")
        win.minsize(720, 420)
        win.configure(bg="#f6f8fb")
        win.transient(self.master)

        def on_close():
            self._log_visible = False
            self._log_view = None
            self._log_window = None
            win.destroy()

        win.protocol("WM_DELETE_WINDOW", on_close)

        header = tk.Frame(win, bg="#ffffff", padx=20, pady=14)
        header.pack(fill="x")
        title_wrap = tk.Frame(header, bg="#ffffff")
        title_wrap.pack(side="left", fill="x", expand=True)
        tk.Label(
            title_wrap,
            text="Nhật ký kỹ thuật",
            bg="#ffffff",
            fg="#172033",
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor="w")
        tk.Label(
            title_wrap,
            text=f"File log: {self._session_log.name}",
            bg="#ffffff",
            fg="#667085",
            font=("Segoe UI", 8),
        ).pack(anchor="w", pady=(2, 0))

        actions = tk.Frame(header, bg="#ffffff")
        actions.pack(side="right")
        tk.Button(
            actions, text="Sao chép", command=self._copy_log,
            bg="#f8fafc", fg="#344054", relief="flat", cursor="hand2",
            font=("Segoe UI", 9), padx=10, pady=7,
        ).pack(side="left", padx=(0, 6))
        tk.Button(
            actions, text="Mở file log", command=self._open_log_file,
            bg="#eef4ff", fg="#2457c5", relief="flat", cursor="hand2",
            font=("Segoe UI", 9, "bold"), padx=10, pady=7,
        ).pack(side="left")

        body = tk.Frame(win, bg="#f6f8fb", padx=16, pady=16)
        body.pack(fill="both", expand=True)
        log_frame = tk.Frame(body, bg="#0f172a", highlightthickness=1, highlightbackground="#263244")
        log_frame.pack(fill="both", expand=True)

        y_scroll = ttk.Scrollbar(log_frame, orient="vertical")
        x_scroll = ttk.Scrollbar(log_frame, orient="horizontal")
        text = tk.Text(
            log_frame,
            wrap="none",
            bg="#0f172a",
            fg="#e5e7eb",
            insertbackground="#ffffff",
            selectbackground="#334155",
            selectforeground="#ffffff",
            font=("Consolas", 10),
            relief="flat",
            padx=12,
            pady=12,
            undo=False,
            yscrollcommand=y_scroll.set,
            xscrollcommand=x_scroll.set,
        )
        self._log_view = text
        y_scroll.configure(command=text.yview)
        x_scroll.configure(command=text.xview)

        y_scroll.pack(side="right", fill="y")
        x_scroll.pack(side="bottom", fill="x")
        text.pack(side="left", fill="both", expand=True)

        if self._log_buffer:
            text.insert("end", "\n".join(self._log_buffer) + "\n")
        elif self._session_log.exists():
            try:
                existing = self._session_log.read_text(encoding="utf-8", errors="replace")
                if existing:
                    text.insert("end", existing)
            except Exception:
                pass
        text.see("end")
        text.configure(state="disabled")

        footer = tk.Frame(win, bg="#f6f8fb", padx=16, pady=(0, 12))
        footer.pack(fill="x")
        tk.Label(
            footer,
            text="Mẹo: cửa sổ này có thể kéo rộng hoặc phóng to để đọc log dễ hơn.",
            bg="#f6f8fb",
            fg="#667085",
            font=("Segoe UI", 8),
        ).pack(side="left")

    def _copy_log(self):
        content = "\n".join(self._log_buffer)
        if not content and self._session_log.exists():
            try:
                content = self._session_log.read_text(encoding="utf-8", errors="replace")
            except Exception:
                content = ""
        if not content:
            return
        self.master.clipboard_clear()
        self.master.clipboard_append(content)
        self.master.update_idletasks()

    def _open_log_file(self):
        if self._session_log.exists():
            self._open_path(self._session_log)

    def _append_debug(self, text: str):
        self._log_buffer.append(text)
        # Prevent an extremely long session from consuming too much UI memory.
        if len(self._log_buffer) > 5000:
            del self._log_buffer[:1000]

        view = self._log_view
        if view is not None and view.winfo_exists():
            view.configure(state="normal")
            view.insert("end", text + "\n")
            view.see("end")
            view.configure(state="disabled")

    def open_last_docx(self):
        if self.last_docx and self.last_docx.exists():
            self._open_path(self.last_docx)

    def open_last_output(self):
        target = self.last_output_dir
        if target and target.exists():
            self._open_path(target)

    @staticmethod
    def _open_path(path: Path):
        path = Path(path)
        try:
            if sys.platform.startswith("win"):
                os.startfile(str(path))  # type: ignore[attr-defined]
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(path)])
            else:
                subprocess.Popen(["xdg-open", str(path)])
        except Exception as exc:
            messagebox.showerror("Không thể mở", f"Không thể mở:\n{path}\n\n{exc}")

    def _make_log_path(self) -> Path:
        root = self.config_data.path("paths", "output_dir", default="output_app") / "app_logs"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return root / f"session_{stamp}.log"

    @staticmethod
    def _card(parent):
        return tk.Frame(
            parent,
            bg="#ffffff",
            bd=0,
            highlightthickness=1,
            highlightbackground="#e3e8ef",
        )

    @staticmethod
    def _action_button(parent, title: str, subtitle: str, command, primary: bool = False):
        bg = "#eef4ff" if primary else "#f8fafc"
        fg = "#2457c5" if primary else "#344054"
        frame = tk.Frame(parent, bg=bg, padx=14, pady=12, cursor="hand2", highlightthickness=1, highlightbackground="#dbe3ef")
        title_label = tk.Label(frame, text=title, bg=bg, fg=fg, font=("Segoe UI", 10, "bold"), cursor="hand2")
        title_label.pack(anchor="w")
        sub_label = tk.Label(frame, text=subtitle, bg=bg, fg="#667085", font=("Segoe UI", 8), cursor="hand2")
        sub_label.pack(anchor="w", pady=(3, 0))
        for widget in (frame, title_label, sub_label):
            widget.bind("<Button-1>", lambda _event, fn=command: fn())
        return frame

    def _center_window(self, width: int, height: int):
        self.master.update_idletasks()
        sw = self.master.winfo_screenwidth()
        sh = self.master.winfo_screenheight()
        x = max(0, (sw - width) // 2)
        y = max(0, (sh - height) // 2)
        self.master.geometry(f"{width}x{height}+{x}+{y}")
