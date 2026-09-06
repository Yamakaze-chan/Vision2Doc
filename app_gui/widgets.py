from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import ttk
from typing import Callable

from PIL import Image, ImageTk

from .styles import BG, MUTED, SOFT_GREEN, SUCCESS, SURFACE, TEXT
from .utils import human_size


class Card(ttk.Frame):
    def __init__(self, master, padding: int = 16, **kwargs):
        super().__init__(master, style="Card.TFrame", padding=padding, **kwargs)


class ImagePreview(Card):
    def __init__(self, master, **kwargs):
        super().__init__(master, **kwargs)
        self._photo = None
        self._current_path: Path | None = None

        ttk.Label(self, text="Xem trước", style="CardTitle.TLabel").pack(anchor="w")

        self.preview = tk.Label(
            self,
            text="Chọn một ảnh trong danh sách để xem trước",
            bg="#f1f5f9",
            fg=MUTED,
            bd=0,
            relief="flat",
            anchor="center",
        )
        self.preview.pack(fill="both", expand=True, pady=(12, 10))

        self.name_var = tk.StringVar(value="Chưa chọn ảnh")
        self.meta_var = tk.StringVar(value="")
        ttk.Label(self, textvariable=self.name_var, style="Body.TLabel", font=("Segoe UI Semibold", 10)).pack(anchor="w")
        ttk.Label(self, textvariable=self.meta_var, style="Muted.TLabel").pack(anchor="w", pady=(3, 0))

        self.bind("<Configure>", self._on_resize)

    def clear(self) -> None:
        self._current_path = None
        self._photo = None
        self.preview.configure(image="", text="Chọn một ảnh trong danh sách để xem trước")
        self.name_var.set("Chưa chọn ảnh")
        self.meta_var.set("")

    def show_path(self, path: Path) -> None:
        path = Path(path)
        self._current_path = path
        self.name_var.set(path.name)
        try:
            with Image.open(path) as im:
                width, height = im.size
            size = human_size(path.stat().st_size)
            self.meta_var.set(f"{width} × {height}px  •  {size}")
        except Exception:
            self.meta_var.set(str(path))
        self._render()

    def _on_resize(self, _event=None) -> None:
        if self._current_path is not None:
            self.after(60, self._render)

    def _render(self) -> None:
        if self._current_path is None:
            return
        try:
            with Image.open(self._current_path) as im:
                im = im.convert("RGB")
                max_w = max(260, self.preview.winfo_width() - 24)
                max_h = max(260, self.preview.winfo_height() - 24)
                resampling = getattr(Image, "Resampling", Image)
                im.thumbnail((max_w, max_h), resampling.LANCZOS)
                self._photo = ImageTk.PhotoImage(im)
            self.preview.configure(image=self._photo, text="")
        except Exception as exc:
            self._photo = None
            self.preview.configure(image="", text=f"Không thể xem trước ảnh\n{exc}")


class CompletionToast:
    """Small non-blocking completion notice with useful next actions."""

    def __init__(
        self,
        master: tk.Tk,
        title: str,
        message: str,
        *,
        open_word: Callable[[], None] | None = None,
        open_folder: Callable[[], None] | None = None,
        auto_close_ms: int = 12000,
    ) -> None:
        self.master = master
        self.window = tk.Toplevel(master)
        self.window.title(title)
        self.window.configure(bg=BG)
        self.window.resizable(False, False)
        self.window.transient(master)

        outer = ttk.Frame(self.window, style="App.TFrame", padding=12)
        outer.pack(fill="both", expand=True)
        card = Card(outer, padding=16)
        card.pack(fill="both", expand=True)

        top = ttk.Frame(card, style="Card.TFrame")
        top.pack(fill="x")
        icon = tk.Label(
            top,
            text="✓",
            bg=SOFT_GREEN,
            fg=SUCCESS,
            width=2,
            height=1,
            font=("Segoe UI Semibold", 18),
        )
        icon.pack(side="left", anchor="n")

        text_wrap = ttk.Frame(top, style="Card.TFrame")
        text_wrap.pack(side="left", fill="x", expand=True, padx=(12, 0))
        ttk.Label(text_wrap, text=title, style="CardTitle.TLabel").pack(anchor="w")
        ttk.Label(
            text_wrap,
            text=message,
            style="Muted.TLabel",
            wraplength=360,
            justify="left",
        ).pack(anchor="w", pady=(4, 0))

        buttons = ttk.Frame(card, style="Card.TFrame")
        buttons.pack(fill="x", pady=(14, 0))
        buttons.columnconfigure(0, weight=1)

        if open_folder is not None:
            ttk.Button(
                buttons,
                text="Mở nơi lưu",
                style="Secondary.TButton",
                command=lambda: self._run_then_keep(open_folder),
            ).grid(row=0, column=1, padx=(0, 8))
        if open_word is not None:
            ttk.Button(
                buttons,
                text="Mở file Word",
                style="Primary.TButton",
                command=lambda: self._run_then_close(open_word),
            ).grid(row=0, column=2)
        else:
            ttk.Button(buttons, text="Đóng", style="Primary.TButton", command=self.close).grid(row=0, column=2)

        self.window.update_idletasks()
        self._place_near_master()
        try:
            self.window.attributes("-topmost", True)
            self.window.after(350, lambda: self.window.attributes("-topmost", False))
        except tk.TclError:
            pass
        self.window.lift()

        if auto_close_ms > 0:
            self.window.after(auto_close_ms, self.close)

    def _place_near_master(self) -> None:
        self.master.update_idletasks()
        self.window.update_idletasks()
        width = max(430, self.window.winfo_reqwidth())
        height = max(150, self.window.winfo_reqheight())

        mx = self.master.winfo_rootx()
        my = self.master.winfo_rooty()
        mw = self.master.winfo_width()
        mh = self.master.winfo_height()
        x = mx + max(16, mw - width - 24)
        y = my + max(16, mh - height - 48)
        self.window.geometry(f"{width}x{height}+{x}+{y}")

    def _run_then_close(self, callback: Callable[[], None]) -> None:
        try:
            callback()
        finally:
            self.close()

    def _run_then_keep(self, callback: Callable[[], None]) -> None:
        callback()

    def close(self) -> None:
        try:
            if self.window.winfo_exists():
                self.window.destroy()
        except tk.TclError:
            pass
