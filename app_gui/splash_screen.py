from __future__ import annotations

import tkinter as tk
import customtkinter as ctk

try:
    from PIL import Image, ImageTk, ImageSequence
except Exception:
    Image = ImageTk = ImageSequence = None


class SplashScreen(ctk.CTkFrame):
    def __init__(self, master: ctk.CTk, config, on_retry=None):
        super().__init__(master, fg_color="#F8FAFC", corner_radius=0)
        self.config_data = config
        self.on_retry = on_retry
        self._frames = []
        self._frame_index = 0
        self._animation_job = None
        self._image_label = None
        self._error_detail = ""
        self.pack(fill="both", expand=True)
        self._build()

    def _build(self):
        width = int(self.config_data.get("splash", "width", default=760))
        height = int(self.config_data.get("splash", "height", default=440))
        self.master.geometry(f"{width}x{height}")
        self.master.resizable(False, False)
        self.master.configure(fg_color="#F8FAFC")
        self.master.title(self.config_data.get("app_name", default="Image to Word"))
        self.master.update_idletasks()
        self._center_window(width, height)

        outer = ctk.CTkFrame(self, fg_color="#F8FAFC", corner_radius=0)
        outer.pack(fill="both", expand=True, padx=26, pady=24)

        card = ctk.CTkFrame(
            outer,
            fg_color="#FFFFFF",
            corner_radius=18,
            border_width=1,
            border_color="#E6EBF2",
        )
        card.pack(fill="both", expand=True)

        content = ctk.CTkFrame(card, fg_color="transparent")
        content.pack(fill="both", expand=True, padx=48, pady=34)

        # tkinter Label is intentionally kept for animated GIF PhotoImage frames.
        self._image_label = tk.Label(content, bg="#FFFFFF", bd=0, highlightthickness=0)
        self._image_label.pack(pady=(0, 14))

        if not self._load_branding_image():
            self._image_label.pack_forget()
            fallback = ctk.CTkFrame(content, width=76, height=76, fg_color="#EEF4FF", corner_radius=18)
            fallback.pack(pady=(0, 15))
            fallback.pack_propagate(False)
            ctk.CTkLabel(
                fallback,
                text="W",
                text_color="#2F6FED",
                font=ctk.CTkFont(family="Segoe UI", size=27, weight="bold"),
            ).pack(expand=True)

        ctk.CTkLabel(
            content,
            text=self.config_data.get("app_name", default="Image to Word"),
            text_color="#172033",
            font=ctk.CTkFont(family="Segoe UI", size=24, weight="bold"),
        ).pack()

        ctk.CTkLabel(
            content,
            text=self.config_data.get("tagline", default="Chuyển ảnh tài liệu thành file Word"),
            text_color="#667085",
            font=ctk.CTkFont(family="Segoe UI", size=12),
        ).pack(pady=(5, 24))

        self.status_var = tk.StringVar(value="Đang khởi động...")
        ctk.CTkLabel(
            content,
            textvariable=self.status_var,
            text_color="#344054",
            anchor="w",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).pack(fill="x")

        self.progress = ctk.CTkProgressBar(
            content,
            height=8,
            corner_radius=4,
            fg_color="#E9EEF5",
            progress_color="#2F6FED",
        )
        self.progress.pack(fill="x", pady=(10, 8))
        self.progress.set(0)

        self.hint_var = tk.StringVar(value="Lần khởi động đầu tiên có thể mất thêm một chút thời gian.")
        ctk.CTkLabel(
            content,
            textvariable=self.hint_var,
            text_color="#98A2B3",
            anchor="w",
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(fill="x")

        self.error_frame = ctk.CTkFrame(content, fg_color="transparent")

    def _load_branding_image(self) -> bool:
        if Image is None or ImageTk is None or self._image_label is None:
            return False

        path = self.config_data.path("branding", "splash_image")
        if not path.exists():
            path = self.config_data.path("branding", "logo")
        if not path.exists():
            return False

        try:
            img = Image.open(path)
            max_w, max_h = 250, 115

            if getattr(img, "is_animated", False) and ImageSequence is not None:
                self._frames.clear()
                for frame in ImageSequence.Iterator(img):
                    duration = int(frame.info.get("duration", img.info.get("duration", 90)) or 90)
                    frame = frame.convert("RGBA")
                    frame.thumbnail((max_w, max_h))
                    self._frames.append((ImageTk.PhotoImage(frame.copy()), max(45, duration)))
                if self._frames:
                    self._animate()
                    return True

            img = img.convert("RGBA")
            img.thumbnail((max_w, max_h))
            self._frames = [(ImageTk.PhotoImage(img), 1000)]
            self._image_label.configure(image=self._frames[0][0])
            return True
        except Exception:
            return False

    def _animate(self):
        if not self._frames or not self.winfo_exists():
            return
        photo, duration = self._frames[self._frame_index]
        self._image_label.configure(image=photo)
        self._frame_index = (self._frame_index + 1) % len(self._frames)
        self._animation_job = self.after(duration, self._animate)

    def set_status(self, text: str, percent: int):
        self.status_var.set(text)
        self.progress.set(max(0, min(100, percent)) / 100.0)

    def show_error(self, message: str, detail: str = ""):
        self.status_var.set("Không thể khởi động bộ xử lý")
        self.hint_var.set(message)
        self.progress.set(0)
        self._error_detail = detail

        for child in self.error_frame.winfo_children():
            child.destroy()
        self.error_frame.pack(fill="x", pady=(18, 0))

        if self.on_retry:
            ctk.CTkButton(
                self.error_frame,
                text="Thử lại",
                command=self.on_retry,
                width=100,
                height=36,
                corner_radius=8,
                fg_color="#2F6FED",
                hover_color="#245ED0",
            ).pack(side="left")

        ctk.CTkButton(
            self.error_frame,
            text="Thoát",
            command=self.master.destroy,
            width=90,
            height=36,
            corner_radius=8,
            fg_color="#F2F4F7",
            hover_color="#E9EDF2",
            text_color="#475467",
        ).pack(side="left", padx=(8, 0))

    def destroy(self):
        if self._animation_job:
            try:
                self.after_cancel(self._animation_job)
            except Exception:
                pass
        super().destroy()

    def _center_window(self, width: int, height: int):
        sw = self.master.winfo_screenwidth()
        sh = self.master.winfo_screenheight()
        x = max(0, (sw - width) // 2)
        y = max(0, (sh - height) // 2)
        self.master.geometry(f"{width}x{height}+{x}+{y}")
