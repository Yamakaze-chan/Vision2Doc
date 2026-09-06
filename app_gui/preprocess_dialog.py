from __future__ import annotations

import threading
from copy import deepcopy
from pathlib import Path
import tkinter as tk
from tkinter import messagebox

import cv2
import customtkinter as ctk
import numpy as np
from PIL import Image, ImageTk

from src.preprocessing.document import (
    DocumentPreprocessConfig,
    DocumentPreprocessor,
    detect_document_quad,
    load_image_oriented,
    rotate_quarter,
)


TEXT = "#172033"
TEXT_2 = "#667085"
TEXT_3 = "#98A2B3"
BORDER = "#E6EBF2"
PRIMARY = "#2F6FED"
PRIMARY_HOVER = "#245ED0"
PRIMARY_SOFT = "#EEF4FF"
CARD_BG = "#FFFFFF"
APP_BG = "#F6F8FC"


class PreprocessDialog(ctk.CTkToplevel):
    """Preview and configure document preprocessing.

    Manual perspective points are stored normalized (0..1) so they can be
    applied to the original full-resolution phone photo later.
    """

    def __init__(
        self,
        master,
        image_path: Path | None,
        global_settings: dict,
        image_override: dict | None,
        on_apply,
    ):
        super().__init__(master)
        self.image_path = Path(image_path) if image_path else None
        self.on_apply = on_apply
        self.global_settings = deepcopy(global_settings or {})
        self.settings = deepcopy(image_override or global_settings or {})
        self.settings.setdefault("mode", "auto")
        self.settings.setdefault("brightness", 0.0)
        self.settings.setdefault("contrast", 1.0)
        self.settings.setdefault("rotation", 0.0)
        self.settings.setdefault("quarter_turn", 0)
        self.settings.setdefault("perspective_mode", "auto")
        self.settings.setdefault("illumination", True)
        self.settings.setdefault("clahe", True)
        self.settings.setdefault("sharpen", True)
        self.settings.setdefault("denoise", False)
        self.settings.setdefault("resize", True)

        self.manual_points = deepcopy(self.settings.get("perspective_points") or [])
        self._preview_generation = 0
        self._preview_job = None
        self._photo_original = None
        self._photo_processed = None
        self._original_display = None
        self._original_display_meta = None
        self._last_info = {}
        self._closed = False

        self.title("Chuẩn hóa ảnh trước OCR")
        self.geometry("1240x780")
        self.minsize(1040, 680)
        self.configure(fg_color=APP_BG)
        self.transient(master)
        self.protocol("WM_DELETE_WINDOW", self.destroy)

        self._load_source()
        self._build_ui()
        self.after(120, self._schedule_preview)
        self.after(120, self._center)

    def _load_source(self):
        self.source = None
        self.preview_source = None
        if not self.image_path or not self.image_path.exists():
            return
        self.source = load_image_oriented(self.image_path)
        h, w = self.source.shape[:2]
        scale = min(1.0, 1600.0 / max(h, w))
        self.preview_source = (
            cv2.resize(self.source, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            if scale < 1.0 else self.source.copy()
        )

    def _build_ui(self):
        header = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=0, height=72)
        header.pack(fill="x")
        header.pack_propagate(False)
        hinner = ctk.CTkFrame(header, fg_color="transparent")
        hinner.pack(fill="both", expand=True, padx=24, pady=14)
        ctk.CTkLabel(
            hinner, text="Chuẩn hóa ảnh trước khi nhận dạng", text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=18, weight="bold"),
        ).pack(anchor="w")
        subtitle = self.image_path.name if self.image_path else "Chưa có ảnh để xem trước"
        ctk.CTkLabel(
            hinner, text=subtitle, text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(anchor="w", pady=(2, 0))

        body = ctk.CTkFrame(self, fg_color=APP_BG, corner_radius=0)
        body.pack(fill="both", expand=True, padx=20, pady=16)

        self.controls = ctk.CTkScrollableFrame(
            body, width=300, fg_color=CARD_BG, corner_radius=12,
            border_width=1, border_color=BORDER,
        )
        self.controls.pack(side="left", fill="y", padx=(0, 12))

        preview_shell = ctk.CTkFrame(body, fg_color="transparent")
        preview_shell.pack(side="left", fill="both", expand=True)
        preview_shell.grid_columnconfigure((0, 1), weight=1, uniform="preview")
        preview_shell.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(
            preview_shell, text="Ảnh gốc / chọn 4 góc", text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).grid(row=0, column=0, sticky="w", padx=(10, 0), pady=(0, 6))
        ctk.CTkLabel(
            preview_shell, text="Kết quả xử lý", text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).grid(row=0, column=1, sticky="w", padx=(22, 0), pady=(0, 6))

        self.original_canvas = tk.Canvas(
            preview_shell, bg="#101828", bd=0, highlightthickness=1,
            highlightbackground="#D0D5DD", cursor="crosshair",
        )
        self.processed_canvas = tk.Canvas(
            preview_shell, bg="#101828", bd=0, highlightthickness=1,
            highlightbackground="#D0D5DD",
        )
        self.original_canvas.grid(row=1, column=0, sticky="nsew", padx=(0, 6))
        self.processed_canvas.grid(row=1, column=1, sticky="nsew", padx=(6, 0))
        self.original_canvas.bind("<Button-1>", self._on_canvas_click)
        self.original_canvas.bind("<Configure>", lambda _e: self._redraw_original())
        self.processed_canvas.bind("<Configure>", lambda _e: self._redraw_processed())

        self.info_var = tk.StringVar(value="")
        ctk.CTkLabel(
            preview_shell, textvariable=self.info_var, text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=9), anchor="w",
        ).grid(row=2, column=0, columnspan=2, sticky="ew", pady=(7, 0))

        self._build_controls()

        footer = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=0, height=62)
        footer.pack(fill="x", side="bottom")
        footer.pack_propagate(False)
        f = ctk.CTkFrame(footer, fg_color="transparent")
        f.pack(fill="both", expand=True, padx=22, pady=12)
        ctk.CTkButton(
            f, text="Đóng", width=84, height=34, command=self.destroy,
            fg_color="#F2F4F7", hover_color="#E9EDF2", text_color="#475467",
        ).pack(side="right")
        ctk.CTkButton(
            f, text="Áp dụng cho tất cả ảnh", width=155, height=34,
            command=lambda: self._apply(scope="all"),
            fg_color=PRIMARY_SOFT, hover_color="#E5EEFF", text_color="#2457C5",
        ).pack(side="right", padx=(0, 8))
        self.apply_one_btn = ctk.CTkButton(
            f, text="Áp dụng cho ảnh này", width=145, height=34,
            command=lambda: self._apply(scope="one"),
            fg_color=PRIMARY, hover_color=PRIMARY_HOVER, text_color="#FFFFFF",
        )
        self.apply_one_btn.pack(side="right", padx=(0, 8))
        if self.image_path is None:
            self.apply_one_btn.configure(state="disabled")

    def _build_controls(self):
        parent = self.controls
        ctk.CTkLabel(
            parent, text="Chế độ", text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(10, 6))

        mode_map = {"Tự động": "auto", "Thủ công": "manual", "Tắt": "off"}
        reverse_mode = {v: k for k, v in mode_map.items()}
        self.mode_var = tk.StringVar(value=reverse_mode.get(self.settings.get("mode"), "Tự động"))
        self.mode_seg = ctk.CTkSegmentedButton(
            parent, values=list(mode_map.keys()), variable=self.mode_var,
            command=lambda value: self._set_setting("mode", mode_map[value]),
            selected_color=PRIMARY, selected_hover_color=PRIMARY_HOVER,
            unselected_color="#F2F4F7", unselected_hover_color="#E4E7EC",
            text_color=TEXT,
        )
        self.mode_seg.pack(fill="x", padx=12, pady=(0, 12))

        self.auto_note = ctk.CTkLabel(
            parent,
            text="Auto chỉ sửa khi phát hiện ảnh nghiêng, méo phối cảnh hoặc ánh sáng chưa tốt.",
            text_color=TEXT_2, justify="left", wraplength=250,
            font=ctk.CTkFont(family="Segoe UI", size=9),
        )
        self.auto_note.pack(fill="x", padx=12, pady=(0, 12))

        ctk.CTkLabel(parent, text="Perspective", text_color=TEXT, font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=12)
        pers_map = {"Tự dò": "auto", "Chọn 4 góc": "manual", "Bỏ qua": "off"}
        rev_pers = {v: k for k, v in pers_map.items()}
        self.perspective_var = tk.StringVar(value=rev_pers.get(self.settings.get("perspective_mode"), "Tự dò"))
        self.perspective_combo = ctk.CTkComboBox(
            parent, values=list(pers_map.keys()), variable=self.perspective_var, state="readonly",
            command=lambda value: self._on_perspective_change(pers_map[value]),
            fg_color="#FFFFFF", border_color=BORDER, button_color="#EEF4FF",
            button_hover_color="#E5EEFF", text_color=TEXT,
        )
        self.perspective_combo.pack(fill="x", padx=12, pady=(5, 5))
        self.point_hint_var = tk.StringVar(value="")
        ctk.CTkLabel(parent, textvariable=self.point_hint_var, text_color=TEXT_2, wraplength=250, justify="left", font=ctk.CTkFont(size=9)).pack(fill="x", padx=12)
        ctk.CTkButton(
            parent, text="Xóa 4 điểm", command=self._clear_points, height=28,
            fg_color="#F2F4F7", hover_color="#E9EDF2", text_color="#475467",
        ).pack(fill="x", padx=12, pady=(5, 12))

        rotrow = ctk.CTkFrame(parent, fg_color="transparent")
        rotrow.pack(fill="x", padx=12, pady=(0, 8))
        ctk.CTkLabel(rotrow, text="Xoay 90°", text_color=TEXT, font=ctk.CTkFont(size=11, weight="bold")).pack(side="left")
        ctk.CTkButton(rotrow, text="↶", width=34, height=28, command=lambda: self._quarter(-1), fg_color="#F2F4F7", hover_color="#E9EDF2", text_color=TEXT).pack(side="right", padx=(4,0))
        ctk.CTkButton(rotrow, text="↷", width=34, height=28, command=lambda: self._quarter(1), fg_color="#F2F4F7", hover_color="#E9EDF2", text_color=TEXT).pack(side="right")

        self.brightness_value = tk.StringVar()
        self.contrast_value = tk.StringVar()
        self.rotation_value = tk.StringVar()
        self._slider(parent, "Độ sáng", "brightness", -60, 60, float(self.settings.get("brightness", 0.0)), self.brightness_value, lambda v: f"{v:+.0f}")
        self._slider(parent, "Tương phản", "contrast", 0.60, 1.60, float(self.settings.get("contrast", 1.0)), self.contrast_value, lambda v: f"{v:.2f}×")
        self._slider(parent, "Chỉnh nghiêng", "rotation", -8.0, 8.0, float(self.settings.get("rotation", 0.0)), self.rotation_value, lambda v: f"{v:+.1f}°")

        ctk.CTkLabel(parent, text="Nâng chất lượng", text_color=TEXT, font=ctk.CTkFont(size=11, weight="bold")).pack(anchor="w", padx=12, pady=(12, 4))
        self.switch_vars = {}
        for key, label in [
            ("illumination", "Cân bằng ánh sáng / bóng"),
            ("clahe", "Tăng tương phản cục bộ nhẹ"),
            ("sharpen", "Làm nét chữ nhẹ"),
            ("denoise", "Khử nhiễu"),
            ("resize", "Tự phóng ảnh nhỏ"),
        ]:
            var = tk.BooleanVar(value=bool(self.settings.get(key, key != "denoise")))
            self.switch_vars[key] = var
            ctk.CTkSwitch(
                parent, text=label, variable=var,
                command=lambda k=key, vv=var: self._set_setting(k, bool(vv.get())),
                text_color=TEXT_2, font=ctk.CTkFont(size=9),
                progress_color=PRIMARY,
            ).pack(anchor="w", padx=12, pady=3)

        ctk.CTkButton(
            parent, text="Đặt lại", command=self._reset_manual, height=30,
            fg_color="#F2F4F7", hover_color="#E9EDF2", text_color="#475467",
        ).pack(fill="x", padx=12, pady=(14, 12))
        self._refresh_control_state()
        self._refresh_point_hint()

    def _slider(self, parent, title, key, lo, hi, value, value_var, fmt):
        row = ctk.CTkFrame(parent, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(8, 0))
        ctk.CTkLabel(row, text=title, text_color=TEXT_2, font=ctk.CTkFont(size=9, weight="bold")).pack(side="left")
        value_var.set(fmt(value))
        ctk.CTkLabel(row, textvariable=value_var, text_color=TEXT_3, font=ctk.CTkFont(size=9)).pack(side="right")
        slider = ctk.CTkSlider(
            parent, from_=lo, to=hi, number_of_steps=240,
            command=lambda v, k=key, vv=value_var, ff=fmt: self._on_slider(k, float(v), vv, ff),
            progress_color=PRIMARY, button_color=PRIMARY, button_hover_color=PRIMARY_HOVER,
        )
        slider.set(value)
        slider.pack(fill="x", padx=12, pady=(2, 0))
        setattr(self, f"{key}_slider", slider)

    def _on_slider(self, key, value, value_var, fmt):
        if key == "contrast":
            value = round(value, 3)
        else:
            value = round(value, 2)
        self.settings[key] = value
        value_var.set(fmt(value))
        self._schedule_preview()

    def _set_setting(self, key, value):
        self.settings[key] = value
        self._refresh_control_state()
        self._schedule_preview()

    def _on_perspective_change(self, value):
        self.settings["perspective_mode"] = value
        if value != "manual":
            self.settings.pop("perspective_points", None)
        self._refresh_point_hint()
        self._schedule_preview()

    def _quarter(self, delta):
        q = int(self.settings.get("quarter_turn", 0) or 0) + int(delta)
        q = ((q + 2) % 4) - 2
        self.settings["quarter_turn"] = q
        self.manual_points = []
        self.settings.pop("perspective_points", None)
        self._refresh_point_hint()
        self._schedule_preview()

    def _clear_points(self):
        self.manual_points = []
        self.settings.pop("perspective_points", None)
        self._refresh_point_hint()
        self._redraw_original()
        self._schedule_preview()

    def _reset_manual(self):
        self.settings.update({
            "brightness": 0.0, "contrast": 1.0, "rotation": 0.0,
            "quarter_turn": 0, "perspective_mode": "auto",
            "illumination": True, "clahe": True, "sharpen": True,
            "denoise": False, "resize": True,
        })
        self.manual_points = []
        self.settings.pop("perspective_points", None)
        self.brightness_slider.set(0)
        self.contrast_slider.set(1.0)
        self.rotation_slider.set(0)
        self.brightness_value.set("+0")
        self.contrast_value.set("1.00×")
        self.rotation_value.set("+0.0°")
        self.perspective_var.set("Tự dò")
        for key, var in self.switch_vars.items():
            var.set(bool(self.settings[key]))
        self._refresh_point_hint()
        self._schedule_preview()

    def _refresh_control_state(self):
        manual = self.settings.get("mode") == "manual"
        state = "normal" if manual else "disabled"
        for name in ("brightness_slider", "contrast_slider", "rotation_slider"):
            widget = getattr(self, name, None)
            if widget is not None:
                widget.configure(state=state)
        if hasattr(self, "perspective_combo"):
            self.perspective_combo.configure(state="readonly" if self.settings.get("mode") != "off" else "disabled")
        if self.settings.get("mode") == "auto":
            self.perspective_var.set("Tự dò")
            self.settings["perspective_mode"] = "auto"
        if self.settings.get("mode") == "off":
            self.point_hint_var.set("Không xử lý ảnh.")
        else:
            self._refresh_point_hint()

    def _refresh_point_hint(self):
        if self.settings.get("perspective_mode") == "manual":
            n = len(self.manual_points)
            self.point_hint_var.set(f"Bấm lần lượt 4 góc tờ giấy trên ảnh bên trái ({n}/4).")
        elif self.settings.get("perspective_mode") == "auto":
            self.point_hint_var.set("App sẽ tự dò biên tờ giấy; nếu không chắc chắn sẽ bỏ qua.")
        else:
            self.point_hint_var.set("Không sửa méo phối cảnh.")

    def _on_canvas_click(self, event):
        if self.settings.get("mode") != "manual" or self.settings.get("perspective_mode") != "manual":
            return
        meta = self._original_display_meta
        if not meta:
            return
        ox, oy, dw, dh, iw, ih = meta
        if not (ox <= event.x <= ox + dw and oy <= event.y <= oy + dh):
            return
        nx = (event.x - ox) / max(1.0, float(dw))
        ny = (event.y - oy) / max(1.0, float(dh))
        if len(self.manual_points) >= 4:
            self.manual_points = []
        self.manual_points.append([float(np.clip(nx, 0, 1)), float(np.clip(ny, 0, 1))])
        if len(self.manual_points) == 4:
            self.settings["perspective_points"] = deepcopy(self.manual_points)
        else:
            self.settings.pop("perspective_points", None)
        self._refresh_point_hint()
        self._redraw_original()
        if len(self.manual_points) == 4:
            self._schedule_preview()

    def _schedule_preview(self):
        if self._preview_job is not None:
            try:
                self.after_cancel(self._preview_job)
            except Exception:
                pass
        self._preview_job = self.after(180, self._start_preview)

    def _start_preview(self):
        self._preview_job = None
        if self.preview_source is None:
            self.info_var.set("Hãy chọn ít nhất một ảnh để xem trước.")
            self._redraw_original()
            self._redraw_processed()
            return
        self._preview_generation += 1
        generation = self._preview_generation
        settings = deepcopy(self.settings)
        if settings.get("perspective_mode") == "manual" and len(self.manual_points) == 4:
            settings["perspective_points"] = deepcopy(self.manual_points)
        elif settings.get("perspective_mode") == "manual":
            settings.pop("perspective_points", None)
        source = self.preview_source.copy()
        self.info_var.set("Đang cập nhật preview…")

        def worker():
            try:
                cfg = DocumentPreprocessConfig.from_dict(settings)
                result = DocumentPreprocessor(cfg).process(source)
                self.after(0, lambda: self._finish_preview(generation, source, result.image, result.info))
            except Exception as exc:
                error = str(exc)
                self.after(0, lambda err=error: self._preview_error(generation, err))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_preview(self, generation, source, processed, info):
        if self._closed or generation != self._preview_generation:
            return
        self._last_info = info or {}
        q = int(self.settings.get("quarter_turn", 0) or 0)
        self._original_display = rotate_quarter(source, q) if q else source
        self._processed_display = processed
        steps = info.get("steps", []) or []
        if self.settings.get("mode") == "off":
            text = "Đang tắt preprocessing."
        elif steps:
            text = "Đã áp dụng: " + " → ".join(str(x) for x in steps)
        else:
            text = "Ảnh hiện tại đủ tốt; không cần chỉnh thêm."
        self.info_var.set(text)
        self._redraw_original()
        self._redraw_processed()

    def _preview_error(self, generation, error):
        if generation != self._preview_generation:
            return
        self.info_var.set("Không tạo được preview: " + error)

    @staticmethod
    def _fit_image(image_bgr: np.ndarray, width: int, height: int):
        h, w = image_bgr.shape[:2]
        scale = min(width / max(1, w), height / max(1, h))
        dw, dh = max(1, int(w * scale)), max(1, int(h * scale))
        resized = cv2.resize(image_bgr, (dw, dh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(Image.fromarray(rgb)), dw, dh

    def _redraw_original(self):
        if not hasattr(self, "original_canvas"):
            return
        c = self.original_canvas
        c.delete("all")
        image = self._original_display
        if image is None and self.preview_source is not None:
            q = int(self.settings.get("quarter_turn", 0) or 0)
            image = rotate_quarter(self.preview_source, q) if q else self.preview_source
        if image is None:
            c.create_text(max(20, c.winfo_width()/2), max(20, c.winfo_height()/2), text="Chưa có ảnh", fill="#98A2B3")
            return
        cw, ch = max(40, c.winfo_width()-12), max(40, c.winfo_height()-12)
        photo, dw, dh = self._fit_image(image, cw, ch)
        self._photo_original = photo
        ox = max(6, (c.winfo_width()-dw)//2)
        oy = max(6, (c.winfo_height()-dh)//2)
        c.create_image(ox, oy, image=photo, anchor="nw")
        self._original_display_meta = (ox, oy, dw, dh, image.shape[1], image.shape[0])

        points = []
        if self.settings.get("perspective_mode") == "manual":
            points = self.manual_points
        elif self._last_info.get("perspective_points"):
            # Info points are absolute in preview working image; normalize for overlay.
            pts = np.asarray(self._last_info.get("perspective_points"), dtype=float)
            if pts.shape == (4, 2):
                points = [[float(x/max(1,image.shape[1])), float(y/max(1,image.shape[0]))] for x,y in pts]
        xy = []
        for i, (nx, ny) in enumerate(points[:4], 1):
            x = ox + float(nx) * dw
            y = oy + float(ny) * dh
            xy.append((x, y))
            c.create_oval(x-6, y-6, x+6, y+6, fill="#2F6FED", outline="#FFFFFF", width=2)
            c.create_text(x+10, y-10, text=str(i), fill="#FFFFFF", anchor="sw", font=("Segoe UI", 9, "bold"))
        if len(xy) == 4:
            for a, b in zip(xy, xy[1:]+xy[:1]):
                c.create_line(a[0], a[1], b[0], b[1], fill="#2F6FED", width=2)

    def _redraw_processed(self):
        if not hasattr(self, "processed_canvas"):
            return
        c = self.processed_canvas
        c.delete("all")
        image = getattr(self, "_processed_display", None)
        if image is None:
            c.create_text(max(20, c.winfo_width()/2), max(20, c.winfo_height()/2), text="Preview", fill="#98A2B3")
            return
        cw, ch = max(40, c.winfo_width()-12), max(40, c.winfo_height()-12)
        photo, dw, dh = self._fit_image(image, cw, ch)
        self._photo_processed = photo
        ox = max(6, (c.winfo_width()-dw)//2)
        oy = max(6, (c.winfo_height()-dh)//2)
        c.create_image(ox, oy, image=photo, anchor="nw")

    def _apply(self, scope: str):
        settings = deepcopy(self.settings)
        if settings.get("perspective_mode") == "manual":
            if len(self.manual_points) != 4:
                messagebox.showwarning("Chưa đủ 4 góc", "Hãy chọn đủ 4 góc tài liệu, hoặc đổi Perspective sang Tự dò/Bỏ qua.", parent=self)
                return
            settings["perspective_points"] = deepcopy(self.manual_points)
        else:
            settings.pop("perspective_points", None)

        if scope == "all":
            # Never propagate one page's manual corners to every image.
            global_settings = deepcopy(settings)
            if global_settings.get("perspective_mode") == "manual":
                global_settings["perspective_mode"] = "auto"
                global_settings.pop("perspective_points", None)
            self.on_apply("all", self.image_path, global_settings)
        else:
            self.on_apply("one", self.image_path, settings)
        self.destroy()

    def destroy(self):
        self._closed = True
        super().destroy()

    def _center(self):
        try:
            self.update_idletasks()
            sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
            w, h = self.winfo_width(), self.winfo_height()
            self.geometry(f"+{max(0,(sw-w)//2)}+{max(0,(sh-h)//2)}")
        except Exception:
            pass
