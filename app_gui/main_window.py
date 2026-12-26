from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from copy import deepcopy
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import customtkinter as ctk

from .curl_import import infer_api_style, parse_curl
from .history_store import ConversionHistoryStore
from .mobile_dialog import MobileReceiverDialog
from .preprocess_dialog import PreprocessDialog
from .log_bridge import RedirectedOutput, TeeLineWriter, friendly_status_from_log
from .settings_store import UserSettingsStore
from runtime_paths import user_data_path


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NEW_API_PROFILE_LABEL = "＋ Thêm cấu hình mới"

# -----------------------------------------------------------------------------
# Visual tokens
# -----------------------------------------------------------------------------
APP_BG = "#F6F8FC"
CARD_BG = "#FFFFFF"
BORDER = "#E6EBF2"
TEXT = "#172033"
TEXT_2 = "#667085"
TEXT_3 = "#98A2B3"
PRIMARY = "#2F6FED"
PRIMARY_HOVER = "#245ED0"
PRIMARY_SOFT = "#EEF4FF"
PRIMARY_SOFT_HOVER = "#E5EEFF"
SUCCESS_BG = "#ECFDF3"
SUCCESS = "#067647"
SUCCESS_DOT = "#12B76A"
MUTED_BG = "#F2F4F7"
LOG_BG = "#0F172A"
LOG_BORDER = "#1E293B"


class MainWindow(ctk.CTkFrame):
    def __init__(self, master: ctk.CTk, config, model_manager, initial_logs: list[str] | None = None):
        super().__init__(master, fg_color=APP_BG, corner_radius=0)
        self.master = master
        self.config_data = config
        self.model_manager = model_manager

        self.files: list[Path] = []
        self.item_ids: dict[Path, str] = {}
        self.result_paths: dict[Path, Path] = {}
        self.history_store = ConversionHistoryStore()
        self.history_item_paths: dict[str, Path] = {}
        self.last_docx: Path | None = None
        self.last_output_dir: Path | None = None
        self.processing = False
        self.mobile_dialog: MobileReceiverDialog | None = None

        self.settings_store = UserSettingsStore()
        self.user_settings = self.settings_store.load()
        saved_output = str(self.user_settings.get("output_dir", "") or "").strip()
        self.output_root = Path(saved_output).expanduser() if saved_output else self.config_data.path("paths", "output_dir", default="output_app")
        self.ocr_mode_var = tk.StringVar(value="AI API" if self.user_settings.get("ocr_mode") == "api" else "Offline")
        self.api_profile_var = tk.StringVar(value=str(self.user_settings.get("selected_api_profile", "") or ""))
        self.output_path_var = tk.StringVar(value=self._compact_path(self.output_root))
        self.preprocess_settings: dict = deepcopy(self.user_settings.get("preprocess", {}) or {"mode": "auto"})
        self.preprocess_overrides: dict[Path, dict] = {}
        # Runtime/UI state for each image. This intentionally differs from the
        # preprocessing configuration: a page can be configured but not yet
        # actually normalized.
        self.preprocess_states: dict[Path, str] = {}
        self.preprocess_dialog: PreprocessDialog | None = None
        self.preprocess_summary_var = tk.StringVar(value="")
        self._run_use_ai = False
        self._run_ai_profile: dict = {}
        self._run_output_root = Path(self.output_root)
        self._run_preprocess_settings: dict = {}
        self._run_preprocess_overrides: dict[Path, dict] = {}

        self.ui_queue: queue.Queue = queue.Queue()
        self._log_visible = bool(config.get("ui", "show_technical_log", default=False))
        self._log_buffer: list[str] = list(initial_logs or [])
        self._session_log = self._make_log_path()
        self._worker_index = 1
        self._worker_total = 1
        self._progress_percent = 0

        self.pack(fill="both", expand=True)
        self._configure_window()
        self._configure_tree_style()
        self._build_ui()
        self.after(80, self._drain_ui_queue)

    # ------------------------------------------------------------------
    # Window / styles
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
        self.master.configure(fg_color=APP_BG)

        icon = self.config_data.path("branding", "icon")
        if sys.platform.startswith("win") and icon.exists():
            try:
                self.master.iconbitmap(str(icon))
            except Exception:
                pass
        self._center_window(w, h)

    def _configure_tree_style(self):
        # CustomTkinter chưa có data-table chính thức. Treeview vẫn là lựa chọn
        # ổn định nhất cho danh sách nhiều file; ta style nó để hòa với CTk.
        style = ttk.Style(self.master)
        try:
            style.theme_use("clam")
        except Exception:
            pass

        style.configure(
            "Modern.Treeview",
            font=("Segoe UI", 10),
            rowheight=38,
            background=CARD_BG,
            fieldbackground=CARD_BG,
            foreground="#344054",
            borderwidth=0,
            relief="flat",
        )
        style.configure(
            "Modern.Treeview.Heading",
            font=("Segoe UI", 9, "bold"),
            background="#F8FAFC",
            foreground=TEXT_2,
            relief="flat",
            borderwidth=0,
            padding=(10, 8),
        )
        style.map(
            "Modern.Treeview",
            background=[("selected", "#EAF1FF")],
            foreground=[("selected", "#1D2939")],
        )
        try:
            style.layout("Modern.Treeview", [("Treeview.treearea", {"sticky": "nswe"})])
        except tk.TclError:
            pass

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self):
        # ----------------------- Header -----------------------
        header = ctk.CTkFrame(self, fg_color=CARD_BG, corner_radius=0, height=92)
        header.pack(fill="x")
        header.pack_propagate(False)

        header_inner = ctk.CTkFrame(header, fg_color="transparent")
        header_inner.pack(fill="both", expand=True, padx=30, pady=18)

        title_wrap = ctk.CTkFrame(header_inner, fg_color="transparent")
        title_wrap.pack(side="left", fill="x", expand=True)

        ctk.CTkLabel(
            title_wrap,
            text=self.config_data.get("app_name", default="Image to Word"),
            text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=21, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            title_wrap,
            text="Chọn tài liệu, chuyển sang Word và nhận kết quả.",
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=12),
        ).pack(anchor="w", pady=(3, 0))

        load_text = "Sẵn sàng"
        if self.model_manager.load_seconds is not None:
            load_text = f"Sẵn sàng · {self.model_manager.load_seconds:.1f}s"

        ready = ctk.CTkFrame(header_inner, fg_color=SUCCESS_BG, corner_radius=10)
        ready.pack(side="right")
        ctk.CTkLabel(
            ready,
            text="●",
            text_color=SUCCESS_DOT,
            width=14,
            font=ctk.CTkFont(size=11),
        ).pack(side="left", padx=(11, 2), pady=7)
        ctk.CTkLabel(
            ready,
            text=load_text,
            text_color=SUCCESS,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).pack(side="left", padx=(2, 11), pady=7)

        # ----------------------- Main body -----------------------
        body = ctk.CTkFrame(self, fg_color=APP_BG, corner_radius=0)
        body.pack(fill="both", expand=True, padx=28, pady=(18, 24))

        # Step 1
        chooser = self._card(body)
        chooser.pack(fill="x")
        chooser_inner = ctk.CTkFrame(chooser, fg_color="transparent")
        chooser_inner.pack(fill="x", padx=20, pady=17)

        ctk.CTkLabel(
            chooser_inner,
            text="1. Chọn tài liệu",
            text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            chooser_inner,
            text="Một ảnh, nhiều ảnh hoặc toàn bộ ảnh trong một thư mục.",
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(anchor="w", pady=(3, 12))

        actions = ctk.CTkFrame(chooser_inner, fg_color="transparent")
        actions.pack(fill="x")
        for col in range(3):
            actions.grid_columnconfigure(col, weight=1, uniform="chooser")

        self._action_card(
            actions, 0, "Chọn ảnh", "Một hoặc nhiều ảnh", self.choose_images, primary=True
        )
        self._action_card(
            actions, 1, "Chọn thư mục", "Lấy toàn bộ ảnh trong thư mục", self.choose_folder
        )
        self._action_card(
            actions, 2, "Điện thoại", "Quét QR để gửi ảnh", self.open_mobile_receiver
        )

        # Tabs
        self.work_tabs = ctk.CTkTabview(
            body,
            fg_color="transparent",
            border_width=0,
            corner_radius=12,
            segmented_button_fg_color="#EEF1F6",
            segmented_button_selected_color=CARD_BG,
            segmented_button_selected_hover_color=CARD_BG,
            segmented_button_unselected_color="#EEF1F6",
            segmented_button_unselected_hover_color="#E6EAF0",
            text_color=TEXT_2,
            text_color_disabled=TEXT_3,
            command=self._on_tab_change,
        )
        self.work_tabs.pack(fill="both", expand=True, pady=(12, 0))
        self.convert_tab = self.work_tabs.add("Chuyển đổi")
        self.history_tab = self.work_tabs.add("Lịch sử chuyển")
        self.tech_tab = self.work_tabs.add("Nhật ký kỹ thuật")
        self.convert_tab.configure(fg_color=APP_BG)
        self.history_tab.configure(fg_color=APP_BG)
        self.tech_tab.configure(fg_color=APP_BG)

        # ----------------------- Convert tab -----------------------
        middle = ctk.CTkFrame(self.convert_tab, fg_color=APP_BG, corner_radius=0)
        middle.pack(fill="both", expand=True, pady=(4, 0))

        # file list
        list_card = self._card(middle)
        list_card.pack(side="left", fill="both", expand=True)

        list_inner = ctk.CTkFrame(list_card, fg_color="transparent")
        list_inner.pack(fill="both", expand=True, padx=18, pady=16)

        list_head = ctk.CTkFrame(list_inner, fg_color="transparent")
        list_head.pack(fill="x", pady=(0, 10))
        ctk.CTkLabel(
            list_head,
            text="2. Tài liệu cần chuyển",
            text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).pack(side="left")
        self.count_var = tk.StringVar(value="0 tài liệu")
        ctk.CTkLabel(
            list_head,
            textvariable=self.count_var,
            text_color=TEXT_3,
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(side="left", padx=(10, 0))

        ctk.CTkButton(
            list_head,
            text="Xóa danh sách",
            command=self.clear_files,
            width=90,
            height=28,
            fg_color="transparent",
            hover_color="#F2F4F7",
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            corner_radius=7,
        ).pack(side="right")
        ctk.CTkButton(
            list_head,
            text="Bỏ mục đã chọn",
            command=self.remove_selected,
            width=110,
            height=28,
            fg_color="transparent",
            hover_color="#F2F4F7",
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=11),
            corner_radius=7,
        ).pack(side="right", padx=(0, 3))

        tree_shell = ctk.CTkFrame(
            list_inner,
            fg_color=CARD_BG,
            corner_radius=9,
            border_width=1,
            border_color=BORDER,
        )
        tree_shell.pack(fill="both", expand=True)

        tree_wrap = tk.Frame(tree_shell, bg=CARD_BG, bd=0, highlightthickness=0)
        tree_wrap.pack(fill="both", expand=True, padx=1, pady=1)

        self.tree = ttk.Treeview(
            tree_wrap,
            columns=("name", "preprocess", "status", "result", "open"),
            show="headings",
            style="Modern.Treeview",
            selectmode="extended",
        )
        self.tree.heading("name", text="TÀI LIỆU")
        self.tree.heading("preprocess", text="CHUẨN HÓA")
        self.tree.heading("status", text="TRẠNG THÁI")
        self.tree.heading("result", text="KẾT QUẢ")
        self.tree.heading("open", text="MỞ FILE")
        self.tree.column("name", width=270, minwidth=180, anchor="w")
        self.tree.column("preprocess", width=145, minwidth=125, anchor="w")
        self.tree.column("status", width=125, minwidth=105, anchor="w")
        self.tree.column("result", width=175, minwidth=130, anchor="w")
        self.tree.column("open", width=72, minwidth=68, anchor="center", stretch=False)
        self.tree.bind("<Button-1>", self._on_result_tree_click, add="+")
        self.tree.bind("<Double-1>", self._on_result_tree_double_click, add="+")

        tree_scroll = ctk.CTkScrollbar(
            tree_wrap,
            orientation="vertical",
            command=self.tree.yview,
            width=12,
            button_color="#CBD5E1",
            button_hover_color="#94A3B8",
            fg_color=CARD_BG,
        )
        self.tree.configure(yscrollcommand=tree_scroll.set)
        tree_scroll.pack(side="right", fill="y", padx=(1, 2), pady=3)
        self.tree.pack(side="left", fill="both", expand=True)

        # right sidebar
        side = ctk.CTkFrame(middle, fg_color="transparent", width=360)
        side.pack(side="right", fill="y", padx=(12, 0))
        side.pack_propagate(False)

        process_card = self._card(side)
        process_card.pack(fill="both", expand=True)

        # Keep the primary action visible even on short screens. Settings and
        # result details may scroll, while progress + Convert stay pinned at
        # the bottom of the card.
        action_footer = ctk.CTkFrame(process_card, fg_color=CARD_BG, corner_radius=0)
        action_footer.pack(side="bottom", fill="x", padx=20, pady=(8, 18))

        p = ctk.CTkScrollableFrame(
            process_card,
            fg_color="transparent",
            corner_radius=0,
            scrollbar_fg_color="transparent",
            scrollbar_button_color="#D0D5DD",
            scrollbar_button_hover_color="#98A2B3",
        )
        p.pack(side="top", fill="both", expand=True, padx=(20, 10), pady=(18, 0))

        # Header
        process_head = ctk.CTkFrame(p, fg_color="transparent")
        process_head.pack(fill="x")
        ctk.CTkLabel(
            process_head,
            text="3. Chuyển sang Word",
            text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=15, weight="bold"),
        ).pack(side="left")
        ctk.CTkLabel(
            process_head,
            text="DOCX",
            text_color="#2457C5",
            fg_color=PRIMARY_SOFT,
            corner_radius=6,
            width=48,
            height=23,
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
        ).pack(side="right")

        ctk.CTkLabel(
            p,
            text="Phương thức nhận dạng",
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(anchor="w", pady=(14, 6))

        # CTkSegmentedButton chỉ có một text_color cho cả trạng thái selected /
        # unselected. Dùng hai CTkButton giúp chữ active luôn trắng, dễ đọc.
        mode_group = ctk.CTkFrame(
            p,
            fg_color="#F2F4F7",
            corner_radius=9,
            height=36,
        )
        mode_group.pack(fill="x")
        mode_group.grid_columnconfigure((0, 1), weight=1, uniform="ocr-mode")
        mode_group.grid_propagate(False)

        self.offline_mode_btn = ctk.CTkButton(
            mode_group,
            text="Offline",
            command=lambda: self._on_ocr_mode_changed("Offline"),
            height=32,
            corner_radius=7,
            border_width=0,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        )
        self.offline_mode_btn.grid(row=0, column=0, sticky="nsew", padx=(2, 1), pady=2)

        self.api_mode_btn = ctk.CTkButton(
            mode_group,
            text="AI API",
            command=lambda: self._on_ocr_mode_changed("AI API"),
            height=32,
            corner_radius=7,
            border_width=0,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        )
        self.api_mode_btn.grid(row=0, column=1, sticky="nsew", padx=(1, 2), pady=2)

        # API profile
        api_row = ctk.CTkFrame(p, fg_color="transparent")
        api_row.pack(fill="x", pady=(8, 0))
        api_row.grid_columnconfigure(0, weight=1)
        self.api_profile_combo = ctk.CTkComboBox(
            api_row,
            variable=self.api_profile_var,
            values=self._api_profile_names() or ["Chưa có cấu hình"],
            height=32,
            state="readonly",
            command=self._on_api_profile_selected,
            fg_color="#FFFFFF",
            border_color=BORDER,
            border_width=1,
            button_color="#EEF4FF",
            button_hover_color="#E5EEFF",
            text_color=TEXT,
            dropdown_fg_color="#FFFFFF",
            dropdown_hover_color=PRIMARY_SOFT,
            dropdown_text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            dropdown_font=ctk.CTkFont(family="Segoe UI", size=10),
            corner_radius=8,
        )
        self.api_profile_combo.grid(row=0, column=0, sticky="ew", padx=(0, 7))
        self.api_settings_btn = ctk.CTkButton(
            api_row,
            text="Cấu hình",
            width=82,
            height=32,
            command=self.open_api_settings,
            fg_color=PRIMARY_SOFT,
            hover_color=PRIMARY_SOFT_HOVER,
            text_color="#2457C5",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
            corner_radius=8,
        )
        self.api_settings_btn.grid(row=0, column=1)

        # Unified document preprocessing. The preview dialog can work globally
        # or store a one-image override (including 4 manual perspective corners).
        prep_box = ctk.CTkFrame(
            p, fg_color="#F8FAFC", border_width=1, border_color=BORDER, corner_radius=10
        )
        prep_box.pack(fill="x", pady=(10, 0))
        prep_top = ctk.CTkFrame(prep_box, fg_color="transparent")
        prep_top.pack(fill="x", padx=12, pady=(9, 2))
        ctk.CTkLabel(
            prep_top, text="Chuẩn hóa ảnh", text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
        ).pack(side="left")
        ctk.CTkButton(
            prep_top, text="Xem trước / chỉnh", width=105, height=25,
            command=self.open_preprocess_settings, fg_color="transparent",
            hover_color="#E9EEF5", text_color="#2457C5",
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"), corner_radius=6,
        ).pack(side="right")
        ctk.CTkLabel(
            prep_box, textvariable=self.preprocess_summary_var, text_color="#475467",
            font=ctk.CTkFont(family="Segoe UI", size=9), wraplength=305, justify="left",
        ).pack(fill="x", anchor="w", padx=12, pady=(0, 9))
        self._refresh_preprocess_summary()

        # Output folder - tách thành một khối để đường dẫn dễ đọc hơn.
        output_box = ctk.CTkFrame(
            p,
            fg_color="#F8FAFC",
            border_width=1,
            border_color=BORDER,
            corner_radius=10,
        )
        output_box.pack(fill="x", pady=(12, 0))

        output_top = ctk.CTkFrame(output_box, fg_color="transparent")
        output_top.pack(fill="x", padx=12, pady=(9, 2))
        ctk.CTkLabel(
            output_top,
            text="Thư mục lưu",
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
        ).pack(side="left")
        ctk.CTkButton(
            output_top,
            text="Đổi thư mục",
            width=82,
            height=25,
            command=self.choose_output_folder,
            fg_color="transparent",
            hover_color="#E9EEF5",
            text_color="#2457C5",
            border_width=0,
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
            corner_radius=6,
        ).pack(side="right")

        self.output_path_label = ctk.CTkLabel(
            output_box,
            textvariable=self.output_path_var,
            text_color="#475467",
            font=ctk.CTkFont(family="Segoe UI", size=9),
            wraplength=305,
            justify="left",
        )
        self.output_path_label.pack(fill="x", anchor="w", padx=12, pady=(0, 10))

        self._refresh_api_controls()

        # Sticky action footer: status, progress and the main button never get
        # pushed below the visible area when new settings are added above.
        footer_divider = ctk.CTkFrame(action_footer, fg_color=BORDER, height=1, corner_radius=0)
        footer_divider.pack(fill="x", pady=(0, 9))

        progress_head = ctk.CTkFrame(action_footer, fg_color="transparent")
        progress_head.pack(fill="x", pady=(0, 5))

        self.status_var = tk.StringVar(value="Chưa có tài liệu")
        ctk.CTkLabel(
            progress_head,
            textvariable=self.status_var,
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            wraplength=250,
            justify="left",
        ).pack(side="left", fill="x", expand=True, anchor="w")

        self.progress_label = tk.StringVar(value="0%")
        ctk.CTkLabel(
            progress_head,
            textvariable=self.progress_label,
            text_color="#667085",
            font=ctk.CTkFont(family="Segoe UI", size=9, weight="bold"),
        ).pack(side="right", padx=(8, 0))

        self.progress = ctk.CTkProgressBar(
            action_footer,
            height=6,
            corner_radius=4,
            fg_color="#E9EEF5",
            progress_color=PRIMARY,
        )
        self.progress.pack(fill="x")
        self.progress.set(0)

        self.convert_btn = ctk.CTkButton(
            action_footer,
            text="Chuyển sang Word",
            command=self.start_processing,
            state="disabled",
            height=44,
            corner_radius=10,
            fg_color="#B8C7E8",
            hover_color="#B8C7E8",
            text_color="#FFFFFF",
            text_color_disabled="#FFFFFF",
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
        )
        self.convert_btn.pack(fill="x", pady=(11, 0))

        # Kết quả stays in the scrollable area above the sticky action footer.
        # hình thấp. Hai nút này luôn nằm ngay dưới nút chuyển đổi.
        divider = ctk.CTkFrame(p, fg_color=BORDER, height=1, corner_radius=0)
        divider.pack(fill="x", pady=(15, 11))

        result_head = ctk.CTkFrame(p, fg_color="transparent")
        result_head.pack(fill="x")
        ctk.CTkLabel(
            result_head,
            text="Kết quả",
            text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        ).pack(side="left")

        self.result_var = tk.StringVar(value="Chưa có file Word được tạo.")
        ctk.CTkLabel(
            p,
            textvariable=self.result_var,
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=9),
            wraplength=310,
            justify="left",
        ).pack(fill="x", anchor="w", pady=(4, 8))

        result_buttons = ctk.CTkFrame(p, fg_color="transparent")
        result_buttons.pack(fill="x")
        result_buttons.grid_columnconfigure((0, 1), weight=1, uniform="result")

        self.open_word_btn = ctk.CTkButton(
            result_buttons,
            text="Mở Word",
            command=self.open_last_docx,
            state="disabled",
            height=34,
            corner_radius=8,
            fg_color=PRIMARY_SOFT,
            hover_color=PRIMARY_SOFT_HOVER,
            text_color="#2457C5",
            text_color_disabled="#A6B3C8",
            border_width=1,
            border_color="#D9E5FF",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        )
        self.open_word_btn.grid(row=0, column=0, sticky="ew", padx=(0, 5))

        self.open_folder_btn = ctk.CTkButton(
            result_buttons,
            text="Mở thư mục",
            command=self.open_last_output,
            state="normal" if self.output_root.exists() else "disabled",
            height=34,
            corner_radius=8,
            fg_color="#FFFFFF",
            hover_color="#F2F4F7",
            text_color="#344054",
            text_color_disabled="#A6B3C8",
            border_width=1,
            border_color=BORDER,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        )
        self.open_folder_btn.grid(row=0, column=1, sticky="ew", padx=(5, 0))

        # ----------------------- Conversion history tab -----------------------
        history_card = self._card(self.history_tab)
        history_card.pack(fill="both", expand=True, pady=(4, 0))

        history_header = ctk.CTkFrame(history_card, fg_color="transparent")
        history_header.pack(fill="x", padx=18, pady=(16, 10))

        history_title = ctk.CTkFrame(history_header, fg_color="transparent")
        history_title.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(
            history_title,
            text="Lịch sử chuyển đổi",
            text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            history_title,
            text="Lưu lại các lần chuyển gần đây để bạn có thể mở lại file Word nhanh hơn.",
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(anchor="w", pady=(2, 0))

        history_actions = ctk.CTkFrame(history_header, fg_color="transparent")
        history_actions.pack(side="right")
        ctk.CTkButton(
            history_actions,
            text="Làm mới",
            command=self._refresh_history_table,
            width=82,
            height=32,
            corner_radius=8,
            fg_color=PRIMARY_SOFT,
            hover_color=PRIMARY_SOFT_HOVER,
            text_color="#2457C5",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        ).pack(side="left", padx=(0, 7))
        ctk.CTkButton(
            history_actions,
            text="Xóa lịch sử",
            command=self._clear_conversion_history,
            width=96,
            height=32,
            corner_radius=8,
            fg_color=MUTED_BG,
            hover_color="#E9EDF2",
            text_color="#475467",
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(side="left")

        history_shell = ctk.CTkFrame(
            history_card,
            fg_color=CARD_BG,
            corner_radius=9,
            border_width=1,
            border_color=BORDER,
        )
        history_shell.pack(fill="both", expand=True, padx=18, pady=(0, 18))
        history_wrap = tk.Frame(history_shell, bg=CARD_BG, bd=0, highlightthickness=0)
        history_wrap.pack(fill="both", expand=True, padx=1, pady=1)

        self.history_tree = ttk.Treeview(
            history_wrap,
            columns=("time", "source", "mode", "status", "result", "open"),
            show="headings",
            style="Modern.Treeview",
            selectmode="browse",
        )
        self.history_tree.heading("time", text="THỜI GIAN")
        self.history_tree.heading("source", text="TÀI LIỆU")
        self.history_tree.heading("mode", text="NHẬN DẠNG")
        self.history_tree.heading("status", text="TRẠNG THÁI")
        self.history_tree.heading("result", text="KẾT QUẢ")
        self.history_tree.heading("open", text="MỞ FILE")
        self.history_tree.column("time", width=145, minwidth=125, anchor="w", stretch=False)
        self.history_tree.column("source", width=260, minwidth=180, anchor="w")
        self.history_tree.column("mode", width=110, minwidth=95, anchor="w", stretch=False)
        self.history_tree.column("status", width=105, minwidth=90, anchor="w", stretch=False)
        self.history_tree.column("result", width=250, minwidth=170, anchor="w")
        self.history_tree.column("open", width=86, minwidth=78, anchor="center", stretch=False)
        self.history_tree.bind("<Button-1>", self._on_history_tree_click, add="+")
        self.history_tree.bind("<Double-1>", self._on_history_tree_double_click, add="+")

        history_scroll = ctk.CTkScrollbar(
            history_wrap,
            orientation="vertical",
            command=self.history_tree.yview,
            width=12,
            button_color="#CBD5E1",
            button_hover_color="#94A3B8",
            fg_color=CARD_BG,
        )
        self.history_tree.configure(yscrollcommand=history_scroll.set)
        history_scroll.pack(side="right", fill="y", padx=(1, 2), pady=3)
        self.history_tree.pack(side="left", fill="both", expand=True)
        self._refresh_history_table()

        # ----------------------- Technical log tab -----------------------
        tech_card = self._card(self.tech_tab)
        tech_card.pack(fill="both", expand=True, pady=(4, 0))

        tech_header = ctk.CTkFrame(tech_card, fg_color="transparent")
        tech_header.pack(fill="x", padx=18, pady=(16, 10))

        tech_title = ctk.CTkFrame(tech_header, fg_color="transparent")
        tech_title.pack(side="left", fill="x", expand=True)
        ctk.CTkLabel(
            tech_title,
            text="Nhật ký kỹ thuật",
            text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=14, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            tech_title,
            text="Dùng khi cần kiểm tra lỗi hoặc gửi thông tin cho kỹ thuật viên.",
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(anchor="w", pady=(2, 0))

        tech_actions = ctk.CTkFrame(tech_header, fg_color="transparent")
        tech_actions.pack(side="right")
        ctk.CTkButton(
            tech_actions,
            text="Sao chép",
            command=self._copy_log,
            width=92,
            height=32,
            corner_radius=8,
            fg_color=PRIMARY_SOFT,
            hover_color=PRIMARY_SOFT_HOVER,
            text_color="#2457C5",
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).pack(side="left", padx=(0, 7))
        ctk.CTkButton(
            tech_actions,
            text="Xóa hiển thị",
            command=self._clear_log_view,
            width=105,
            height=32,
            corner_radius=8,
            fg_color=MUTED_BG,
            hover_color="#E9EDF2",
            text_color="#475467",
            font=ctk.CTkFont(family="Segoe UI", size=11),
        ).pack(side="left")

        log_shell = ctk.CTkFrame(
            tech_card,
            fg_color=LOG_BG,
            corner_radius=10,
            border_width=1,
            border_color=LOG_BORDER,
        )
        log_shell.pack(fill="both", expand=True, padx=18, pady=(0, 18))

        self._log_view = ctk.CTkTextbox(
            log_shell,
            wrap="none",
            fg_color=LOG_BG,
            text_color="#E5E7EB",
            border_width=0,
            corner_radius=9,
            font=("Consolas", 11),
            scrollbar_button_color="#475569",
            scrollbar_button_hover_color="#64748B",
        )
        self._log_view.pack(fill="both", expand=True, padx=3, pady=3)

        if self._log_buffer:
            self._log_view.insert("end", "\n".join(self._log_buffer) + "\n")
        elif self._session_log.exists():
            try:
                existing = self._session_log.read_text(encoding="utf-8", errors="replace")
                if existing:
                    self._log_view.insert("end", existing)
            except Exception:
                pass
        self._log_view.see("end")
        self._log_view.configure(state="disabled")

        if self._log_visible:
            self.after(200, lambda: self.work_tabs.set("Nhật ký kỹ thuật"))

    def _on_tab_change(self):
        current_tab = self.work_tabs.get()
        if current_tab == "Nhật ký kỹ thuật" and self._log_view is not None:
            self.after(30, lambda: self._log_view.see("end"))
        elif current_tab == "Lịch sử chuyển":
            self.after(30, self._refresh_history_table)

    # ------------------------------------------------------------------
    # Persistent user settings
    # ------------------------------------------------------------------
    @staticmethod
    def _compact_path(path: Path, max_chars: int = 42) -> str:
        text = str(Path(path))
        if len(text) <= max_chars:
            return text
        return "…" + text[-(max_chars - 1):]

    def _api_profile_names(self) -> list[str]:
        names = []
        for item in self.user_settings.get("api_profiles", []) or []:
            name = str(item.get("name", "")).strip()
            if name:
                names.append(name)
        return names

    def _selected_api_profile(self) -> dict | None:
        name = self.api_profile_var.get().strip()
        return self.settings_store.find_profile(self.user_settings, name)

    def _persist_user_settings(self):
        self.user_settings["output_dir"] = str(self.output_root)
        self.user_settings["ocr_mode"] = "api" if self.ocr_mode_var.get() == "AI API" else "offline"
        self.user_settings["selected_api_profile"] = self.api_profile_var.get().strip()
        persisted_preprocess = deepcopy(self.preprocess_settings or {"mode": "auto"})
        # Perspective corners belong to one concrete photo and must not be persisted globally.
        persisted_preprocess.pop("perspective_points", None)
        if persisted_preprocess.get("perspective_mode") == "manual":
            persisted_preprocess["perspective_mode"] = "auto"
        self.user_settings["preprocess"] = persisted_preprocess
        self.settings_store.save(self.user_settings)

    def _refresh_ocr_mode_buttons(self):
        """Update the custom Offline / AI API toggle styles.

        CTkSegmentedButton shares one text color for selected and unselected
        segments, so a custom two-button selector gives much better contrast.
        """
        active = self.ocr_mode_var.get()
        selected = {
            "fg_color": PRIMARY,
            "hover_color": PRIMARY_HOVER,
            "text_color": "#FFFFFF",
        }
        idle = {
            "fg_color": "transparent",
            "hover_color": "#E4E7EC",
            "text_color": "#475467",
        }
        if hasattr(self, "offline_mode_btn"):
            self.offline_mode_btn.configure(**(selected if active == "Offline" else idle))
        if hasattr(self, "api_mode_btn"):
            self.api_mode_btn.configure(**(selected if active == "AI API" else idle))

    def _refresh_api_controls(self):
        names = self._api_profile_names()
        if hasattr(self, "api_profile_combo"):
            self.api_profile_combo.configure(values=names or ["Chưa có cấu hình"])

        current = self.api_profile_var.get().strip()
        if names:
            if current not in names:
                current = names[0]
                self.api_profile_var.set(current)
        else:
            self.api_profile_var.set("")

        api_enabled = self.ocr_mode_var.get() == "AI API"
        if hasattr(self, "api_profile_combo"):
            self.api_profile_combo.configure(state="readonly" if api_enabled and names else "disabled")
        if hasattr(self, "api_settings_btn"):
            self.api_settings_btn.configure(state="normal")
        self._refresh_ocr_mode_buttons()

    def _on_ocr_mode_changed(self, value: str):
        self.ocr_mode_var.set("AI API" if value == "AI API" else "Offline")
        self.user_settings["ocr_mode"] = "api" if value == "AI API" else "offline"
        self._refresh_api_controls()
        self._persist_user_settings()

    def _on_api_profile_selected(self, value: str):
        if value == "Chưa có cấu hình":
            return
        self.api_profile_var.set(value)
        self.user_settings["selected_api_profile"] = value
        self._persist_user_settings()

    def choose_output_folder(self):
        if self.processing:
            return
        initial = self.output_root if self.output_root.exists() else self.output_root.parent
        folder = filedialog.askdirectory(title="Chọn thư mục lưu file Word", initialdir=str(initial))
        if not folder:
            return
        self.output_root = Path(folder).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.output_path_var.set(self._compact_path(self.output_root))
        self._persist_user_settings()
        if hasattr(self, "open_folder_btn"):
            self.open_folder_btn.configure(state="normal")
        # Log của phiên sau sẽ dùng thư mục mới; log hiện tại vẫn giữ nguyên.

    def open_api_settings(self):
        if self.processing:
            return

        win = ctk.CTkToplevel(self.master)
        win.title("Cấu hình AI API")
        win.geometry("720x790")
        win.minsize(650, 700)
        win.transient(self.master)
        win.grab_set()
        win.configure(fg_color=APP_BG)
        try:
            icon = self.config_data.path("branding", "icon")
            if sys.platform.startswith("win") and icon.exists():
                win.iconbitmap(str(icon))
        except Exception:
            pass

        shell = ctk.CTkFrame(win, fg_color=CARD_BG, corner_radius=12, border_width=1, border_color=BORDER)
        shell.pack(fill="both", expand=True, padx=18, pady=18)
        body = ctk.CTkScrollableFrame(shell, fg_color="transparent")
        body.pack(fill="both", expand=True, padx=12, pady=12)

        ctk.CTkLabel(
            body,
            text="Danh sách API OCR",
            text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=17, weight="bold"),
        ).pack(anchor="w")
        ctk.CTkLabel(
            body,
            text=(
                "Dán cURL từ tài liệu của nhà cung cấp để ứng dụng tự nhận URL, API key, model và kiểu API. "
                "Bạn vẫn có thể chỉnh thủ công bên dưới. API key được bảo vệ bằng Windows DPAPI khi lưu."
            ),
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            wraplength=620,
            justify="left",
        ).pack(anchor="w", pady=(4, 12))

        # cURL importer ---------------------------------------------------
        curl_card = ctk.CTkFrame(body, fg_color="#F8FAFC", corner_radius=10, border_width=1, border_color=BORDER)
        curl_card.pack(fill="x", pady=(0, 12))
        ctk.CTkLabel(
            curl_card, text="Nhập nhanh bằng cURL", text_color=TEXT,
            font=ctk.CTkFont(family="Segoe UI", size=11, weight="bold"),
        ).pack(anchor="w", padx=12, pady=(10, 4))
        curl_box = ctk.CTkTextbox(
            curl_card, height=118, fg_color="#FFFFFF", border_width=1, border_color=BORDER,
            text_color=TEXT, font=ctk.CTkFont(family="Consolas", size=10), wrap="word",
        )
        curl_box.pack(fill="x", padx=12, pady=(0, 8))
        curl_actions = ctk.CTkFrame(curl_card, fg_color="transparent")
        curl_actions.pack(fill="x", padx=12, pady=(0, 10))

        select_row = ctk.CTkFrame(body, fg_color="transparent")
        select_row.pack(fill="x")
        select_row.grid_columnconfigure(0, weight=1)
        profile_select_var = tk.StringVar(value=self.api_profile_var.get())
        profile_combo = ctk.CTkComboBox(
            select_row,
            variable=profile_select_var,
            values=self._api_profile_names() + [NEW_API_PROFILE_LABEL],
            state="readonly",
            height=34,
            fg_color="#FFFFFF",
            border_color=BORDER,
            button_color="#EEF4FF",
            button_hover_color="#E5EEFF",
            text_color=TEXT,
        )
        profile_combo.grid(row=0, column=0, sticky="ew", padx=(0, 8))
        add_profile_btn = ctk.CTkButton(
            select_row,
            text="＋ Thêm mới",
            width=96,
            height=34,
            fg_color=PRIMARY_SOFT,
            hover_color=PRIMARY_SOFT_HOVER,
            text_color="#2457C5",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        )
        add_profile_btn.grid(row=0, column=1)

        form = ctk.CTkFrame(body, fg_color="transparent")
        form.pack(fill="x", pady=(12, 0))
        form.grid_columnconfigure(1, weight=1)

        vars_ = {
            "name": tk.StringVar(),
            "base_url": tk.StringVar(),
            "api_key": tk.StringVar(),
            "model": tk.StringVar(),
            "batch_size": tk.StringVar(value="8"),
        }
        profile_meta = {"api_style": "auto", "extra_headers": {}}

        fields = [
            ("Tên cấu hình", "name", False),
            ("URL / Endpoint", "base_url", False),
            ("API Key", "api_key", True),
            ("Model", "model", False),
            ("Batch size", "batch_size", False),
        ]
        entries = {}
        for row, (label, key, secret) in enumerate(fields):
            ctk.CTkLabel(
                form, text=label, text_color=TEXT_2,
                font=ctk.CTkFont(family="Segoe UI", size=10),
            ).grid(row=row, column=0, sticky="w", padx=(0, 12), pady=6)
            entry = ctk.CTkEntry(
                form, textvariable=vars_[key], height=34, show="•" if secret else "",
                fg_color="#FFFFFF", border_color=BORDER, text_color=TEXT,
            )
            entry.grid(row=row, column=1, sticky="ew", pady=6)
            entries[key] = entry

        key_row = ctk.CTkFrame(body, fg_color="transparent")
        key_row.pack(fill="x", pady=(2, 0))
        show_key_var = tk.BooleanVar(value=False)

        def toggle_key():
            entries["api_key"].configure(show="" if show_key_var.get() else "•")

        ctk.CTkCheckBox(
            key_row, text="Hiện API key", variable=show_key_var, command=toggle_key,
            width=20, checkbox_width=17, checkbox_height=17, text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(side="left")

        status_var = tk.StringVar(value="")
        ctk.CTkLabel(
            body, textvariable=status_var, text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10), wraplength=620, justify="left",
        ).pack(anchor="w", pady=(8, 0))

        def reset_meta():
            profile_meta["api_style"] = "auto"
            profile_meta["extra_headers"] = {}

        def load_profile(name: str):
            if name == NEW_API_PROFILE_LABEL:
                for key in ("name", "base_url", "api_key", "model"):
                    vars_[key].set("")
                vars_["batch_size"].set("8")
                reset_meta()
                status_var.set("")
                return
            profile = self.settings_store.find_profile(self.user_settings, name)
            if not profile:
                return
            vars_["name"].set(str(profile.get("name", "")))
            vars_["base_url"].set(str(profile.get("base_url", "")))
            vars_["api_key"].set(str(profile.get("api_key", "")))
            vars_["model"].set(str(profile.get("model", "")))
            vars_["batch_size"].set(str(profile.get("batch_size", 8)))
            profile_meta["api_style"] = str(profile.get("api_style", "auto") or "auto")
            profile_meta["extra_headers"] = dict(profile.get("extra_headers", {}) or {})
            style = profile_meta["api_style"]
            status_var.set(f"Kiểu API: {style}")

        def update_combo(selected: str | None = None):
            names = self._api_profile_names()
            values = names + [NEW_API_PROFILE_LABEL]
            profile_combo.configure(values=values)
            if selected == NEW_API_PROFILE_LABEL:
                profile_select_var.set(NEW_API_PROFILE_LABEL)
            elif selected and selected in names:
                profile_select_var.set(selected)
            elif names:
                profile_select_var.set(names[0])
            else:
                profile_select_var.set(NEW_API_PROFILE_LABEL)
            load_profile(profile_select_var.get())

        def start_new_profile():
            profile_select_var.set(NEW_API_PROFILE_LABEL)
            load_profile(NEW_API_PROFILE_LABEL)
            try:
                entries["name"].focus_set()
            except Exception:
                pass

        def apply_curl(command: str, auto_save: bool = False):
            try:
                parsed = parse_curl(command)
            except Exception as exc:
                status_var.set(f"✗ Không đọc được cURL: {exc}")
                return

            profile_select_var.set(NEW_API_PROFILE_LABEL)
            vars_["name"].set(parsed.name)
            vars_["base_url"].set(parsed.url)
            vars_["api_key"].set(parsed.api_key)
            vars_["model"].set(parsed.model)
            vars_["batch_size"].set("8")
            profile_meta["api_style"] = parsed.api_style
            profile_meta["extra_headers"] = dict(parsed.extra_headers)

            # Không để key tiếp tục nằm rõ trong textbox sau khi đã parse.
            curl_box.delete("1.0", "end")
            messages = [f"✓ Đã nhận cURL · kiểu API: {parsed.api_style}"]
            messages.extend(parsed.warnings)
            if auto_save and parsed.api_key and parsed.model and not parsed.warnings:
                messages.append("Đang lưu cấu hình...")
            else:
                messages.append("Kiểm tra thông tin bên dưới rồi bấm Lưu cấu hình.")
            status_var.set(" ".join(messages))
            if auto_save and parsed.api_key and parsed.model and not parsed.warnings:
                save_profile()

        def paste_and_parse():
            try:
                command = win.clipboard_get()
            except Exception:
                status_var.set("Không đọc được clipboard. Hãy dán cURL vào ô rồi bấm ‘Nhận diện cURL’.")
                return
            curl_box.delete("1.0", "end")
            curl_box.insert("1.0", command)
            apply_curl(command, auto_save=True)

        def parse_box():
            apply_curl(curl_box.get("1.0", "end").strip(), auto_save=False)

        ctk.CTkButton(
            curl_actions, text="Dán cURL & lưu", command=paste_and_parse, height=32,
            fg_color=PRIMARY, hover_color=PRIMARY_HOVER,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        ).pack(side="left")
        ctk.CTkButton(
            curl_actions, text="Nhận diện cURL", command=parse_box, height=32,
            fg_color=PRIMARY_SOFT, hover_color=PRIMARY_SOFT_HOVER, text_color="#2457C5",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        ).pack(side="left", padx=(8, 0))

        add_profile_btn.configure(command=start_new_profile)

        def save_profile():
            name = vars_["name"].get().strip()
            base_url = vars_["base_url"].get().strip()
            api_key = vars_["api_key"].get().strip()
            model = vars_["model"].get().strip()
            try:
                batch_size = max(1, int(vars_["batch_size"].get().strip() or "8"))
            except ValueError:
                messagebox.showerror("Batch size không hợp lệ", "Batch size phải là số nguyên lớn hơn 0.", parent=win)
                return
            if not name or not base_url or not api_key or not model:
                messagebox.showwarning("Thiếu thông tin", "Hãy nhập tên cấu hình, URL, API Key và model.", parent=win)
                return
            if not base_url.lower().startswith(("http://", "https://")):
                messagebox.showwarning("URL không hợp lệ", "URL phải bắt đầu bằng http:// hoặc https://", parent=win)
                return

            api_style = str(profile_meta.get("api_style") or "auto")
            if api_style == "auto":
                api_style = infer_api_style(base_url)
            profiles = list(self.user_settings.get("api_profiles", []) or [])
            payload = {
                "name": name,
                "base_url": base_url,
                "api_key": api_key,
                "model": model,
                "api_style": api_style,
                "extra_headers": dict(profile_meta.get("extra_headers", {}) or {}),
                "batch_size": batch_size,
                "timeout_seconds": 60.0,
                "max_retries": 1,
                "max_tokens": 0,
            }
            replaced = False
            old_selected = profile_select_var.get()
            for i, item in enumerate(profiles):
                item_name = str(item.get("name", "")).strip()
                if item_name == name or (old_selected != NEW_API_PROFILE_LABEL and item_name == old_selected):
                    profiles[i] = payload
                    replaced = True
                    break
            if not replaced:
                profiles.append(payload)
            self.user_settings["api_profiles"] = profiles
            self.user_settings["selected_api_profile"] = name
            self.api_profile_var.set(name)
            self._persist_user_settings()
            self._refresh_api_controls()
            update_combo(name)
            status_var.set(f"✓ Đã lưu cấu hình ({api_style}). Lần sau chỉ cần chọn profile này.")

        def delete_profile():
            name = profile_select_var.get().strip()
            if not name or name == NEW_API_PROFILE_LABEL:
                return
            if not messagebox.askyesno("Xóa cấu hình", f"Xóa cấu hình ‘{name}’?", parent=win):
                return
            self.user_settings["api_profiles"] = [
                p for p in self.user_settings.get("api_profiles", []) or []
                if str(p.get("name", "")).strip() != name
            ]
            if self.api_profile_var.get() == name:
                remaining = self._api_profile_names()
                self.api_profile_var.set(remaining[0] if remaining else "")
            self._persist_user_settings()
            self._refresh_api_controls()
            update_combo(self.api_profile_var.get())
            status_var.set("Đã xóa cấu hình.")

        def test_profile():
            base_url = vars_["base_url"].get().strip()
            api_key = vars_["api_key"].get().strip()
            model = vars_["model"].get().strip()
            if not base_url or not api_key or not model:
                messagebox.showwarning("Thiếu thông tin", "Hãy nhập URL, API Key và model trước khi kiểm tra.", parent=win)
                return
            api_style = str(profile_meta.get("api_style") or "auto")
            if api_style == "auto":
                api_style = infer_api_style(base_url)
            status_var.set("Đang kiểm tra kết nối và khả năng đọc ảnh...")

            def worker():
                try:
                    ok, msg = self.model_manager.test_ai_connection(
                        base_url=base_url,
                        api_key=api_key,
                        model=model,
                        timeout_seconds=60.0,
                        extra_headers=dict(profile_meta.get("extra_headers", {}) or {}),
                        api_style=api_style,
                    )
                    self._post("api_test", win, ok, msg, status_var)
                except Exception as exc:
                    self._post("api_test", win, False, str(exc), status_var)

            threading.Thread(target=worker, daemon=True).start()

        profile_combo.configure(command=load_profile)
        initial = profile_select_var.get().strip()
        update_combo(initial if initial in self._api_profile_names() else None)

        buttons = ctk.CTkFrame(body, fg_color="transparent")
        buttons.pack(fill="x", pady=(14, 4))
        ctk.CTkButton(
            buttons, text="Lưu cấu hình", command=save_profile, height=36,
            fg_color=PRIMARY, hover_color=PRIMARY_HOVER,
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        ).pack(side="left")
        ctk.CTkButton(
            buttons, text="Kiểm tra API", command=test_profile, height=36,
            fg_color=PRIMARY_SOFT, hover_color=PRIMARY_SOFT_HOVER, text_color="#2457C5",
            font=ctk.CTkFont(family="Segoe UI", size=10, weight="bold"),
        ).pack(side="left", padx=(8, 0))
        ctk.CTkButton(
            buttons, text="Xóa", command=delete_profile, width=72, height=36,
            fg_color=MUTED_BG, hover_color="#E9EDF2", text_color="#475467",
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(side="left", padx=(8, 0))
        ctk.CTkButton(
            buttons, text="Đóng", command=win.destroy, width=72, height=36,
            fg_color=MUTED_BG, hover_color="#E9EDF2", text_color="#475467",
            font=ctk.CTkFont(family="Segoe UI", size=10),
        ).pack(side="right")

    # ------------------------------------------------------------------
    # Document preprocessing / preview
    # ------------------------------------------------------------------
    def _preprocess_config_for(self, path: Path) -> dict:
        path = Path(path).resolve()
        return self.preprocess_overrides.get(path, self.preprocess_settings or {"mode": "auto"})

    def _configured_preprocess_label(self, path: Path) -> str:
        path = Path(path).resolve()
        cfg = self._preprocess_config_for(path)
        mode = str(cfg.get("mode", "auto") or "auto").lower()
        if mode == "off":
            return "— Tắt"
        if path in self.preprocess_overrides:
            return "● Đã chỉnh riêng"
        if mode == "manual":
            return "● Thủ công"
        return "○ Chờ Auto"

    def _set_preprocess_state(self, path: Path, label: str | None = None):
        path = Path(path).resolve()
        if label is None:
            label = self._configured_preprocess_label(path)
            self.preprocess_states.pop(path, None)
        else:
            self.preprocess_states[path] = str(label)

        item_id = self.item_ids.get(path)
        if not item_id or not self.tree.exists(item_id):
            return
        values = list(self.tree.item(item_id, "values") or ())
        while len(values) < 5:
            values.append("—")
        values[1] = str(label)
        self.tree.item(item_id, values=tuple(values))

    def _refresh_preprocess_table_states(self, reset_runtime: bool = False):
        for path in list(self.files):
            resolved = Path(path).resolve()
            if reset_runtime or resolved not in self.preprocess_states:
                self._set_preprocess_state(resolved, None)
            else:
                self._set_preprocess_state(resolved, self.preprocess_states[resolved])

    @staticmethod
    def _completed_preprocess_label(out_dir: Path, config: dict) -> str:
        mode = str((config or {}).get("mode", "auto") or "auto").lower()
        if mode == "off":
            return "— Tắt"
        try:
            import json
            info_path = Path(out_dir) / "preprocess_info.json"
            info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
            steps = [str(v) for v in (info.get("steps") or []) if str(v).strip()]
            return "✓ Đã chuẩn hóa" if steps else "✓ Ảnh đạt chuẩn"
        except Exception:
            return "✓ Đã chuẩn hóa"

    def _refresh_preprocess_summary(self):
        mode = str((self.preprocess_settings or {}).get("mode", "auto") or "auto").lower()
        labels = {"auto": "Tự động", "manual": "Thủ công", "off": "Tắt"}
        text = labels.get(mode, "Tự động")
        if self.preprocess_overrides:
            text += f" · {len(self.preprocess_overrides)} ảnh có chỉnh riêng"
        if hasattr(self, "preprocess_summary_var"):
            self.preprocess_summary_var.set(text)
        if hasattr(self, "tree"):
            self._refresh_preprocess_table_states(reset_runtime=False)

    def _selected_input_path(self) -> Path | None:
        try:
            selected = self.tree.selection()
            if selected:
                path = self._path_for_tree_item(selected[0])
                if path is not None:
                    return path
        except Exception:
            pass
        return self.files[0] if self.files else None

    def open_preprocess_settings(self):
        if self.processing:
            return
        if self.preprocess_dialog is not None:
            try:
                if self.preprocess_dialog.winfo_exists():
                    self.preprocess_dialog.focus_force()
                    return
            except Exception:
                pass
        image_path = self._selected_input_path()
        override = self.preprocess_overrides.get(image_path) if image_path is not None else None
        try:
            self.preprocess_dialog = PreprocessDialog(
                self.master, image_path, deepcopy(self.preprocess_settings),
                deepcopy(override) if override else None, self._on_preprocess_apply,
            )
        except Exception as exc:
            messagebox.showerror("Không mở được preview", f"Không thể mở phần chuẩn hóa ảnh:\n{exc}")

    def _on_preprocess_apply(self, scope: str, image_path: Path | None, settings: dict):
        settings = deepcopy(settings or {"mode": "auto"})
        if scope == "one" and image_path is not None:
            path = Path(image_path).resolve()
            self.preprocess_overrides[path] = settings
            self._set_preprocess_state(path, None)
            self.status_var.set(f"Đã lưu chỉnh ảnh riêng cho {path.name}")
        else:
            settings.pop("perspective_points", None)
            if settings.get("perspective_mode") == "manual":
                settings["perspective_mode"] = "auto"
            self.preprocess_settings = settings
            # Applying globally intentionally resets old page-specific overrides.
            self.preprocess_overrides.clear()
            self.preprocess_states.clear()
            self.status_var.set("Đã cập nhật chế độ chuẩn hóa ảnh")
            self._persist_user_settings()
        self._refresh_preprocess_summary()
        self._refresh_preprocess_table_states(reset_runtime=False)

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

    def open_mobile_receiver(self):
        if self.processing:
            return
        if self.mobile_dialog is not None and self.mobile_dialog.is_open:
            self.mobile_dialog.focus()
            return
        try:
            self.mobile_dialog = MobileReceiverDialog(
                self.master,
                self.config_data.root_dir,
                self.ui_queue,
                app_name=self.config_data.get("app_name", default="ImageToWord"),
                receive_dir=self.config_data.path("paths", "received_dir", default="received"),
            )
        except Exception as exc:
            messagebox.showerror("Không thể nhận ảnh", f"Không mở được chức năng nhận ảnh từ điện thoại:\n{exc}")

    def choose_received(self):
        """Nạp lại toàn bộ ảnh đã nhận; giữ lại để tương thích code cũ."""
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
            prep_label = self._configured_preprocess_label(resolved)
            item_id = self.tree.insert(
                "", "end", values=(resolved.name, prep_label, "Chờ xử lý", "—", "—")
            )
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
                self.result_paths.pop(path, None)
                self.preprocess_overrides.pop(path, None)
                self.preprocess_states.pop(path, None)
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
        self.result_paths.clear()
        self.preprocess_overrides.clear()
        self.preprocess_states.clear()
        self._refresh_preprocess_summary()
        self.last_docx = None
        self.last_output_dir = None
        self.result_var.set("Sau khi hoàn tất, file Word sẽ xuất hiện ở đây.")
        self.open_word_btn.configure(state="disabled")
        self.open_folder_btn.configure(state="normal" if self.output_root.exists() else "disabled")
        self._sync_file_state()

    def _sync_file_state(self):
        n = len(self.files)
        self.count_var.set(f"{n} tài liệu")
        self._set_convert_button_enabled(bool(n and not self.processing))
        if n == 0 and not self.processing:
            self.status_var.set("Chưa có tài liệu")
            self._progress_percent = 0
            self.progress.set(0)
            self.progress_label.set("0%")

    def _set_convert_button_enabled(self, enabled: bool, text: str | None = None):
        kwargs = {
            "state": "normal" if enabled else "disabled",
            "fg_color": PRIMARY if enabled else "#B8C7E8",
            "hover_color": PRIMARY_HOVER if enabled else "#B8C7E8",
        }
        if text is not None:
            kwargs["text"] = text
        self.convert_btn.configure(**kwargs)

    # ------------------------------------------------------------------
    # Processing
    # ------------------------------------------------------------------
    def start_processing(self):
        if self.processing or not self.files:
            return
        if not self.model_manager.is_ready:
            messagebox.showerror("Chưa sẵn sàng", "Bộ xử lý tài liệu chưa tải xong.")
            return

        use_ai = self.ocr_mode_var.get() == "AI API"
        profile = self._selected_api_profile() if use_ai else None
        if use_ai:
            if not profile:
                messagebox.showwarning(
                    "Chưa có cấu hình AI",
                    "Hãy bấm ‘Cấu hình’ để lưu ít nhất một API trước khi dùng chế độ AI API.",
                )
                return
            missing = [
                label for label, key in (("Base URL", "base_url"), ("API Key", "api_key"), ("Model", "model"))
                if not str(profile.get(key, "")).strip()
            ]
            if missing:
                messagebox.showwarning("Cấu hình AI chưa đầy đủ", "Thiếu: " + ", ".join(missing))
                return

        try:
            self.output_root.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            messagebox.showerror("Không thể dùng thư mục lưu", f"Không thể tạo hoặc ghi vào:\n{self.output_root}\n\n{exc}")
            return

        self._persist_user_settings()
        # Snapshot trước khi chạy thread để worker không đọc Tk variables từ thread nền.
        self._run_use_ai = bool(use_ai)
        self._run_ai_profile = dict(profile or {})
        self._run_output_root = Path(self.output_root).expanduser().resolve()
        self._run_preprocess_settings = deepcopy(self.preprocess_settings or {"mode": "auto"})
        self._run_preprocess_overrides = {Path(k): deepcopy(v) for k, v in self.preprocess_overrides.items()}
        self.processing = True
        self._set_convert_button_enabled(False, text="Đang chuyển...")
        self.result_var.set("Đang xử lý. Bạn có thể theo dõi trạng thái phía trên.")
        self.open_word_btn.configure(state="disabled")
        self.open_folder_btn.configure(state="normal" if self.output_root.exists() else "disabled")
        self._append_debug("")
        self._append_debug("=" * 72)
        self._append_debug(f"BẮT ĐẦU CHUYỂN ĐỔI · {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
        self._append_debug("=" * 72)
        threading.Thread(target=self._process_worker, daemon=True).start()

    def _process_worker(self):
        total = len(self.files)
        successes = 0
        failures: list[tuple[Path, str]] = []
        output_root = Path(self._run_output_root)
        output_root.mkdir(parents=True, exist_ok=True)

        writer = TeeLineWriter(self._session_log, on_line=self._on_raw_log)
        with RedirectedOutput(writer):
            try:
                if self._run_use_ai:
                    profile = dict(self._run_ai_profile)
                    self.model_manager.configure_ai(
                        enabled=True,
                        base_url=str(profile.get("base_url", "")),
                        api_key=str(profile.get("api_key", "")),
                        model=str(profile.get("model", "")),
                        timeout_seconds=float(profile.get("timeout_seconds", 60.0) or 60.0),
                        max_retries=int(profile.get("max_retries", 1) or 0),
                        max_tokens=int(profile.get("max_tokens", 0) or 0),
                        batch_size=max(1, int(profile.get("batch_size", 8) or 8)),
                        extra_headers=dict(profile.get("extra_headers", {}) or {}),
                        api_style=str(profile.get("api_style", "auto") or "auto"),
                    )
                    print(f"[APP] OCR mode: AI API | profile={profile.get('name', '')} | model={profile.get('model', '')}")
                else:
                    self.model_manager.configure_ai(enabled=False)
                    print("[APP] OCR mode: Offline / VietOCR")
            except Exception as exc:
                self._post("finished", 0, [(Path("AI API"), str(exc))])
                return

            for index, image_path in enumerate(list(self.files), 1):
                self._worker_index = index
                self._worker_total = total
                if not image_path.exists():
                    error = "File không còn tồn tại"
                    failures.append((image_path, error))
                    self._post("item", image_path, "Lỗi", "Không tìm thấy file", None)
                    self._record_conversion_history(image_path, "Lỗi", None, 0.0, error)
                    continue

                base = int(((index - 1) / total) * 100)
                self._post("status", f"Đang xử lý {image_path.name} ({index}/{total})", base)
                self._post("item", image_path, "Đang xử lý", "—", None)
                started = time.perf_counter()
                out_dir = output_root / image_path.stem
                preprocess_cfg = {}
                try:
                    from src.core.output_safety import reserve_output_dir
                    out_dir = reserve_output_dir(output_root, image_path.stem)
                    preprocess_cfg = deepcopy(
                        self._run_preprocess_overrides.get(
                            image_path, self._run_preprocess_settings
                        )
                    )
                    if not isinstance(preprocess_cfg, dict):
                        raise ValueError("Cấu hình chuẩn hóa ảnh không hợp lệ")
                    print(
                        f"[APP] Preprocess: {preprocess_cfg.get('mode', 'auto')}"
                        + (" (per-image)" if image_path in self._run_preprocess_overrides else "")
                    )
                    if str(preprocess_cfg.get("mode", "auto") or "auto").lower() == "off":
                        self._post("preprocess_state", image_path, "— Tắt")
                    else:
                        self._post("preprocess_state", image_path, "… Đang chuẩn hóa")
                    docx = self.model_manager.process_image(
                        image_path, out_dir, preprocess_settings=preprocess_cfg
                    )
                    self._post(
                        "preprocess_state", image_path,
                        self._completed_preprocess_label(out_dir, preprocess_cfg),
                    )
                    elapsed = time.perf_counter() - started
                    successes += 1
                    self.last_docx = docx
                    self.last_output_dir = out_dir
                    self._post("item", image_path, "Hoàn tất", docx.name, docx)
                    self._record_conversion_history(image_path, "Hoàn tất", docx, elapsed, "")
                    self._post("debug", f"✓ {image_path.name} -> {docx} ({elapsed:.2f}s)")
                except Exception as exc:
                    elapsed = time.perf_counter() - started
                    error = str(exc) or type(exc).__name__
                    failures.append((image_path, error))
                    # Preserve the original traceback before any status/history updates.
                    print(traceback.format_exc())
                    try:
                        cfg = preprocess_cfg if isinstance(preprocess_cfg, dict) else {}
                        if (out_dir / "preprocess_info.json").exists():
                            self._post(
                                "preprocess_state", image_path,
                                self._completed_preprocess_label(out_dir, cfg),
                            )
                        elif str(cfg.get("mode", "auto") or "auto").lower() != "off":
                            self._post("preprocess_state", image_path, "⚠ Chưa hoàn tất")
                    except Exception as status_exc:
                        print(f"[APP] Không thể cập nhật trạng thái chuẩn hóa: {status_exc}")
                    self._post("item", image_path, "Lỗi", error[:55], None)
                    self._record_conversion_history(image_path, "Lỗi", None, elapsed, error)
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
                    current = self._progress_percent
                    self._set_progress(text, max(current, min(96, int(percent))))
                elif kind == "item":
                    path, status, result, result_path = payload
                    self._set_item(path, status, result, result_path)
                elif kind == "preprocess_state":
                    path, label = payload
                    self._set_preprocess_state(Path(path), str(label))
                elif kind == "history_refresh":
                    self._refresh_history_table()
                elif kind == "debug":
                    self._append_debug(str(payload[0]))
                elif kind == "finished":
                    self._finish_processing(payload[0], payload[1])
                elif kind == "api_test":
                    win, ok, msg, status_var = payload
                    try:
                        if win.winfo_exists():
                            status_var.set(("✓ " if ok else "✗ ") + str(msg))
                    except Exception:
                        pass
                elif kind == "mobile":
                    event = payload[0] if payload else {}
                    dialog = self.mobile_dialog
                    if dialog is not None and dialog.is_open:
                        dialog.handle_event(event)
                    if isinstance(event, dict) and event.get("type") == "files_received":
                        received = [Path(value) for value in event.get("paths", []) if value]
                        self.add_files(received)
                        if received:
                            self.status_var.set(f"Đã nhận {len(received)} ảnh từ điện thoại")
        except queue.Empty:
            pass
        if self.winfo_exists():
            self.after(80, self._drain_ui_queue)

    def _set_progress(self, text: str, percent: int):
        percent = max(0, min(100, int(percent)))
        self._progress_percent = percent
        self.status_var.set(text)
        self.progress.set(percent / 100.0)
        self.progress_label.set(f"{percent}%")

    def _set_item(self, path: Path, status: str, result: str, result_path: Path | None = None):
        path = Path(path)
        if result_path is not None:
            self.result_paths[path] = Path(result_path)
        elif status in {"Lỗi", "Đang xử lý", "Chờ xử lý"}:
            self.result_paths.pop(path, None)

        item_id = self.item_ids.get(path)
        if item_id and self.tree.exists(item_id):
            current = list(self.tree.item(item_id, "values") or ())
            while len(current) < 5:
                current.append("—")
            name = current[0] if current else path.name
            prep_text = current[1] if len(current) > 1 else self._configured_preprocess_label(path)
            target = self.result_paths.get(path)
            open_text = "Mở" if target is not None else "—"
            self.tree.item(item_id, values=(name, prep_text, status, result, open_text))

    def _path_for_tree_item(self, item_id: str) -> Path | None:
        for path, known_id in self.item_ids.items():
            if known_id == item_id:
                return path
        return None

    def _on_result_tree_click(self, event):
        if self.tree.identify_region(event.x, event.y) != "cell":
            return
        if self.tree.identify_column(event.x) != "#5":
            return
        item_id = self.tree.identify_row(event.y)
        if not item_id:
            return
        self.after_idle(lambda item=item_id: self._open_result_for_item(item))

    def _on_result_tree_double_click(self, event):
        item_id = self.tree.identify_row(event.y)
        if not item_id:
            return

        # Double-click the normalization column to preview/tune that exact page.
        if self.tree.identify_column(event.x) == "#2" and not self.processing:
            self.tree.selection_set(item_id)
            self.tree.focus(item_id)
            self.after_idle(self.open_preprocess_settings)
            return

        path = self._path_for_tree_item(item_id)
        if path is not None and path in self.result_paths:
            self.after_idle(lambda item=item_id: self._open_result_for_item(item))

    def _open_result_for_item(self, item_id: str):
        path = self._path_for_tree_item(item_id)
        if path is None:
            return
        target = self.result_paths.get(path)
        if target is None:
            return
        target = Path(target)
        if not target.exists():
            self.result_paths.pop(path, None)
            self._set_item(path, "Không tìm thấy", "File đã bị di chuyển hoặc xóa", None)
            messagebox.showwarning(
                "Không tìm thấy file",
                f"File kết quả không còn tồn tại:\n{target}\n\nCó thể file đã được di chuyển, đổi tên hoặc xóa.",
            )
            return
        self._open_path(target)

    def _record_conversion_history(
        self,
        source_path: Path,
        status: str,
        output_path: Path | None,
        elapsed: float,
        error: str,
    ):
        try:
            mode = "AI API" if self._run_use_ai else "Offline"
            profile_name = str(self._run_ai_profile.get("name", "") or "") if self._run_use_ai else ""
            self.history_store.append({
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "source_name": Path(source_path).name,
                "source_path": str(Path(source_path)),
                "status": status,
                "output_path": str(output_path) if output_path else "",
                "mode": mode,
                "api_profile": profile_name,
                "elapsed": float(elapsed or 0.0),
                "error": error or "",
            })
            self._post("history_refresh")
        except Exception as exc:
            self._post("debug", f"[APP] Không thể lưu lịch sử chuyển đổi: {exc}")

    def _refresh_history_table(self):
        tree = getattr(self, "history_tree", None)
        if tree is None or not tree.winfo_exists():
            return
        for item in tree.get_children():
            tree.delete(item)
        self.history_item_paths.clear()

        for entry in self.history_store.load():
            raw_time = str(entry.get("created_at", "") or "")
            try:
                dt = datetime.fromisoformat(raw_time)
                display_time = dt.strftime("%d/%m/%Y %H:%M")
            except Exception:
                display_time = raw_time[:16].replace("T", " ")

            source_name = str(entry.get("source_name", "") or "") or Path(str(entry.get("source_path", "") or "")).name
            mode = str(entry.get("mode", "") or "")
            profile = str(entry.get("api_profile", "") or "")
            if mode == "AI API" and profile:
                mode = f"AI · {profile}"
            status = str(entry.get("status", "") or "")
            output_text = ""
            open_text = "—"
            output_path = str(entry.get("output_path", "") or "").strip()
            if output_path:
                output = Path(output_path)
                output_text = output.name
                if output.exists():
                    open_text = "Mở"
                else:
                    open_text = "Không còn file"
            else:
                output_text = str(entry.get("error", "") or "")[:70] or "—"

            item_id = tree.insert(
                "",
                "end",
                values=(display_time, source_name, mode, status, output_text, open_text),
            )
            if output_path:
                self.history_item_paths[item_id] = Path(output_path)

    def _on_history_tree_click(self, event):
        if self.history_tree.identify_region(event.x, event.y) != "cell":
            return
        if self.history_tree.identify_column(event.x) != "#6":
            return
        item_id = self.history_tree.identify_row(event.y)
        if item_id:
            self.after_idle(lambda item=item_id: self._open_history_item(item))

    def _on_history_tree_double_click(self, event):
        item_id = self.history_tree.identify_row(event.y)
        if item_id and item_id in self.history_item_paths:
            self.after_idle(lambda item=item_id: self._open_history_item(item))

    def _open_history_item(self, item_id: str):
        target = self.history_item_paths.get(item_id)
        if target is None:
            return
        target = Path(target)
        if not target.exists():
            messagebox.showwarning(
                "Không tìm thấy file",
                f"File trong lịch sử không còn tồn tại:\n{target}\n\nCó thể file đã được di chuyển, đổi tên hoặc xóa.",
            )
            self._refresh_history_table()
            return
        self._open_path(target)

    def _clear_conversion_history(self):
        if not self.history_store.load():
            return
        if not messagebox.askyesno(
            "Xóa lịch sử",
            "Bạn có chắc muốn xóa toàn bộ lịch sử chuyển đổi?\n\nCác file Word đã tạo sẽ không bị xóa.",
        ):
            return
        self.history_store.clear()
        self._refresh_history_table()

    def _finish_processing(self, successes: int, failures: list[tuple[Path, str]]):
        self.processing = False
        self._set_convert_button_enabled(bool(self.files), text="Chuyển sang Word")
        self._set_progress("Hoàn tất" if not failures else "Đã xử lý xong", 100)

        if successes:
            self.open_word_btn.configure(state="normal" if self.last_docx and self.last_docx.exists() else "disabled")
            folder_available = (self.last_output_dir and self.last_output_dir.exists()) or self.output_root.exists()
            self.open_folder_btn.configure(state="normal" if folder_available else "disabled")

        if failures:
            self.result_var.set(
                f"Hoàn tất {successes}/{len(self.files)} tài liệu. Có {len(failures)} tài liệu cần kiểm tra lại."
            )
            if self.config_data.get("ui", "notify_when_done", default=True):
                messagebox.showwarning(
                    "Đã xử lý xong",
                    f"Hoàn tất {successes}/{len(self.files)} tài liệu.\n"
                    f"Có {len(failures)} tài liệu bị lỗi. Mở tab ‘Nhật ký kỹ thuật’ nếu cần kiểm tra.",
                )
        else:
            self.result_var.set(
                f"Đã tạo thành công {successes} file Word. Bạn có thể mở file gần nhất hoặc thư mục kết quả."
            )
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
        self._log_visible = True
        if hasattr(self, "work_tabs"):
            self.work_tabs.set("Nhật ký kỹ thuật")
            if self._log_view is not None and self._log_view.winfo_exists():
                self._log_view.focus_set()
                self._log_view.see("end")

    def _open_log_window(self):
        self.toggle_log()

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

    def _clear_log_view(self):
        self._log_buffer.clear()
        view = self._log_view
        if view is not None and view.winfo_exists():
            view.configure(state="normal")
            view.delete("1.0", "end")
            view.configure(state="disabled")

    def _open_log_file(self):
        if self._session_log.exists():
            self._open_path(self._session_log)

    def _append_debug(self, text: str):
        self._log_buffer.append(text)
        if len(self._log_buffer) > 5000:
            del self._log_buffer[:1000]

        view = self._log_view
        if view is not None and view.winfo_exists():
            view.configure(state="normal")
            view.insert("end", text + "\n")
            view.see("end")
            view.configure(state="disabled")

    def open_last_docx(self):
        if not self.last_docx:
            return
        if self.last_docx.exists():
            self._open_path(self.last_docx)
            return
        messagebox.showwarning(
            "Không tìm thấy file",
            f"File Word gần nhất không còn tồn tại:\n{self.last_docx}\n\nCó thể file đã được di chuyển, đổi tên hoặc xóa.",
        )
        self.open_word_btn.configure(state="disabled")

    def open_last_output(self):
        # Sau khi xử lý ưu tiên mở đúng thư mục kết quả gần nhất. Trước khi
        # xử lý, nút này vẫn hữu ích để mở thư mục lưu đã cấu hình.
        target = self.last_output_dir if self.last_output_dir and self.last_output_dir.exists() else self.output_root
        if target and Path(target).exists():
            self._open_path(Path(target))
        else:
            messagebox.showinfo("Chưa có thư mục", "Thư mục lưu hiện chưa tồn tại.")

    @staticmethod
    def _open_path(path: Path):
        path = Path(path)
        if not path.exists():
            messagebox.showwarning(
                "Không tìm thấy file",
                f"Không còn tìm thấy:\n{path}\n\nCó thể file đã được di chuyển, đổi tên hoặc xóa.",
            )
            return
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
        root = Path(getattr(self, "output_root", self.config_data.path("paths", "output_dir", default="output_app"))) / "app_logs"
        try:
            root.mkdir(parents=True, exist_ok=True)
        except Exception:
            root = user_data_path("app_logs")
            root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return root / f"session_{stamp}.log"

    @staticmethod
    def _card(parent):
        return ctk.CTkFrame(
            parent,
            fg_color=CARD_BG,
            corner_radius=12,
            border_width=1,
            border_color=BORDER,
        )

    @staticmethod
    def _action_card(parent, column: int, title: str, subtitle: str, command, primary: bool = False):
        normal_bg = "#F5F8FF" if primary else CARD_BG
        hover_bg = "#EDF3FF" if primary else "#F8FAFC"
        border = "#D8E4FA" if primary else BORDER
        title_color = "#2457C5" if primary else "#344054"

        card = ctk.CTkFrame(
            parent,
            fg_color=normal_bg,
            corner_radius=10,
            border_width=1,
            border_color=border,
            height=62,
        )
        pad = (0, 7) if column == 0 else ((7, 7) if column == 1 else (7, 0))
        card.grid(row=0, column=column, sticky="ew", padx=pad)
        card.grid_propagate(False)

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=15, pady=9)
        title_label = ctk.CTkLabel(
            inner,
            text=title,
            text_color=title_color,
            font=ctk.CTkFont(family="Segoe UI", size=12, weight="bold"),
            anchor="w",
        )
        title_label.pack(fill="x")
        sub_label = ctk.CTkLabel(
            inner,
            text=subtitle,
            text_color=TEXT_2,
            font=ctk.CTkFont(family="Segoe UI", size=10),
            anchor="w",
        )
        sub_label.pack(fill="x", pady=(1, 0))

        def enter(_event=None):
            card.configure(fg_color=hover_bg)

        def leave(_event=None):
            card.configure(fg_color=normal_bg)

        def click(_event=None):
            command()

        for widget in (card, inner, title_label, sub_label):
            widget.bind("<Enter>", enter)
            widget.bind("<Leave>", leave)
            widget.bind("<Button-1>", click)

        return card

    def _center_window(self, width: int, height: int):
        self.master.update_idletasks()
        sw = self.master.winfo_screenwidth()
        sh = self.master.winfo_screenheight()
        x = max(0, (sw - width) // 2)
        y = max(0, (sh - height) // 2)
        self.master.geometry(f"{width}x{height}+{x}+{y}")
