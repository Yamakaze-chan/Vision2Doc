from __future__ import annotations

import tkinter as tk
from tkinter import ttk


BG = "#f8fafc"
SURFACE = "#ffffff"
BORDER = "#e2e8f0"
TEXT = "#0f172a"
MUTED = "#64748b"
PRIMARY = "#2563eb"
PRIMARY_HOVER = "#1d4ed8"
SUCCESS = "#16a34a"
DANGER = "#dc2626"
DANGER_HOVER = "#b91c1c"
SOFT_BLUE = "#eff6ff"
SOFT_GREEN = "#f0fdf4"


def configure_styles(root: tk.Tk) -> None:
    root.configure(bg=BG)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    root.option_add("*Font", ("Segoe UI", 10))

    style.configure("App.TFrame", background=BG)
    style.configure("Card.TFrame", background=SURFACE)
    style.configure("CardInner.TFrame", background=SURFACE)

    style.configure(
        "Title.TLabel",
        background=BG,
        foreground=TEXT,
        font=("Segoe UI Semibold", 20),
    )
    style.configure(
        "Subtitle.TLabel",
        background=BG,
        foreground=MUTED,
        font=("Segoe UI", 10),
    )
    style.configure(
        "CardTitle.TLabel",
        background=SURFACE,
        foreground=TEXT,
        font=("Segoe UI Semibold", 11),
    )
    style.configure(
        "Body.TLabel",
        background=SURFACE,
        foreground=TEXT,
    )
    style.configure(
        "Muted.TLabel",
        background=SURFACE,
        foreground=MUTED,
    )
    style.configure(
        "Status.TLabel",
        background=BG,
        foreground=MUTED,
        font=("Segoe UI", 9),
    )

    style.configure(
        "Primary.TButton",
        background=PRIMARY,
        foreground="white",
        padding=(14, 9),
        borderwidth=0,
        focusthickness=0,
        font=("Segoe UI Semibold", 10),
    )
    style.map(
        "Primary.TButton",
        background=[("active", PRIMARY_HOVER), ("disabled", "#93c5fd")],
        foreground=[("disabled", "#f8fafc")],
    )

    style.configure(
        "Secondary.TButton",
        background=SURFACE,
        foreground=TEXT,
        padding=(12, 8),
        borderwidth=1,
        relief="solid",
        focusthickness=0,
    )
    style.map(
        "Secondary.TButton",
        background=[("active", "#f1f5f9")],
    )

    style.configure(
        "Danger.TButton",
        background=DANGER,
        foreground="white",
        padding=(12, 8),
        borderwidth=0,
        focusthickness=0,
    )
    style.map(
        "Danger.TButton",
        background=[("active", DANGER_HOVER), ("disabled", "#fca5a5")],
    )

    style.configure(
        "App.Horizontal.TProgressbar",
        troughcolor="#e2e8f0",
        background=PRIMARY,
        lightcolor=PRIMARY,
        darkcolor=PRIMARY,
        bordercolor="#e2e8f0",
        thickness=10,
    )

    style.configure(
        "App.TCheckbutton",
        background=SURFACE,
        foreground=TEXT,
    )
    style.map(
        "App.TCheckbutton",
        background=[("active", SURFACE)],
    )

    style.configure(
        "Treeview",
        background=SURFACE,
        fieldbackground=SURFACE,
        foreground=TEXT,
        rowheight=30,
        borderwidth=0,
    )
    style.configure(
        "Treeview.Heading",
        background="#f1f5f9",
        foreground=TEXT,
        font=("Segoe UI Semibold", 9),
        relief="flat",
        padding=(8, 7),
    )
    style.map("Treeview", background=[("selected", "#dbeafe")], foreground=[("selected", TEXT)])
