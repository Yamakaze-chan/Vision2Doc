from __future__ import annotations

import queue
import sys
import threading
import time
import traceback

try:
    import customtkinter as ctk
except ModuleNotFoundError:
    # Hiện thông báo thân thiện thay vì lỗi traceback khó hiểu nếu người dùng
    # chưa cài CustomTkinter.
    import tkinter as tk
    from tkinter import messagebox

    root = tk.Tk()
    root.withdraw()
    messagebox.showerror(
        "Thiếu thư viện giao diện",
        "Ứng dụng cần CustomTkinter.\n\n"
        "Hãy chạy:\npython -m pip install customtkinter\n\n"
        "Sau đó mở lại ứng dụng.",
    )
    root.destroy()
    raise SystemExit(1)

from runtime_paths import APP_DIR, configure_runtime_environment

from .config import AppConfig
from .log_bridge import RedirectedOutput, TeeLineWriter
from .main_window import MainWindow
from .model_manager import ModelManager
from .splash_screen import SplashScreen


def run_app():
    # Phải chạy trước khi ModelManager import main/Paddle.
    configure_runtime_environment()

    ctk.set_appearance_mode("light")
    ctk.set_default_color_theme("blue")

    root_dir = APP_DIR
    config = AppConfig.load(root_dir)
    root = ctk.CTk()
    root.configure(fg_color="#FFFFFF")

    # Gắn icon ngay từ lúc splash xuất hiện. Trước đây icon chỉ được set khi
    # MainWindow mở nên title bar splash vẫn dùng icon mặc định của Tk/CTk.
    try:
        icon = config.path("branding", "icon")
        if sys.platform.startswith("win") and icon.exists():
            root.iconbitmap(default=str(icon))
        elif icon.exists():
            import tkinter as tk
            photo = tk.PhotoImage(file=str(icon))
            root.iconphoto(True, photo)
            root._img2word_boot_icon = photo
    except Exception:
        pass

    events: queue.Queue = queue.Queue()
    splash_started = time.perf_counter()
    model_manager: ModelManager | None = None
    splash: SplashScreen | None = None
    loading = {"value": False}

    startup_logs: list[str] = []

    def post_progress(text: str, percent: int):
        events.put(("progress", text, percent))

    def post_debug(text: str):
        if text is None:
            return
        events.put(("debug", str(text)))

    def start_loading():
        nonlocal model_manager
        if loading["value"]:
            return
        loading["value"] = True
        model_manager = ModelManager(root_dir, on_progress=post_progress, on_debug=post_debug)

        def worker():
            writer = TeeLineWriter(
                log_path=None,
                on_line=post_debug,
                passthrough=getattr(sys, "__stdout__", None),
            )
            try:
                with RedirectedOutput(writer):
                    model_manager.load()
                events.put(("ready",))
            except Exception as exc:
                import traceback
                import os
                import platform
                from pathlib import Path

                detail = (
                    f"Frozen: {getattr(sys, 'frozen', False)}\n"
                    f"Executable: {sys.executable}\n"
                    f"_MEIPASS: {getattr(sys, '_MEIPASS', 'N/A')}\n"
                    f"APP_DIR: {root_dir}\n"
                    f"CWD: {os.getcwd()}\n"
                    f"Platform: {platform.platform()}\n\n"
                    f"{traceback.format_exc()}"
                )

                try:
                    exe_dir = Path(sys.executable).resolve().parent
                    log_file = exe_dir / "startup_error.txt"
                    log_file.write_text(detail, encoding="utf-8")
                except Exception:
                    pass

                events.put(("error", str(exc), detail))

        threading.Thread(target=worker, daemon=True).start()

    def retry():
        loading["value"] = False
        startup_logs.clear()
        if splash:
            splash.set_status("Đang thử lại...", 2)
        start_loading()

    splash = SplashScreen(root, config, on_retry=retry)
    start_loading()

    def poll():
        nonlocal splash
        try:
            while True:
                item = events.get_nowait()
                kind = item[0]

                if kind == "progress" and splash and splash.winfo_exists():
                    splash.set_status(item[1], item[2])

                elif kind == "debug":
                    line = str(item[1])
                    startup_logs.append(line)
                    if len(startup_logs) > 5000:
                        del startup_logs[:1000]

                elif kind == "ready":
                    min_ms = int(config.get("splash", "min_duration_ms", default=700))
                    elapsed_ms = int((time.perf_counter() - splash_started) * 1000)
                    wait_ms = max(0, min_ms - elapsed_ms)

                    def show_main():
                        nonlocal splash
                        if splash and splash.winfo_exists():
                            splash.destroy()
                        splash = None
                        root.resizable(True, True)
                        MainWindow(
                            root,
                            config,
                            model_manager,
                            initial_logs=list(startup_logs),
                        )

                    root.after(wait_ms, show_main)

                elif kind == "error" and splash and splash.winfo_exists():
                    loading["value"] = False
                    startup_logs.append(item[2])
                    splash.show_error(
                        "Không tải được bộ xử lý. Hãy kiểm tra model/thư viện rồi thử lại.",
                        detail=item[2],
                    )
        except queue.Empty:
            pass

        if root.winfo_exists():
            root.after(80, poll)

    root.after(80, poll)
    root.mainloop()
