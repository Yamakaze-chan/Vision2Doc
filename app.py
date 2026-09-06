from runtime_paths import configure_runtime_environment

# Phải cấu hình cache/model path TRƯỚC khi import main/Paddle/VietOCR.
configure_runtime_environment()

from app_gui.bootstrap import run_app


if __name__ == "__main__":
    run_app()
