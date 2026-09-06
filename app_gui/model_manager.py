from __future__ import annotations

import inspect
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

from runtime_paths import APP_DIR, resolve_vietocr_weight

import sys
import traceback


ProgressCallback = Callable[[str, int], None]
DebugCallback = Callable[[str], None]


@dataclass
class ModelBundle:
    pipeline: object
    model: object
    splitter: object
    ocr_reader: object
    formula_recognizer: object
    table_analyzer: object
    layout_preprocessor: object | None = None


class ModelManager:
    """
    Tải model đúng một lần khi mở app rồi giữ trong RAM.

    Quan trọng: module main được import *sau* khi splash đã hiện. Nhờ vậy
    các import nặng như Paddle/Torch không làm người dùng tưởng app bị treo.
    """

    def __init__(
        self,
        root_dir: Path,
        on_progress: Optional[ProgressCallback] = None,
        on_debug: Optional[DebugCallback] = None,
    ):
        self.root_dir = Path(root_dir).resolve()
        self.on_progress = on_progress or (lambda text, percent: None)
        self.on_debug = on_debug or (lambda text: None)
        self.bundle: ModelBundle | None = None
        self.load_seconds: float | None = None

    @property
    def is_ready(self) -> bool:
        return self.bundle is not None

    def _status(self, text: str, percent: int) -> None:
        self.on_progress(text, max(0, min(100, int(percent))))
        self.on_debug(text)

    def load(self) -> ModelBundle:
        started = time.perf_counter()

        def debug(message: str) -> None:
            """In đồng thời ra console và tab log."""
            try:
                print(message, flush=True)
            except Exception:
                pass

            try:
                self.on_debug(message)
            except Exception:
                pass

        def print_error(stage: str) -> None:
            detail = traceback.format_exc()

            debug("")
            debug("=" * 80)
            debug(f"[STARTUP ERROR] {stage}")
            debug(detail)
            debug("=" * 80)
            debug("")

        # =========================================================
        # 1. IMPORT PIPELINE
        # =========================================================

        self._status("Đang chuẩn bị bộ xử lý tài liệu...", 7)

        debug("[STARTUP] 1/5 Import pipeline...")

        try:
            import main as pipeline
        except Exception:
            print_error("Không thể import main.py")
            raise

        debug("[STARTUP] Import pipeline: OK")

        try:
            debug(f"[PATH] APP_DIR: {APP_DIR}")
            debug(
                f"[PATH] PaddleX cache: "
                f"{os.environ.get('PADDLE_PDX_CACHE_HOME', 'mặc định ~/.paddlex')}"
            )

            viet_weight = resolve_vietocr_weight("vgg_transformer")

            debug(
                f"[PATH] VietOCR weight: "
                f"{viet_weight or 'cache/download ổn định'}"
            )

        except Exception:
            print_error("Không thể kiểm tra đường dẫn model")
            raise

        # =========================================================
        # 2. LAYOUT MODEL
        # =========================================================

        self._status("Đang tải bộ nhận diện bố cục...", 22)

        debug("")
        debug("[STARTUP] 2/5 Loading LayoutDetection...")

        try:
            model = pipeline.LayoutDetection(
                model_name="PP-DocLayout_plus-L"
            )
        except Exception:
            print_error("LayoutDetection / PP-DocLayout_plus-L")
            raise

        debug("[STARTUP] LayoutDetection: OK")

        # =========================================================
        # 3. VIETOCR
        # =========================================================

        self._status("Đang tải bộ đọc văn bản...", 48)

        debug("")
        debug("[STARTUP] 3/5 Loading VietOCR...")
        debug(
            f"[STARTUP] VietOCR class: "
            f"{getattr(pipeline.VietOCRLineReader, '__module__', 'unknown')}"
        )

        try:
            ocr_reader = pipeline.VietOCRLineReader(
                model_name="vgg_transformer",
                num_threads=4,
            )
        except Exception:
            print_error("VietOCRLineReader / vgg_transformer")
            raise

        debug("[STARTUP] VietOCR: OK")

        # =========================================================
        # 4. FORMULA OCR
        # =========================================================

        self._status("Đang tải bộ nhận diện công thức...", 70)

        debug("")
        debug("[STARTUP] 4/5 Loading FormulaRecognizer...")

        try:
            formula_recognizer = pipeline.FormulaRecognizer(
                model_name="PP-FormulaNet_plus-S",
                cpu_threads=8,
            )
        except Exception:
            print_error("FormulaRecognizer / PP-FormulaNet_plus-S")
            raise

        debug("[STARTUP] FormulaRecognizer: OK")

        # =========================================================
        # 5. OTHER COMPONENTS
        # =========================================================

        self._status("Đang hoàn tất thiết lập...", 86)

        debug("")
        debug("[STARTUP] 5/5 Initializing utilities...")

        try:
            splitter = pipeline.TextLineSplitter()
            debug("[STARTUP] TextLineSplitter: OK")

            table_analyzer = pipeline.TableStructureAnalyzer()
            debug("[STARTUP] TableStructureAnalyzer: OK")

            layout_preprocessor = self._build_preprocessor(pipeline)
            debug("[STARTUP] Layout preprocessor: OK")

        except Exception:
            print_error("Khởi tạo các module hỗ trợ")
            raise

        # =========================================================
        # READY
        # =========================================================

        self.bundle = ModelBundle(
            pipeline=pipeline,
            model=model,
            splitter=splitter,
            ocr_reader=ocr_reader,
            formula_recognizer=formula_recognizer,
            table_analyzer=table_analyzer,
            layout_preprocessor=layout_preprocessor,
        )

        self.load_seconds = time.perf_counter() - started

        debug("")
        debug(
            f"[STARTUP] ALL MODELS READY "
            f"({self.load_seconds:.2f}s)"
        )
        debug("=" * 80)

        self._status("Sẵn sàng", 100)

        return self.bundle

    def _build_preprocessor(self, pipeline):
        if not bool(getattr(pipeline, "ENABLE_LAYOUT_PREPROCESS", False)):
            return None

        ImagePreprocessor = getattr(pipeline, "ImagePreprocessor", None)
        PreprocessConfig = getattr(pipeline, "PreprocessConfig", None)
        if ImagePreprocessor is None or PreprocessConfig is None:
            return None

        steps = getattr(pipeline, "LAYOUT_PREPROCESS_STEPS", ("illumination",))
        return ImagePreprocessor(
            PreprocessConfig(
                steps=steps,
                resize_scale=1.75,
                resize_max_long_side=2200,
                illumination_blur_ratio=0.035,
                illumination_weight=0.82,
                clahe_clip_limit=1.8,
                clahe_grid_size=(8, 8),
                clahe_mix=0.70,
                sharpen_sigma=1.0,
                sharpen_amount=0.60,
                denoise_strength=3.0,
            )
        )


    def configure_ai(
        self,
        *,
        enabled: bool,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        timeout_seconds: float = 60.0,
        max_retries: int = 1,
        max_tokens: int = 0,
        batch_size: int = 8,
        extra_headers: dict[str, str] | None = None,
        api_style: str = "auto",
    ) -> None:
        if self.bundle is None:
            raise RuntimeError("Bộ xử lý chưa sẵn sàng.")
        reader = self.bundle.ocr_reader
        if not hasattr(reader, "configure_ai"):
            if enabled:
                raise RuntimeError("Bản OCR hiện tại chưa hỗ trợ AI API.")
            return
        reader.configure_ai(
            enabled=bool(enabled),
            base_url=(base_url or "").strip(),
            api_key=(api_key or "").strip(),
            model=(model or "").strip(),
            timeout_seconds=float(timeout_seconds),
            max_retries=int(max_retries),
            max_tokens=int(max_tokens),
            batch_size=max(1, int(batch_size)),
            extra_headers=dict(extra_headers or {}),
            api_style=(api_style or "auto").strip(),
        )

    def test_ai_connection(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 60.0,
        extra_headers: dict[str, str] | None = None,
        api_style: str = "auto",
    ) -> tuple[bool, str]:
        from src.core.ai_ocr import AIOCRConfig, CompatibleVisionOCR

        config = AIOCRConfig(
            enabled=True,
            base_url=(base_url or "").strip(),
            api_key=(api_key or "").strip(),
            model=(model or "").strip(),
            timeout_seconds=float(timeout_seconds),
            max_retries=0,
            max_tokens=0,
            extra_headers=dict(extra_headers or {}),
            api_style=(api_style or "auto").strip(),
            log_requests=False,
        )
        config.validate()
        return CompatibleVisionOCR(config).test_connection()

    def process_image(self, image_path: Path, output_dir: Path, preprocess_settings: dict | None = None) -> Path:
        if self.bundle is None:
            raise RuntimeError("Bộ xử lý chưa sẵn sàng.")

        b = self.bundle
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        fn = b.pipeline.process_single_image
        sig = inspect.signature(fn)
        kwargs = {}
        # New desktop path: unified document preprocessing. It is intentionally
        # created per file because Manual mode may carry per-image perspective points.
        if "document_preprocessor" in sig.parameters:
            DocumentPreprocessor = getattr(b.pipeline, "DocumentPreprocessor", None)
            DocumentPreprocessConfig = getattr(b.pipeline, "DocumentPreprocessConfig", None)
            if DocumentPreprocessor is not None and DocumentPreprocessConfig is not None:
                cfg = DocumentPreprocessConfig.from_dict(preprocess_settings or {"mode": "auto"})
                kwargs["document_preprocessor"] = DocumentPreprocessor(cfg)

        # Keep legacy layout-only preprocessing available only when the new unified
        # preprocessor is unavailable. This avoids processing two different images.
        if "layout_preprocessor" in sig.parameters and "document_preprocessor" not in kwargs:
            kwargs["layout_preprocessor"] = b.layout_preprocessor

        fn(
            b.model,
            b.splitter,
            b.ocr_reader,
            b.formula_recognizer,
            b.table_analyzer,
            Path(image_path),
            output_dir,
            **kwargs,
        )

        expected = output_dir / f"{Path(image_path).stem}.docx"
        if expected.exists():
            return expected

        docx_files = sorted(output_dir.glob("*.docx"), key=lambda p: p.stat().st_mtime, reverse=True)
        if docx_files:
            return docx_files[0]
        raise RuntimeError("Đã xử lý xong nhưng không tìm thấy file Word đầu ra.")
