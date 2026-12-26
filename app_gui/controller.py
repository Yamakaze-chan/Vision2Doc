from __future__ import annotations

import contextlib
import importlib.util
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Callable


LogCallback = Callable[[str], None]
ProgressCallback = Callable[[dict], None]


class CallbackWriter:
    """Redirect print()/traceback output into the GUI log queue."""

    def __init__(self, callback: LogCallback):
        self.callback = callback
        self._buffer = ""

    def write(self, text: str) -> int:
        if not text:
            return 0
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            self.callback(line + "\n")
        return len(text)

    def flush(self) -> None:
        if self._buffer:
            self.callback(self._buffer)
            self._buffer = ""


@dataclass
class RuntimeComponents:
    model: object
    splitter: object
    ocr_reader: object
    formula_recognizer: object
    table_analyzer: object
    layout_preprocessor: object | None


@dataclass(frozen=True)
class AIOCRRunSettings:
    """Snapshot cấu hình AI cho một lần chạy batch.

    API key không được ghi ra log hay lưu xuống file bởi controller.
    """

    enabled: bool = False
    base_url: str = ""
    api_key: str = ""
    model: str = ""
    api_style: str = "auto"
    extra_headers: dict[str, str] | None = None
    timeout_seconds: float = 60.0
    max_retries: int = 1
    max_tokens: int = 0
    batch_size: int = 8

    def as_reader_kwargs(self) -> dict:
        return {
            "enabled": bool(self.enabled),
            "base_url": self.base_url,
            "api_key": self.api_key,
            "model": self.model,
            "api_style": self.api_style,
            "extra_headers": dict(self.extra_headers or {}),
            "timeout_seconds": self.timeout_seconds,
            "max_retries": self.max_retries,
            "max_tokens": self.max_tokens,
            "batch_size": self.batch_size,
        }


class PipelineBridge:
    """Thin adapter around the existing main.py pipeline.

    GUI vẫn gọi ``process_single_image(...)`` theo contract cũ. Cấu hình AI chỉ
    được đẩy vào ``ocr_reader`` trước mỗi batch nên layout/table/formula/DOCX
    không cần biết provider nào đang được dùng.
    """

    def __init__(self, project_root: Path):
        self.project_root = Path(project_root).resolve()
        self.main_path = self.project_root / "main.py"
        self.module: ModuleType | None = None
        self.runtime: RuntimeComponents | None = None
        self._runtime_lock = threading.Lock()

    def load_main_module(self) -> ModuleType:
        if self.module is not None:
            return self.module
        if not self.main_path.exists():
            raise FileNotFoundError(f"Không tìm thấy: {self.main_path}")

        spec = importlib.util.spec_from_file_location("img2word_pipeline_main", self.main_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Không thể import main.py từ {self.main_path}")

        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        required = [
            "process_single_image",
            "LayoutDetection",
            "VietOCRLineReader",
            "FormulaRecognizer",
            "TextLineSplitter",
            "TableStructureAnalyzer",
        ]
        missing = [name for name in required if not hasattr(module, name)]
        if missing:
            raise AttributeError("main.py thiếu thành phần cần thiết: " + ", ".join(missing))

        self.module = module
        return module

    def initialize_runtime(self, log: LogCallback) -> RuntimeComponents:
        with self._runtime_lock:
            if self.runtime is not None:
                log("✓ Sử dụng lại các model đã khởi tạo.\n")
                return self.runtime

            m = self.load_main_module()

            layout_preprocessor = None
            if bool(getattr(m, "ENABLE_LAYOUT_PREPROCESS", False)):
                log("Đang khởi tạo preprocessing cho PP-DocLayout...\n")
                layout_preprocessor = m.ImagePreprocessor(
                    m.PreprocessConfig(
                        steps=getattr(m, "LAYOUT_PREPROCESS_STEPS", ("illumination",)),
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
            else:
                log("Preprocess PP-DocLayout: OFF\n")

            log("Đang khởi tạo PP-DocLayout...\n")
            model = m.LayoutDetection(model_name="PP-DocLayout_plus-L")

            log("Đang khởi tạo VietOCR...\n")
            ocr_reader = m.VietOCRLineReader(model_name="vgg_transformer", num_threads=4)

            log("Đang khởi tạo FormulaRecognizer...\n")
            formula_recognizer = m.FormulaRecognizer(
                model_name="PP-FormulaNet_plus-S",
                cpu_threads=8,
            )

            splitter = m.TextLineSplitter()
            table_analyzer = m.TableStructureAnalyzer()

            self.runtime = RuntimeComponents(
                model=model,
                splitter=splitter,
                ocr_reader=ocr_reader,
                formula_recognizer=formula_recognizer,
                table_analyzer=table_analyzer,
                layout_preprocessor=layout_preprocessor,
            )
            log("✓ Khởi tạo model hoàn tất.\n")
            return self.runtime

    def test_ai_connection(self, settings: AIOCRRunSettings) -> tuple[bool, str]:
        """Test endpoint/model/image input mà không khởi tạo các model OCR nặng."""
        from src.core.ai_ocr import AIOCRConfig, CompatibleVisionOCR

        config = AIOCRConfig(
            enabled=True,
            base_url=settings.base_url.strip(),
            api_key=settings.api_key.strip(),
            model=settings.model.strip(),
            api_style=(settings.api_style or "auto").strip(),
            extra_headers=dict(settings.extra_headers or {}),
            timeout_seconds=settings.timeout_seconds,
            max_retries=0,
            max_tokens=0,
            log_requests=False,
        )
        config.validate()
        return CompatibleVisionOCR(config).test_connection()

    def process_batch(
        self,
        image_paths: list[Path],
        output_base: Path,
        log: LogCallback,
        progress: ProgressCallback,
        cancel_event: threading.Event,
        ai_settings: AIOCRRunSettings | None = None,
    ) -> dict:
        m = self.load_main_module()
        output_base = Path(output_base).resolve()
        output_base.mkdir(parents=True, exist_ok=True)

        stream = CallbackWriter(log)
        total_started = time.perf_counter()
        success = 0
        failed = 0
        results: list[dict] = []

        with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
            runtime = self.initialize_runtime(log)
            settings = ai_settings or AIOCRRunSettings()
            if not hasattr(runtime.ocr_reader, "configure_ai"):
                if settings.enabled:
                    raise RuntimeError(
                        "ocr_reader hiện tại chưa hỗ trợ AI OCR. "
                        "Hãy kiểm tra src/core/ocr_reader.py."
                    )
            else:
                runtime.ocr_reader.configure_ai(**settings.as_reader_kwargs())
            total = len(image_paths)

            for index, image_path in enumerate(image_paths, start=1):
                if cancel_event.is_set():
                    print("\n⏹ Đã yêu cầu dừng. App sẽ không xử lý các ảnh còn lại.")
                    break

                image_path = Path(image_path).resolve()
                out_dir = output_base / image_path.stem

                started = time.perf_counter()
                try:
                    from src.core.output_safety import reserve_output_dir, inspect_docx
                    out_dir = reserve_output_dir(output_base, image_path.stem)
                    progress({
                        "type": "start_file",
                        "index": index,
                        "total": total,
                        "path": image_path,
                        "output_dir": out_dir,
                    })

                    print(f"\n{'=' * 72}")
                    print(f"[{index}/{total}] {image_path.name}")
                    print(f"INPUT : {image_path}")
                    print(f"OUTPUT: {out_dir}")

                    m.process_single_image(
                        runtime.model,
                        runtime.splitter,
                        runtime.ocr_reader,
                        runtime.formula_recognizer,
                        runtime.table_analyzer,
                        image_path,
                        out_dir,
                        layout_preprocessor=runtime.layout_preprocessor,
                    )
                    elapsed = time.perf_counter() - started
                    docx = out_dir / f"{image_path.stem}.docx"
                    inspect_docx(docx)
                    success += 1
                    result = {
                        "ok": True,
                        "path": image_path,
                        "output_dir": out_dir,
                        "docx": docx,
                        "elapsed": elapsed,
                    }
                    results.append(result)
                    print(f"✓ Hoàn tất {image_path.name} trong {elapsed:.2f}s")
                except Exception as exc:
                    elapsed = time.perf_counter() - started
                    failed += 1
                    result = {
                        "ok": False,
                        "path": image_path,
                        "output_dir": out_dir,
                        "docx": None,
                        "elapsed": elapsed,
                        "error": str(exc),
                    }
                    results.append(result)
                    print(f"❌ {image_path.name}: {exc}")
                    traceback.print_exc()

                progress({
                    "type": "finish_file",
                    "index": index,
                    "total": total,
                    **result,
                })

            elapsed_total = time.perf_counter() - total_started
            cancelled = cancel_event.is_set()
            print("\n" + "=" * 72)
            print(
                f"KẾT THÚC | thành công={success} | lỗi={failed} | "
                f"dừng={cancelled} | tổng={elapsed_total:.2f}s"
            )
            if settings.enabled and hasattr(runtime.ocr_reader, "get_ai_status"):
                ai_stats = runtime.ocr_reader.get_ai_status()
                print(
                    "AI OCR USAGE | "
                    f"requests={ai_stats.get('calls', 0)} | "
                    f"lines={ai_stats.get('lines_via_ai', 0)} | "
                    f"input_tokens={ai_stats.get('prompt_tokens', 0)} | "
                    f"output_tokens={ai_stats.get('completion_tokens', 0)} | "
                    f"reasoning_tokens={ai_stats.get('reasoning_tokens', 0)}"
                )
                cost = float(ai_stats.get("reported_cost", 0.0) or 0.0)
                if cost > 0:
                    print(f"AI OCR COST (provider reported): ${cost:.6f}")

        stream.flush()
        return {
            "success": success,
            "failed": failed,
            "cancelled": cancel_event.is_set(),
            "elapsed": time.perf_counter() - total_started,
            "results": results,
            "output_base": output_base,
        }


class ProcessingThread(threading.Thread):
    """Background runner. Tk widgets are updated only by the UI thread via queues."""

    def __init__(
        self,
        bridge: PipelineBridge,
        image_paths: list[Path],
        output_base: Path,
        event_queue: queue.Queue,
        cancel_event: threading.Event,
        ai_settings: AIOCRRunSettings | None = None,
    ):
        super().__init__(daemon=True)
        self.bridge = bridge
        self.image_paths = image_paths
        self.output_base = output_base
        self.event_queue = event_queue
        self.cancel_event = cancel_event
        self.ai_settings = ai_settings or AIOCRRunSettings()

    def run(self) -> None:
        def log(text: str) -> None:
            self.event_queue.put(("log", text))

        def progress(payload: dict) -> None:
            self.event_queue.put(("progress", payload))

        try:
            summary = self.bridge.process_batch(
                self.image_paths,
                self.output_base,
                log=log,
                progress=progress,
                cancel_event=self.cancel_event,
                ai_settings=self.ai_settings,
            )
            self.event_queue.put(("done", summary))
        except Exception as exc:
            self.event_queue.put(("fatal", {
                "error": str(exc),
                "traceback": traceback.format_exc(),
            }))
