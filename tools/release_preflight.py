from __future__ import annotations

import json
import py_compile
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def ok(message: str) -> None:
    print(f"[OK] {message}")


def warn(message: str) -> None:
    print(f"[WARN] {message}")


def fail(message: str) -> None:
    print(f"[FAIL] {message}")


def main() -> int:
    failures = 0

    required = [
        ROOT / "app.py",
        ROOT / "main.py",
        ROOT / "runtime_paths.py",
        ROOT / "config" / "app.json",
        ROOT / "app_gui" / "main_window.py",
        ROOT / "mobile_receiver" / "__init__.py",
        ROOT / "src" / "preprocessing" / "document.py",
        ROOT / "src" / "reconstruction" / "docx_rebuilder_flow.py",
    ]
    for path in required:
        if path.exists():
            ok(str(path.relative_to(ROOT)))
        else:
            fail(f"Thiếu {path.relative_to(ROOT)}")
            failures += 1

    try:
        cfg = json.loads((ROOT / "config" / "app.json").read_text(encoding="utf-8"))
        for key in ("icon", "logo", "splash_image"):
            rel = Path(cfg.get("branding", {}).get(key, ""))
            target = ROOT / rel
            if target.exists():
                ok(f"branding.{key}: {rel}")
            else:
                fail(f"branding.{key} trỏ tới file không tồn tại: {rel}")
                failures += 1
    except Exception as exc:
        fail(f"Không đọc được config/app.json: {exc}")
        failures += 1

    transformer = ROOT / "lib" / "vietocr" / "weights" / "vgg_transformer.pth"
    seq2seq = ROOT / "lib" / "vietocr" / "weights" / "vgg_seq2seq.pth"
    if transformer.exists():
        ok("VietOCR vgg_transformer weight có sẵn cho release offline")
    elif seq2seq.exists():
        warn(
            "Thiếu vgg_transformer.pth. Runtime sẽ ưu tiên transformer cache/download; "
            "nếu thất bại sẽ fallback sang local vgg_seq2seq.pth. "
            "Muốn release hoàn toàn đúng model ưu tiên, hãy đặt vgg_transformer.pth vào "
            "lib/vietocr/weights/."
        )
    else:
        fail("Không có local VietOCR weight nào")
        failures += 1

    py_files = [
        p for p in ROOT.rglob("*.py")
        if "__pycache__" not in p.parts and "main_window_v2_backup.py" not in p.name
    ]
    compile_failures = []
    for path in py_files:
        try:
            py_compile.compile(str(path), doraise=True)
        except Exception as exc:
            compile_failures.append((path, exc))
    if compile_failures:
        for path, exc in compile_failures:
            fail(f"Syntax: {path.relative_to(ROOT)}: {exc}")
        failures += len(compile_failures)
    else:
        ok(f"Python syntax: {len(py_files)} file")

    pycache_count = sum(1 for p in ROOT.rglob("*") if p.name == "__pycache__")
    if pycache_count:
        warn(f"Có {pycache_count} thư mục __pycache__; nên xóa trước khi đóng ZIP/release")

    if failures:
        print(f"\nPreflight: FAIL ({failures} lỗi)")
        return 1
    print("\nPreflight: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
