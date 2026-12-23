import json
import time
from pathlib import Path
from typing import Optional, Union
import cv2
import numpy as np
from paddleocr import FormulaRecognition


class FormulaRecognizer:
    """Nhận diện công thức toán từ ảnh và trả về LaTeX (Model: PP-FormulaNet_plus-S)"""

    def __init__(
        self,
        model_name: str = "PP-FormulaNet_plus-S",
        cpu_threads: int = 8,
        enable_mkldnn: bool = False,
        enable_hpi: bool = False,
    ):
        print("=" * 60)
        print(
            f"[FORMULA OCR] Đang khởi tạo model...\n"
            f"[FORMULA OCR] Model       : {model_name}\n"
            f"[FORMULA OCR] Device      : CPU\n"
            f"[FORMULA OCR] CPU threads : {cpu_threads}\n"
            f"[FORMULA OCR] MKL-DNN     : {enable_mkldnn}\n"
            f"[FORMULA OCR] HPI         : {enable_hpi}"
        )

        start = time.perf_counter()
        self.model = FormulaRecognition(
            model_name=model_name,
            device="cpu",
            cpu_threads=cpu_threads,
            enable_mkldnn=enable_mkldnn,
            enable_hpi=enable_hpi,
        )
        elapsed = time.perf_counter() - start
        print(f"[FORMULA OCR] Khởi tạo hoàn tất: {elapsed:.2f}s\n" + "=" * 60)

    @staticmethod
    def _extract_result(result) -> dict:
        """Chuẩn hóa Result object của PaddleOCR thành dictionary."""
        try:
            data = result.json
            if callable(data):
                data = data()
            if isinstance(data, str):
                data = json.loads(data)
            return data.get("res", data) if isinstance(data, dict) else {}
        except Exception:
            return {}

    def recognize(self, image: Union[str, Path, np.ndarray]) -> Optional[str]:
        """Nhận dạng một ảnh công thức."""
        if isinstance(image, Path):
            image = str(image)

        start = time.perf_counter()
        try:
            outputs = self.model.predict(input=image, batch_size=1)
            for result in outputs:
                data = self._extract_result(result)
                latex = data.get("rec_formula", "").strip()
                elapsed = time.perf_counter() - start
                print(f"[FORMULA OCR] {elapsed * 1000:.2f} ms" + str(latex))
                return latex or None
        except Exception as exc:
            print(f"[FORMULA OCR ERROR] {type(exc).__name__}: {exc}")
        return None

    @staticmethod
    def _prepare_formula_crop(image: np.ndarray, bbox, padding: int = 5) -> Optional[np.ndarray]:
        if image is None:
            return None
        x1, y1, x2, y2 = map(int, bbox)
        height, width = image.shape[:2]
        x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
        x2, y2 = min(width, x2 + padding), min(height, y2 + padding)
        if x2 <= x1 or y2 <= y1:
            return None
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        ch, cw = crop.shape[:2]
        py = max(4, min(12, int(round(ch * 0.14))))
        px = max(5, min(20, int(round(max(ch, cw) * 0.06))))
        value = 255 if crop.ndim == 2 else (255, 255, 255)
        crop = cv2.copyMakeBorder(crop, py, py, px, px, cv2.BORDER_CONSTANT, value=value)

        if crop.shape[0] < 52:
            scale = min(2.2, 52.0 / max(1.0, float(crop.shape[0])))
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return crop

    def recognize_crop(self, image: np.ndarray, bbox, padding: int = 5) -> Optional[str]:
        """Crop công thức từ ảnh trang theo bbox rồi OCR."""
        crop = self._prepare_formula_crop(image, bbox, padding=padding)
        if crop is None:
            return None
        return self.recognize(crop)

    def recognize_crop_variants(self, image: np.ndarray, bbox, padding: int = 5) -> list[str]:
        """Return a small multi-view set for difficult/small formula crops.

        PP-FormulaNet is sensitive to photographed superscripts and low-contrast
        fraction bars. We keep the normal path fast and call this only when the
        router asks for a retry. Exact-majority voting is done in main.py.
        """
        base = self._prepare_formula_crop(image, bbox, padding=padding)
        if base is None or base.size == 0:
            return []

        variants = []
        gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY) if base.ndim == 3 else base.copy()
        lo, hi = np.percentile(gray, [1.5, 98.5])
        if hi - lo >= 18:
            stretch = np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
        else:
            stretch = gray
        if stretch.shape[0] < 86:
            scale = min(2.0, 86.0 / max(1.0, float(stretch.shape[0])))
            stretch = cv2.resize(stretch, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        variants.append(cv2.cvtColor(stretch, cv2.COLOR_GRAY2BGR))

        _, bw = cv2.threshold(stretch, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        # Keep black ink on a white background, matching the source document.
        variants.append(cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR))

        outputs: list[str] = []
        for idx, variant in enumerate(variants):
            value = self.recognize(variant)
            value = (value or "").strip()
            if value:
                outputs.append(value)
        return outputs

    def recognize_batch(self, images, batch_size: int = 1):
        """OCR nhiều công thức."""
        normalized = [str(img) if isinstance(img, Path) else img for img in images]
        results = []
        start = time.perf_counter()

        try:
            outputs = self.model.predict(input=normalized, batch_size=batch_size)
            results = [self._extract_result(r).get("rec_formula", "").strip() for r in outputs]
        except Exception as exc:
            print(f"[FORMULA OCR ERROR] {type(exc).__name__}: {exc}")

        elapsed = time.perf_counter() - start
        print(f"[FORMULA OCR] {len(results)} formulas - {elapsed:.2f}s")
        return results