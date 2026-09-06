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

    def recognize_crop(self, image: np.ndarray, bbox, padding: int = 5) -> Optional[str]:
        """Crop công thức từ ảnh trang theo bbox rồi OCR."""
        if image is None:
            return None

        x1, y1, x2, y2 = map(int, bbox)
        height, width = image.shape[:2]

        x1, y1 = max(0, x1 - padding), max(0, y1 - padding)
        x2, y2 = min(width, x2 + padding), min(height, y2 + padding)

        if x2 <= x1 or y2 <= y1:
            return None

        crop = image[y1:y2, x1:x2]
        return self.recognize(crop) if crop.size > 0 else None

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