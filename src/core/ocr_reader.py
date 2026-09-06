from __future__ import annotations

import os
import warnings
from typing import Optional

import cv2
import numpy as np
from PIL import Image
import torch
try:
    from lib.vietocr.tool.config import Cfg
    from lib.vietocr.tool.predictor import Predictor
except ImportError:
    from vietocr.tool.config import Cfg
    from vietocr.tool.predictor import Predictor

from src.core.ai_ocr import AIOCRConfig, CompatibleVisionOCR
from runtime_paths import resolve_vietocr_config, resolve_vietocr_weight


class VietOCRLineReader:
    """VietOCR CPU + AI OCR tùy chọn do người dùng quyết định.

    - Mặc định: offline, hành vi như pipeline cũ.
    - Khi người dùng bật AI: AI đọc text-line trước; nếu API lỗi hoặc trả rỗng,
      VietOCR mới được dùng làm fallback.
    - Không có quality score/heuristic tự bật AI.
    - Bbox/layout/table/formula/DOCX không bị thay đổi.
    """

    def __init__(
        self,
        model_name: str = "vgg_transformer",
        num_threads: int = 4,
        ai_config: Optional[AIOCRConfig] = None,
    ):
        if num_threads is not None:
            torch.set_num_threads(num_threads)
            os.environ["OMP_NUM_THREADS"] = str(num_threads)
            os.environ["MKL_NUM_THREADS"] = str(num_threads)

        # Không dùng Cfg.load_config_from_name() vì bản VietOCR cũ đọc config
        # bằng path tương đối theo current working directory và weight URL được
        # cache trong Windows Temp. Cách này dễ lỗi sau khi đóng gói PyInstaller.
        base_config = Cfg.load_config_from_file(
            resolve_vietocr_config("base.yml")
        )
        model_config_name = {
            "vgg_transformer": "vgg-transformer.yml",
            "vgg_seq2seq": "vgg-seq2seq.yml",
        }.get(model_name)
        if not model_config_name:
            raise ValueError(f"VietOCR model chưa được hỗ trợ trong desktop app: {model_name}")

        model_config = Cfg.load_config_from_file(
            resolve_vietocr_config(model_config_name)
        )
        base_config.update(model_config)
        config = Cfg(dict(base_config))
        config["device"] = "cpu"

        # Ưu tiên weight đi kèm app: models/vietocr/vgg_transformer.pth.
        # Nếu chưa có, Predictor vẫn có thể download nhưng sẽ được utils.py
        # lưu vào cache ổn định dưới LOCALAPPDATA thay vì %TEMP%.
        local_weight = resolve_vietocr_weight(model_name)
        if local_weight is not None:
            config["weights"] = str(local_weight)
            print(f"  [VIETOCR] Local weight: {local_weight}")
        else:
            print("  [VIETOCR] Chưa có local weight; dùng cache/download ổn định.")

        # Đây chỉ là cảnh báo tối ưu inference của TransformerEncoder cũ,
        # không ảnh hưởng độ chính xác. Ẩn đúng warning này để log app sạch hơn.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"enable_nested_tensor is True, but self\.use_nested_tensor is False.*",
                category=UserWarning,
            )
            self.detector = Predictor(config)

        self.ai_config = ai_config or AIOCRConfig(enabled=False)
        self.ai_reader = CompatibleVisionOCR(self.ai_config)

    # =========================================================
    # PUBLIC API CHO DESKTOP APP
    # =========================================================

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
        extra_headers: Optional[dict[str, str]] = None,
        api_style: str = "auto",
    ) -> None:
        config = AIOCRConfig(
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
        config.validate()
        self.ai_config = config
        self.ai_reader.update_config(config)

        if enabled:
            print(
                "  [OCR MODE] AI API do người dùng bật | "
                f"endpoint={config.endpoint_url()} | model={config.model}"
            )
        else:
            print("  [OCR MODE] Offline (VietOCR)")

    def set_ai_enabled(self, enabled: bool) -> None:
        self.ai_config.enabled = bool(enabled)
        if enabled:
            self.ai_config.validate()

    def get_ai_status(self) -> dict:
        return self.ai_reader.stats()

    # =========================================================
    # CROP / OCR
    # =========================================================

    @staticmethod
    def _tight_crop_text(cropped: np.ndarray) -> np.ndarray:
        if cropped is None or cropped.size == 0:
            return cropped

        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if cropped.ndim == 3 else cropped.copy()
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

        h, w = mask.shape[:2]
        if h < 3 or w < 3:
            return cropped

        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        keep = np.zeros_like(mask)

        for i in range(1, n):
            x, y, cw, ch, area = stats[i]
            if area <= 1:
                continue

            touches_lr = x <= 1 or (x + cw) >= (w - 1)
            touches_tb = y <= 1 or (y + ch) >= (h - 1)
            long_h = cw >= w * 0.72 and ch <= max(3, int(round(h * 0.06)))
            long_v = ch >= h * 0.72 and cw <= max(3, int(round(w * 0.06)))

            if (long_h and touches_tb) or (long_v and touches_lr):
                continue
            keep[labels == i] = 255

        ys, xs = np.where(keep > 0)
        if len(xs) == 0 or len(ys) == 0:
            return cropped

        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        content_h = max(1, y2 - y1)

        pad_x = max(3, int(round(content_h * 0.18)))
        pad_y = max(3, int(round(content_h * 0.16)))
        x1 = max(0, x1 - pad_x)
        x2 = min(w, x2 + pad_x)
        y1 = max(0, y1 - pad_y)
        y2 = min(h, y2 + pad_y)

        if x2 <= x1 or y2 <= y1:
            return cropped
        return cropped[y1:y2, x1:x2]

    def _read_vietocr_crop(self, cropped: np.ndarray) -> str:
        if cropped is None or cropped.size == 0:
            return ""
        if cropped.ndim == 2:
            cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_GRAY2RGB)
        else:
            cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(cropped_rgb)
        with torch.no_grad():
            text = self.detector.predict(pil_img)
        return text.strip() if text else ""

    def _crop_coordinate(self, image_bgr, coordinate) -> np.ndarray:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return np.empty((0, 0, 3), dtype=np.uint8)
        x1, y1, x2, y2 = [int(c) for c in coordinate]
        h, w = image_bgr.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return np.empty((0, 0, 3), dtype=np.uint8)
        crop = image_bgr[y1:y2, x1:x2]
        return self._tight_crop_text(crop)

    def read_lines(self, image_bgr, coordinates: list) -> list[str]:
        """Đọc nhiều dòng; khi AI bật sẽ gom batch để giảm token/request.

        Offline vẫn là VietOCR từng dòng. AI batch lỗi/sai format thì fallback
        VietOCR cho cả chunk, không tạo thêm request AI.
        """
        coords = [list(map(int, c)) for c in (coordinates or [])]
        if not coords:
            return []

        crops = [self._crop_coordinate(image_bgr, c) for c in coords]
        if not self.ai_config.enabled:
            return [self._read_vietocr_crop(crop) if crop.size else "" for crop in crops]

        out: list[str] = [""] * len(crops)
        batch_size = max(1, int(getattr(self.ai_config, "batch_size", 8) or 8))
        for start in range(0, len(crops), batch_size):
            chunk = crops[start:start + batch_size]
            valid_positions = [i for i, crop in enumerate(chunk) if crop.size]
            if not valid_positions:
                continue
            valid_crops = [chunk[i] for i in valid_positions]
            ai_values = self.ai_reader.recognize_batch(valid_crops)
            if ai_values is None or len(ai_values) != len(valid_crops):
                ai_values = [self._read_vietocr_crop(crop) for crop in valid_crops]
            else:
                # Blank từ AI => fallback VietOCR riêng dòng, không gọi API thêm.
                ai_values = [
                    (value.strip() if value and value.strip() else self._read_vietocr_crop(crop))
                    for value, crop in zip(ai_values, valid_crops)
                ]
            for local_pos, value in zip(valid_positions, ai_values):
                out[start + local_pos] = value.strip() if value else ""
        return out

    def read_line(self, image_bgr, coordinate) -> str:
        if image_bgr is None or getattr(image_bgr, "size", 0) == 0:
            return ""

        x1, y1, x2, y2 = [int(c) for c in coordinate]
        h, w = image_bgr.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)
        if x2 <= x1 or y2 <= y1:
            return ""

        try:
            cropped = image_bgr[y1:y2, x1:x2]
            cropped = self._tight_crop_text(cropped)
            if cropped is None or cropped.size == 0:
                return ""

            # Offline: giữ nguyên VietOCR.
            if not self.ai_config.enabled:
                return self._read_vietocr_crop(cropped)

            # AI mode: người dùng chủ động chọn. Không có heuristic tự quyết định.
            ai_text = self.ai_reader.recognize(cropped)
            if ai_text is not None and ai_text.strip():
                return ai_text.strip()

            # API lỗi / router không hỗ trợ vision / model trả blank => offline fallback.
            return self._read_vietocr_crop(cropped)

        except Exception as e:
            print(
                f"Cảnh báo: Không thể nhận diện dòng chữ tại {coordinate}. "
                f"Chi tiết: {e}"
            )
            return ""
