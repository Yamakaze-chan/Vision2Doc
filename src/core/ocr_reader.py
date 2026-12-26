from __future__ import annotations

import os
import re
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
from src.core.ocr_reliability import OCRReliability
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
        self.reliability = OCRReliability()
        print("  [V25 OCR VERIFY] existing VietOCR only")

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

            # Horizontal border remnants are safe to remove. Be extremely
            # conservative with vertical edge strokes: a printed ``1``, ``I``
            # or ``l`` at the start/end of a line can look exactly like a table
            # border. V10 deleted such glyphs and turned ``1)`` into ``D)`` or
            # hallucinated words. Only remove a near-1px rule spanning almost
            # the entire crop height.
            vertical_rule = (
                long_v and touches_lr and cw <= 2 and ch >= int(round(h * 0.92))
            )
            if (long_h and touches_tb) or vertical_rule:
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

    @staticmethod
    def _add_safe_white_border(cropped: np.ndarray) -> np.ndarray:
        """Give VietOCR breathing room when glyphs touch a crop edge.

        Formula/text segmentation can place ``1)`` or Vietnamese diacritics
        exactly on the crop boundary. A small *synthetic white* border avoids
        feeding truncated edge glyphs to VietOCR without leaking neighbouring
        content from the source page.
        """
        if cropped is None or cropped.size == 0:
            return cropped
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if cropped.ndim == 3 else cropped
        h, w = gray.shape[:2]
        if h < 3 or w < 3:
            return cropped
        ink = gray < 210
        edge = max(1, min(3, h // 5, w // 8))
        edge_ratio = max(
            float(np.mean(ink[:edge, :])),
            float(np.mean(ink[-edge:, :])),
            float(np.mean(ink[:, :edge])),
            float(np.mean(ink[:, -edge:])),
        )
        if edge_ratio < 0.012:
            return cropped
        py = max(3, min(8, int(round(h * 0.12))))
        px = max(5, min(12, int(round(h * 0.20))))
        value = 255 if cropped.ndim == 2 else (255, 255, 255)
        return cv2.copyMakeBorder(
            cropped, py, py, px, px, cv2.BORDER_CONSTANT, value=value
        )

    @staticmethod
    def _retry_variant(cropped: np.ndarray) -> np.ndarray:
        """Mild contrast retry for genuinely low-confidence photographed text."""
        if cropped.ndim == 3:
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
        else:
            gray = cropped.copy()
        # Contrast stretch is intentionally gentler than CLAHE/sharpen; those
        # can create halos around old printed Vietnamese glyphs.
        lo, hi = np.percentile(gray, [2.0, 98.0])
        if hi - lo >= 20:
            gray = np.clip((gray.astype(np.float32) - lo) * 255.0 / (hi - lo), 0, 255).astype(np.uint8)
        if gray.shape[0] < 48:
            scale = min(2.0, 48.0 / max(1.0, float(gray.shape[0])))
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    def _predict_vietocr(self, cropped: np.ndarray) -> tuple[str, Optional[float]]:
        if cropped.ndim == 2:
            cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_GRAY2RGB)
        else:
            cropped_rgb = cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(cropped_rgb)
        with torch.no_grad():
            try:
                result = self.detector.predict(pil_img, return_prob=True)
            except TypeError:
                result = self.detector.predict(pil_img)
        if isinstance(result, tuple) and len(result) >= 2:
            text = result[0] or ""
            try:
                prob = float(result[1])
            except Exception:
                prob = None
            return str(text).strip(), prob
        return (str(result).strip() if result else ""), None

    @staticmethod
    def _prefix_retry_needed(text: str) -> bool:
        value = " ".join(str(text or "").split()).strip()
        if not value:
            return False
        tokens = value.split()
        first = tokens[0] if tokens else ""
        # A short alphabetic token at a list boundary can be unstable after
        # thresholding.  Trigger an alternate visual view without assuming any
        # particular language or expected word.
        if len(first) == 1 and first.isalpha() and len(tokens) >= 2:
            return True
        if first.endswith(")") and len(first) <= 4 and any(ch.isalpha() for ch in first[:-1]):
            return True
        if len(tokens) >= 2 and len(first) <= 8 and first.isalpha() and tokens[1].endswith(")"):
            return True
        return False

    @staticmethod
    def _binary_retry_variant(cropped: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if cropped.ndim == 3 else cropped.copy()
        if gray.shape[0] < 60:
            scale = min(2.2, 60.0 / max(1.0, float(gray.shape[0])))
            gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        # A mild blur before Otsu keeps old-paper noise from becoming fake dots.
        blur = cv2.GaussianBlur(gray, (3, 3), 0)
        _, bw = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

    @staticmethod
    def _choose_prefix_retry(base_text: str, retry_text: str, base_prob: Optional[float], retry_prob: Optional[float]) -> str:
        a = " ".join(str(base_text or "").split()).strip()
        b = " ".join(str(retry_text or "").split()).strip()
        if not a:
            return b
        if not b:
            return a
        if a == b:
            return a

        num_re = re.compile(r"^\s*\d{1,3}[\)\.]\s*")
        a_num = bool(num_re.match(a))
        b_num = bool(num_re.match(b))
        if a_num != b_num:
            # Only trust the numbered candidate if the remaining sentence is
            # strongly similar; this prevents inventing numbering on prose.
            aa = num_re.sub("", a) if a_num else a
            bb = num_re.sub("", b) if b_num else b
            import difflib
            ratio = difflib.SequenceMatcher(None, aa.lower(), bb.lower()).ratio()
            if ratio >= 0.72:
                return a if a_num else b

        # If one result is just a short hallucinated prefix in front of the same
        # sentence, prefer the shorter transcription.
        def suffix_similarity(shorter: str, longer: str) -> float:
            import difflib
            if len(shorter) > len(longer):
                shorter, longer = longer, shorter
            tail = longer[-len(shorter):] if shorter else ""
            return difflib.SequenceMatcher(None, shorter.lower(), tail.lower()).ratio()

        if abs(len(a) - len(b)) <= 14 and suffix_similarity(a, b) >= 0.86:
            if base_prob is None or retry_prob is None or abs((base_prob or 0) - (retry_prob or 0)) < 0.08:
                return a if len(a) <= len(b) else b

        if base_prob is not None and retry_prob is not None and retry_prob > base_prob + 0.045:
            return b
        return a

    def _read_vietocr_single(self, cropped: np.ndarray, coordinate=None) -> str:
        if cropped is None or cropped.size == 0:
            return ""

        base = self._add_safe_white_border(cropped)
        text, prob = self._predict_vietocr(base)

        # Retry only when the installed VietOCR exposes a confidence score and
        # is actually uncertain. This keeps normal CPU speed unchanged.
        if prob is not None and prob < 0.58:
            retry = self._add_safe_white_border(self._retry_variant(cropped))
            retry_text, retry_prob = self._predict_vietocr(retry)
            if retry_prob is not None and retry_prob > prob + 0.025 and retry_text:
                print(
                    f"  [VIETOCR RETRY] confidence {prob:.3f} -> {retry_prob:.3f}"
                )
                text, prob = retry_text, retry_prob

        # Targeted second view for visually unstable short boundary tokens.
        # Selection is based on OCR agreement/confidence, not expected content.
        if self._prefix_retry_needed(text):
            alt = self._add_safe_white_border(self._binary_retry_variant(cropped))
            alt_text, alt_prob = self._predict_vietocr(alt)
            chosen = self._choose_prefix_retry(text, alt_text, prob, alt_prob)
            if chosen != text:
                print(f"  [VIETOCR PREFIX RETRY] {text!r} -> {chosen!r}")
                text, prob = chosen, alt_prob if chosen == alt_text else None
        return self._verify_technical_crop(cropped, text.strip() if text else "", coordinate, prob)

    @staticmethod
    def _split_wide_text_crop(cropped: np.ndarray) -> list[np.ndarray]:
        """Split only very long *text* lines at real whitespace gaps.

        VietOCR keeps the line height fixed internally. Extremely wide phone
        photos therefore lose horizontal detail after resize and characters
        such as A/O, thẳng/thắng, tuyến/tuyển become less stable. Chunking a
        long physical line at a word-space keeps more pixels per glyph while
        the caller still reconstructs it as one Word line.
        """
        if cropped is None or cropped.size == 0:
            return []
        h, w = cropped.shape[:2]
        if h < 8 or w < 420 or (w / max(1.0, float(h))) < 16.0:
            return [cropped]

        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if cropped.ndim == 3 else cropped
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ink_per_col = np.sum(mask > 0, axis=0)
        # Columns with almost no ink are candidate word gaps.
        low = ink_per_col <= max(1, int(round(h * 0.025)))
        runs = []
        start = None
        for x, is_low in enumerate(low):
            if is_low and start is None:
                start = x
            elif not is_low and start is not None:
                if x - start >= max(4, int(round(h * 0.13))):
                    runs.append((start, x))
                start = None
        if start is not None and w - start >= max(4, int(round(h * 0.13))):
            runs.append((start, w))

        target = max(260, int(round(h * 13.5)))
        if w <= target * 1.18 or not runs:
            return [cropped]

        cuts = []
        left = 0
        while w - left > target * 1.18 and len(cuts) < 3:
            desired = left + target
            window = max(60, int(round(target * 0.28)))
            candidates = [r for r in runs if left + int(h * 3.0) < (r[0] + r[1]) / 2 < w - int(h * 3.0)]
            candidates = [r for r in candidates if abs(((r[0] + r[1]) / 2) - desired) <= window]
            if not candidates:
                break
            best = max(candidates, key=lambda r: ((r[1] - r[0]), -abs(((r[0] + r[1]) / 2) - desired)))
            cut = int(round((best[0] + best[1]) / 2.0))
            if cut - left < int(h * 4.5):
                break
            cuts.append(cut)
            left = cut

        if not cuts:
            return [cropped]

        bounds = [0, *cuts, w]
        chunks = []
        for a, b in zip(bounds[:-1], bounds[1:]):
            # Do not include source pixels from the neighbouring word. Synthetic
            # border in _read_vietocr_single gives each chunk breathing room.
            chunk = cropped[:, a:b]
            if chunk.size and chunk.shape[1] >= max(25, int(h * 2.0)):
                chunks.append(chunk)
        return chunks if len(chunks) >= 2 else [cropped]

    def _verify_technical_crop(self, cropped, text, coordinate=None, probability=None):
        verifier = getattr(self, "reliability", None)
        if verifier is None or self.ai_config.enabled:
            return text
        def retry():
            # Three preprocessing views of the same crop, same predictor.
            return [
                self._predict_vietocr(self._add_safe_white_border(self._retry_variant(cropped))),
                self._predict_vietocr(self._add_safe_white_border(self._binary_retry_variant(cropped))),
                self._predict_vietocr(self._fragment_white_border(cropped, 0.95)),
            ]
        return verifier.verify(cropped, text, retry=retry, bbox=coordinate, base_probability=probability)

    def _read_vietocr_crop(self, cropped: np.ndarray, coordinate=None) -> str:
        if cropped is None or cropped.size == 0:
            return ""
        chunks = self._split_wide_text_crop(cropped)
        if len(chunks) <= 1:
            return self._read_vietocr_single(cropped, coordinate)
        texts = [self._read_vietocr_single(chunk, coordinate).strip() for chunk in chunks]
        texts = [t for t in texts if t]
        if texts:
            print(f"  [VIETOCR CHUNK] {len(chunks)} parts")
        return " ".join(texts).strip()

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

    @staticmethod
    def _fragment_white_border(cropped: np.ndarray, horizontal_scale: float = 0.75) -> np.ndarray:
        """Add explicit whitespace around a clipped text fragment.

        VietOCR is autoregressive. When a crop ends exactly at an inline formula,
        a tight right/left edge can make the decoder continue with invented
        tokens (for example ``trị``, ``19`` or an extra list digit). A synthetic
        border gives the decoder a real visual stop without leaking pixels from
        the neighbouring formula.
        """
        if cropped is None or cropped.size == 0:
            return cropped
        h, w = cropped.shape[:2]
        px = max(8, min(28, int(round(max(1, h) * float(horizontal_scale)))))
        py = max(3, min(10, int(round(max(1, h) * 0.18))))
        value = 255 if cropped.ndim == 2 else (255, 255, 255)
        return cv2.copyMakeBorder(cropped, py, py, px, px, cv2.BORDER_CONSTANT, value=value)

    @staticmethod
    def _choose_fragment_consensus(
        first: str,
        second: str,
        first_prob: Optional[float],
        second_prob: Optional[float],
        boundary: str,
    ) -> str:
        """Choose the stable transcription from two whitespace variants.

        For a prefix immediately before a formula, hallucinations usually grow
        on the RIGHT; for a suffix they grow on the LEFT. When one result is a
        small extension of the other on the risky side, prefer the shorter stable
        result unless its confidence is materially worse.
        """
        a = " ".join(str(first or "").split()).strip()
        b = " ".join(str(second or "").split()).strip()
        if not a:
            return b
        if not b:
            return a
        if a == b:
            return a

        def conf_not_worse(short_p, long_p) -> bool:
            if short_p is None or long_p is None:
                return True
            return short_p >= long_p - 0.035

        def small_extension(short: str, long: str) -> bool:
            extra = max(0, len(long) - len(short))
            return extra <= max(10, int(round(len(short) * 0.28)))

        risk_right = boundary in {"right", "both"}
        risk_left = boundary in {"left", "both"}

        if risk_right:
            if b.startswith(a) and small_extension(a, b) and conf_not_worse(first_prob, second_prob):
                return a
            if a.startswith(b) and small_extension(b, a) and conf_not_worse(second_prob, first_prob):
                return b

        if risk_left:
            if b.endswith(a) and small_extension(a, b) and conf_not_worse(first_prob, second_prob):
                return a
            if a.endswith(b) and small_extension(b, a) and conf_not_worse(second_prob, first_prob):
                return b

        # Otherwise prefer confidence when available. With old VietOCR builds
        # that do not expose probabilities, the larger-border variant is safer.
        if first_prob is not None and second_prob is not None:
            return b if second_prob > first_prob + 0.015 else a
        return b

    @staticmethod
    def _restore_short_fragment_space(cropped: np.ndarray, text: str) -> str:
        """Restore one obvious word space in a short formula-adjacent suffix/prefix.

        VietOCR sometimes collapses ``theo m`` into ``theom`` after a displayed
        fraction. We only act when OCR returned a *single short token* and the
        source crop contains exactly two ink groups separated by a clear blank
        run. No dictionary or language-specific substitution is used.
        """
        value = " ".join(str(text or "").split()).strip()
        if not value or " " in value or len(value) < 3 or len(value) > 16:
            return value
        if cropped is None or cropped.size == 0:
            return value
        gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if cropped.ndim == 3 else cropped.copy()
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        ys, xs = np.where(mask > 0)
        if len(xs) < 4 or len(ys) < 4:
            return value
        x1, x2 = int(xs.min()), int(xs.max()) + 1
        y1, y2 = int(ys.min()), int(ys.max()) + 1
        mask = mask[y1:y2, x1:x2]
        h, w = mask.shape[:2]
        if h < 6 or w < 18:
            return value
        col = np.sum(mask > 0, axis=0)
        low = col <= max(1, int(round(h * 0.02)))
        min_gap = max(4, int(round(h * 0.17)))
        gaps=[]
        start=None
        for x, flag in enumerate(low):
            if flag and start is None:
                start=x
            elif not flag and start is not None:
                if x-start >= min_gap and start > 1 and x < w-1:
                    gaps.append((start,x))
                start=None
        if start is not None and w-start >= min_gap and start > 1:
            gaps.append((start,w))
        # Exactly one strong internal gap => exactly two visual words.
        gaps=[g for g in gaps if g[0] >= int(w*0.12) and g[1] <= int(w*0.88)]
        if len(gaps) != 1:
            return value
        gap_center=(gaps[0][0]+gaps[0][1])/2.0
        ratio=max(0.20,min(0.80,gap_center/max(1.0,float(w))))
        # Map visual x ratio to character ratio. Printed glyph widths vary, so
        # test the two nearest indices and prefer a non-trivial split.
        idx=int(round(len(value)*ratio))
        idx=max(1,min(len(value)-1,idx))
        if idx <= 1 or len(value)-idx <= 0:
            return value
        repaired=value[:idx].rstrip()+" "+value[idx:].lstrip()
        print(f"  [VIETOCR VISUAL SPACE] {value!r} -> {repaired!r}")
        return repaired

    def read_fragment(self, image_bgr, coordinate, *, boundary: str = "both") -> str:
        """OCR a text fragment adjacent to inline math.

        This intentionally differs from ``read_line``: it never samples extra
        source pixels across the fragment edge. Instead it adds synthetic white
        space and, in offline mode, uses a two-border consensus to suppress
        autoregressive continuation hallucinations.
        """
        crop = self._crop_coordinate(image_bgr, coordinate)
        if crop is None or crop.size == 0:
            return ""

        # AI mode must not double API calls/tokens. Give the configured vision
        # OCR one well-padded crop and keep the existing VietOCR fallback.
        if self.ai_config.enabled:
            padded = self._fragment_white_border(crop, 0.95)
            ai_text = self.ai_reader.recognize(padded)
            if ai_text is not None and ai_text.strip():
                return ai_text.strip()
            return self._read_vietocr_crop(padded)

        variant_a = self._fragment_white_border(crop, 0.62)
        variant_b = self._fragment_white_border(crop, 1.05)
        text_a, prob_a = self._predict_vietocr(variant_a)
        text_b, prob_b = self._predict_vietocr(variant_b)
        chosen = self._choose_fragment_consensus(
            text_a, text_b, prob_a, prob_b, boundary=boundary
        ).strip()
        restored = self._restore_short_fragment_space(crop, chosen)
        # Use the confidence of the actual selected reading, not a different view.
        probability = prob_a if chosen == text_a else (prob_b if chosen == text_b else None)
        return self._verify_technical_crop(crop, restored, coordinate, probability if restored == chosen else None)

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
            return [self._read_vietocr_crop(crop, coord) if crop.size else "" for crop, coord in zip(crops, coords)]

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

    def read_line_with_confidence(self, image_bgr, coordinate):
        """Local confirmation for residual recovery, not API OCR.

        Return the minimum chunk confidence rather than making unsupported
        confidence estimates. Normal OCR remains unchanged.
        """
        crop = self._crop_coordinate(image_bgr, coordinate)
        if crop.size == 0:
            return "", None
        texts, probs = [], []
        for chunk in self._split_wide_text_crop(crop):
            text, prob = self._predict_vietocr(self._add_safe_white_border(chunk))
            if not text or prob is None:
                return " ".join(texts + [text or ""]).strip(), None
            texts.append(text)
            probs.append(prob)
        return " ".join(texts).strip(), min(probs) if probs else None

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
                return self._read_vietocr_crop(cropped, coordinate)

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
