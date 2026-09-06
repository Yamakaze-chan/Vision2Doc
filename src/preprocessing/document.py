from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .deskew import estimate_skew_angle
from .illumination import normalize_illumination
from .enhance import apply_clahe, sharpen_image, denoise_image
from .resize import upscale_image


@dataclass
class DocumentPreprocessConfig:
    """Unified preprocessing used by layout + OCR + formula + table.

    mode:
      - off: keep the decoded/oriented image untouched
      - auto: conservative document correction
      - manual: use manual sliders and optional 4 perspective corners
    """

    mode: str = "auto"
    brightness: float = 0.0          # -100..100 (manual)
    contrast: float = 1.0            # 0.5..2.0 (manual)
    rotation: float = 0.0            # fine angle in degrees (manual)
    quarter_turn: int = 0            # -1, 0, 1, 2 => multiples of 90 degrees
    perspective_mode: str = "auto"   # auto | manual | off
    perspective_points: list[list[float]] | None = None

    # Common enhancement switches. Auto mode decides whether to apply them.
    illumination: bool = True
    clahe: bool = True
    sharpen: bool = True
    denoise: bool = False
    resize: bool = True
    resize_min_long_side: int = 1500
    resize_max_long_side: int = 2400

    # Auto thresholds / safety limits.
    max_auto_skew: float = 7.0
    auto_perspective_min_area_ratio: float = 0.28
    auto_perspective_max_area_ratio: float = 0.995

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "DocumentPreprocessConfig":
        payload = dict(payload or {})
        allowed = set(cls.__dataclass_fields__.keys())
        clean = {k: v for k, v in payload.items() if k in allowed}
        cfg = cls(**clean)
        cfg.mode = str(cfg.mode or "auto").lower().strip()
        if cfg.mode not in {"off", "auto", "manual"}:
            cfg.mode = "auto"
        cfg.perspective_mode = str(cfg.perspective_mode or "auto").lower().strip()
        if cfg.perspective_mode not in {"off", "auto", "manual"}:
            cfg.perspective_mode = "auto"
        cfg.brightness = float(max(-100.0, min(100.0, float(cfg.brightness))))
        cfg.contrast = float(max(0.5, min(2.0, float(cfg.contrast))))
        cfg.rotation = float(max(-15.0, min(15.0, float(cfg.rotation))))
        try:
            cfg.quarter_turn = int(cfg.quarter_turn)
        except Exception:
            cfg.quarter_turn = 0
        cfg.quarter_turn = ((cfg.quarter_turn + 2) % 4) - 2
        return cfg

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DocumentPreprocessResult:
    image: np.ndarray
    info: dict[str, Any]


def load_image_oriented(path: str | Path) -> np.ndarray:
    """Read image while respecting EXIF orientation when Pillow is available."""
    path = Path(path)
    try:
        from PIL import Image, ImageOps

        with Image.open(path) as pil:
            pil = ImageOps.exif_transpose(pil).convert("RGB")
            rgb = np.asarray(pil)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    except Exception:
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Không thể đọc ảnh: {path}")
        return image


def _order_points(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).reshape(-1)
    ordered = np.zeros((4, 2), dtype=np.float32)
    ordered[0] = pts[np.argmin(s)]   # top-left
    ordered[2] = pts[np.argmax(s)]   # bottom-right
    ordered[1] = pts[np.argmin(d)]   # top-right
    ordered[3] = pts[np.argmax(d)]   # bottom-left
    return ordered


def _quad_size(points: np.ndarray) -> tuple[int, int]:
    tl, tr, br, bl = _order_points(points)
    width = max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl))
    height = max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl))
    return max(2, int(round(width))), max(2, int(round(height)))


def warp_document(image: np.ndarray, points: Iterable[Iterable[float]]) -> np.ndarray:
    pts = _order_points(np.asarray(list(points), dtype=np.float32))
    width, height = _quad_size(pts)
    dst = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(pts, dst)
    return cv2.warpPerspective(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _angles_reasonable(pts: np.ndarray) -> bool:
    pts = _order_points(pts)
    for i in range(4):
        p0 = pts[(i - 1) % 4]
        p1 = pts[i]
        p2 = pts[(i + 1) % 4]
        v1 = p0 - p1
        v2 = p2 - p1
        denom = (np.linalg.norm(v1) * np.linalg.norm(v2)) + 1e-6
        cos = float(np.dot(v1, v2) / denom)
        angle = float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
        if not 35.0 <= angle <= 145.0:
            return False
    return True


def detect_document_quad(
    image: np.ndarray,
    min_area_ratio: float = 0.28,
    max_area_ratio: float = 0.995,
) -> list[list[float]] | None:
    """Conservative page-boundary detector.

    It deliberately returns None when confidence is weak; bad perspective warps are
    much more harmful to OCR than skipping the correction.
    """
    if image is None or image.size == 0:
        return None

    h, w = image.shape[:2]
    scale = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()
    sh, sw = small.shape[:2]

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=2)
    edges = cv2.dilate(edges, None, iterations=1)

    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    page_area = float(sw * sh)
    candidates: list[tuple[float, np.ndarray]] = []

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
        area = float(cv2.contourArea(cnt))
        ratio = area / max(1.0, page_area)
        if ratio < min_area_ratio or ratio > max_area_ratio:
            continue
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.018 * peri, True)
        if len(approx) != 4 or not cv2.isContourConvex(approx):
            continue
        pts = approx.reshape(4, 2).astype(np.float32)
        if not _angles_reasonable(pts):
            continue
        q_w, q_h = _quad_size(pts)
        if q_w < sw * 0.35 or q_h < sh * 0.35:
            continue
        # Prefer larger quads and quads whose bounding box is page-like.
        x, y, bw, bh = cv2.boundingRect(approx)
        rectangularity = area / max(1.0, float(bw * bh))
        score = ratio * (0.75 + 0.25 * rectangularity)
        candidates.append((score, pts))

    if not candidates:
        return None

    _, pts = max(candidates, key=lambda x: x[0])
    if scale < 1:
        pts = pts / scale
    return [[float(x), float(y)] for x, y in _order_points(pts)]


def rotate_quarter(image: np.ndarray, quarter_turn: int) -> np.ndarray:
    q = int(quarter_turn) % 4
    if q == 1:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if q == 2:
        return cv2.rotate(image, cv2.ROTATE_180)
    if q == 3:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image.copy()


def rotate_fine(image: np.ndarray, angle: float) -> np.ndarray:
    if abs(float(angle)) < 0.01:
        return image.copy()
    h, w = image.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, float(angle), 1.0)
    cos = abs(matrix[0, 0])
    sin = abs(matrix[0, 1])
    new_w = int(h * sin + w * cos)
    new_h = int(h * cos + w * sin)
    matrix[0, 2] += new_w / 2.0 - center[0]
    matrix[1, 2] += new_h / 2.0 - center[1]
    return cv2.warpAffine(
        image,
        matrix,
        (new_w, new_h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def apply_brightness_contrast(image: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    alpha = float(max(0.5, min(2.0, contrast)))
    beta = float(max(-100.0, min(100.0, brightness)))
    # Do not use convertScaleAbs here: abs() would turn negative dark pixels
    # bright when the user lowers brightness.
    work = image.astype(np.float32) * alpha + beta
    return np.clip(work, 0, 255).astype(np.uint8)


def _luminance_stats(image: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    sample = gray
    h, w = gray.shape[:2]
    if max(h, w) > 1000:
        scale = 1000.0 / max(h, w)
        sample = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    p5, p50, p95 = np.percentile(sample, [5, 50, 95])
    return {
        "mean": float(np.mean(sample)),
        "std": float(np.std(sample)),
        "p5": float(p5),
        "median": float(p50),
        "p95": float(p95),
    }


def _auto_tone(image: np.ndarray, *, enable_illumination: bool = True, enable_clahe: bool = True) -> tuple[np.ndarray, list[str], dict[str, float]]:
    before = _luminance_stats(image)
    result = image
    applied: list[str] = []

    # Uneven/dim paper: illumination correction is safer than blunt thresholding.
    if enable_illumination and (before["mean"] < 205.0 or before["p95"] < 238.0):
        result = normalize_illumination(result, blur_ratio=0.035, normalized_weight=0.72)
        applied.append("illumination")

    stats = _luminance_stats(result)
    if stats["mean"] < 170.0:
        # Mild lift only. Avoid washing out thin formula strokes.
        beta = min(28.0, max(7.0, (185.0 - stats["mean"]) * 0.38))
        result = apply_brightness_contrast(result, beta, 1.0)
        applied.append(f"brightness(+{beta:.1f})")
        stats = _luminance_stats(result)

    dynamic = stats["p95"] - stats["p5"]
    if enable_clahe and (dynamic < 150.0 or stats["std"] < 47.0):
        result = apply_clahe(result, clip_limit=1.6, tile_grid_size=(8, 8), mix=0.45)
        applied.append("clahe")

    return result, applied, before


class DocumentPreprocessor:
    def __init__(self, config: DocumentPreprocessConfig | dict[str, Any] | None = None):
        self.config = config if isinstance(config, DocumentPreprocessConfig) else DocumentPreprocessConfig.from_dict(config)

    def process(self, image: np.ndarray) -> DocumentPreprocessResult:
        if image is None or image.size == 0:
            raise ValueError("Image cannot be empty.")

        cfg = self.config
        result = image.copy()
        original_h, original_w = result.shape[:2]
        info: dict[str, Any] = {
            "mode": cfg.mode,
            "original_size": {"width": original_w, "height": original_h},
            "steps": [],
            "perspective_points": None,
            "auto_skew_angle": 0.0,
        }

        if cfg.mode == "off":
            info["processed_size"] = {"width": original_w, "height": original_h}
            return DocumentPreprocessResult(result, info)

        if cfg.quarter_turn:
            result = rotate_quarter(result, cfg.quarter_turn)
            info["steps"].append(f"rotate_90x{cfg.quarter_turn}")

        perspective_mode = cfg.perspective_mode
        points = None
        if perspective_mode == "manual" and cfg.perspective_points and len(cfg.perspective_points) == 4:
            points = cfg.perspective_points
            # GUI stores manual corners normalized (0..1), so the same points
            # remain valid regardless of preview size or later image decoding.
            try:
                arr = np.asarray(points, dtype=np.float32).reshape(4, 2)
                if float(np.max(arr)) <= 1.5:
                    ph, pw = result.shape[:2]
                    arr[:, 0] *= float(pw)
                    arr[:, 1] *= float(ph)
                    points = arr.tolist()
            except Exception:
                pass
        elif perspective_mode == "auto" or (cfg.mode == "auto" and perspective_mode != "off"):
            points = detect_document_quad(
                result,
                min_area_ratio=cfg.auto_perspective_min_area_ratio,
                max_area_ratio=cfg.auto_perspective_max_area_ratio,
            )
        if points is not None:
            try:
                result = warp_document(result, points)
                info["perspective_points"] = points
                info["steps"].append(f"perspective_{perspective_mode}")
            except Exception as exc:
                info["perspective_error"] = str(exc)

        if cfg.mode == "auto":
            angle = float(estimate_skew_angle(result, max_angle=float(cfg.max_auto_skew)))
            info["auto_skew_angle"] = angle
            if abs(angle) >= 0.20:
                result = rotate_fine(result, angle)
                info["steps"].append(f"deskew({angle:.2f}deg)")

            result, tone_steps, tone_before = _auto_tone(
                result, enable_illumination=cfg.illumination, enable_clahe=cfg.clahe
            )
            info["luminance_before"] = tone_before
            info["steps"].extend(tone_steps)

            # Slight sharpening is useful for phone photos, but only when resolution is adequate.
            if cfg.denoise:
                result = denoise_image(result, strength=2.2)
                info["steps"].append("denoise")
            if cfg.sharpen and min(result.shape[:2]) >= 700:
                result = sharpen_image(result, sigma=1.0, amount=0.35)
                info["steps"].append("sharpen")
        else:
            if abs(cfg.rotation) >= 0.01:
                result = rotate_fine(result, cfg.rotation)
                info["steps"].append(f"rotation({cfg.rotation:.2f}deg)")
            if abs(cfg.brightness) >= 0.01 or abs(cfg.contrast - 1.0) >= 0.005:
                result = apply_brightness_contrast(result, cfg.brightness, cfg.contrast)
                info["steps"].append(f"tone(b={cfg.brightness:.1f},c={cfg.contrast:.2f})")
            if cfg.illumination:
                result = normalize_illumination(result, blur_ratio=0.035, normalized_weight=0.55)
                info["steps"].append("illumination")
            if cfg.clahe:
                result = apply_clahe(result, clip_limit=1.5, tile_grid_size=(8, 8), mix=0.35)
                info["steps"].append("clahe")
            if cfg.sharpen:
                result = sharpen_image(result, sigma=1.0, amount=0.30)
                info["steps"].append("sharpen")
            if cfg.denoise:
                result = denoise_image(result, strength=2.5)
                info["steps"].append("denoise")

        if cfg.resize:
            h, w = result.shape[:2]
            long_side = max(h, w)
            if long_side < int(cfg.resize_min_long_side):
                scale = min(float(cfg.resize_max_long_side) / max(1, long_side), float(cfg.resize_min_long_side) / max(1, long_side))
                if scale > 1.03:
                    result = upscale_image(result, scale=scale, max_long_side=int(cfg.resize_max_long_side))
                    info["steps"].append(f"resize({scale:.2f}x)")

        ph, pw = result.shape[:2]
        info["processed_size"] = {"width": pw, "height": ph}
        info["luminance_after"] = _luminance_stats(result)
        return DocumentPreprocessResult(result, info)

    __call__ = process
