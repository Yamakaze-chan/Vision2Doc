from __future__ import annotations

from dataclasses import dataclass, asdict, field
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


@dataclass
class PageBoundary:
    points: list[list[float]] | None = None
    confidence: float = 0.0
    edge_support: float = 0.0
    should_warp: bool = False
    crop_only: bool = False
    source: str = "none"
    reason: str = "no_reliable_boundary"
    # Diagnostics only. Rejected corners are never sent to the warper.
    guard_rejections: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def detect_document_quad_detailed(
    image: np.ndarray,
    min_area_ratio: float = 0.28,
    max_area_ratio: float = 0.995,
) -> PageBoundary:
    """Visible page boundary, not an extrapolation beyond the photograph.

    Prefer supported edges and agreement with a bright-paper mask. For a page
    clipped by the camera frame use a conservative visible-page crop; its true
    four corners cannot be reconstructed reliably.
    """
    if image is None or image.size == 0:
        return PageBoundary()
    h, w = image.shape[:2]
    scale = min(1.0, 1200.0 / max(h, w))
    small = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image
    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 35, 105)
    edge_near = cv2.dilate(edges, np.ones((7, 7), np.uint8))
    close = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8), iterations=2)
    close = cv2.dilate(close, None, iterations=1)

    candidates = []
    paper_masks = []
    # A contour at the image boundary is open in Canny. Threshold masks
    # provide an independent way to recover that visible page polygon.
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]
    kernel_side = max(7, int(round(min(sh, sw) * .03)) | 1)
    kernel = np.ones((kernel_side, kernel_side), np.uint8)
    for name, channel in (("paper_luminance", gray), ("paper_chroma", 255 - sat)):
        _, mask = cv2.threshold(cv2.GaussianBlur(channel, (9, 9), 0), 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            filled = np.zeros_like(mask)
            cv2.drawContours(filled, [largest], -1, 255, -1)
            paper_masks.append((name, filled))
            candidates.append((name, cv2.convexHull(largest)))

    contours, _ = cv2.findContours(close, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    candidates.extend(("edges", cv2.convexHull(c)) for c in sorted(contours, key=cv2.contourArea, reverse=True)[:30])

    best = None
    guard_rejections = []
    checked_polygons = set()
    # A page-sized connected luminance mask is an independent spatial hint
    # that the paper continues outside a smaller, high-contrast rectangle.
    # Chroma alone is unsafe: a neutral desk is also low saturation.
    luminance_paper = next((mask for name,mask in paper_masks if name=="paper_luminance"), None)
    paper_area = int(np.count_nonzero(luminance_paper)) if luminance_paper is not None else 0
    for source, contour in candidates:
        perimeter = cv2.arcLength(contour, True)
        for epsilon in (.012, .018, .027):
            approx = cv2.approxPolyDP(contour, epsilon * perimeter, True)
            if len(approx) != 4 or not cv2.isContourConvex(approx):
                continue
            pts = _order_points(approx.reshape(4, 2))
            if len(np.unique(pts, axis=0)) != 4 or not _angles_reasonable(pts):
                continue
            ratio = cv2.contourArea(pts) / float(sw * sh)
            if not min_area_ratio <= ratio <= max_area_ratio:
                continue
            qw, qh = _quad_size(pts)
            if qw < sw * .35 or qh < sh * .35:
                continue

            support = []
            clipped_sides = 0
            margin = max(2, int(round(min(sw, sh) * .008)))
            for start, end in zip(pts, np.roll(pts, -1, axis=0)):
                samples = np.linspace(start, end, 80)
                xs = np.clip(np.rint(samples[:, 0]).astype(int), 0, sw - 1)
                ys = np.clip(np.rint(samples[:, 1]).astype(int), 0, sh - 1)
                on_frame = (xs <= margin) | (xs >= sw - 1 - margin) | (ys <= margin) | (ys >= sh - 1 - margin)
                valid = ~on_frame
                if np.mean(on_frame) > .7:
                    clipped_sides += 1
                if np.count_nonzero(valid) >= 12:
                    support.append(float(np.mean(edge_near[ys[valid], xs[valid]] > 0)))
            edge_support = float(np.mean(support)) if support else 0.0

            polygon = np.zeros((sh, sw), np.uint8)
            cv2.fillConvexPoly(polygon, np.rint(pts).astype(np.int32), 255)
            # V18: reject inner rectangles (table grids, form borders, frames)
            # that are substantially contained in a larger connected paper
            # surface. Strong edge support is NOT evidence of a page boundary
            # when that same surface visibly extends beyond the candidate.
            if luminance_paper is not None:
                candidate_area=int(np.count_nonzero(polygon))
                shared=int(np.count_nonzero((polygon>0)&(luminance_paper>0)))
                outside=paper_area-shared
                inside_coverage=shared/max(1,candidate_area)
                outside_fraction=outside/max(1,sw*sh)
                paper_coverage=shared/max(1,paper_area)
                if inside_coverage>=.88 and outside_fraction>=.085 and paper_coverage<.88:
                    key=tuple(np.rint(pts).astype(int).ravel())
                    if key not in checked_polygons:
                        checked_polygons.add(key)
                        if len(guard_rejections)<24:
                            guard_rejections.append({
                                "reason":"paper_extends_outside_candidate",
                                "source":source,
                                "points":(pts/scale).astype(float).tolist(),
                                "candidate_area_ratio":round(candidate_area/max(1,sw*sh),4),
                                "inside_paper_coverage":round(inside_coverage,4),
                                "outside_paper_fraction":round(outside_fraction,4),
                                "retained_paper_fraction":round(paper_coverage,4),
                            })
                    continue
            agreement = []
            for _, mask in paper_masks:
                union = np.count_nonzero((polygon > 0) | (mask > 0))
                agreement.append(np.count_nonzero((polygon > 0) & (mask > 0)) / max(1, union))
            consensus = sum(v >= .88 for v in agreement)
            # Do not treat a uniformly bright room or arbitrary text block as
            # a page. A clipped crop needs two well-supported visible edges
            # or independent masks agreeing plus visible edge evidence.
            if clipped_sides:
                if len(support) < 2 or (edge_support < .36 and not (consensus >= 2 and edge_support >= .15)):
                    continue
            elif edge_support < .42 and not (consensus >= 2 and edge_support >= .22):
                continue

            score = .48 * edge_support + .32 * ratio + .20 * max(agreement or [0.0])
            if best is None or score > best[0]:
                best = (score, pts, edge_support, clipped_sides, ratio, source)
    if best is None:
        # Safety first: when all quadrilaterals are unsafe, keep the original
        # framing. No inferred crop or warp is permitted in AUTO mode.
        if guard_rejections:
            return PageBoundary(reason="auto_crop_rejected_content_guard",guard_rejections=guard_rejections)
        return PageBoundary()
    score, pts, edge_support, clipped, ratio, source = best
    # Avoid resampling scans already aligned to the frame.
    target = np.float32([[0, 0], [sw-1, 0], [sw-1, sh-1], [0, sh-1]])
    near_frame = bool(np.max(np.linalg.norm(pts - target, axis=1)) < .035 * min(sw, sh))
    crop_only = bool(clipped and not near_frame)
    reason = "already_rectified" if near_frame else ("visible_page_clipped" if crop_only else "supported_quad")
    return PageBoundary(
        points=(pts / scale).astype(float).tolist(),
        confidence=float(min(1, score)),
        edge_support=edge_support,
        should_warp=not near_frame and not crop_only,
        crop_only=crop_only,
        source=source,
        reason=reason,
        guard_rejections=guard_rejections,
    )


def detect_document_quad(image: np.ndarray, min_area_ratio: float = .28, max_area_ratio: float = .995):
    """Compatibility helper for the existing GUI four-corner preview."""
    result = detect_document_quad_detailed(image, min_area_ratio, max_area_ratio)
    return result.points


def crop_visible_page(image: np.ndarray, points: list[list[float]]) -> np.ndarray:
    """Remove only well-supported exterior pixels; never invent missing page."""
    h, w = image.shape[:2]
    pts = np.rint(points).astype(np.int32)
    pts[:, 0] = np.clip(pts[:, 0], 0, w-1)
    pts[:, 1] = np.clip(pts[:, 1], 0, h-1)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, pts, 255)
    # Small safety margin avoids cutting characters at the crop edge.
    pad = max(2, int(round(min(h, w) * .006)))
    mask = cv2.dilate(mask, np.ones((2*pad+1, 2*pad+1), np.uint8))
    x, y, bw, bh = cv2.boundingRect(mask)
    output = image.copy()
    output[mask == 0] = 255
    return output[y:y+bh, x:x+bw].copy()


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
        boundary = None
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
            boundary = detect_document_quad_detailed(
                result,
                min_area_ratio=cfg.auto_perspective_min_area_ratio,
                max_area_ratio=cfg.auto_perspective_max_area_ratio,
            )
            info["perspective_detection"] = boundary.to_dict()
            points = boundary.points
            if boundary.reason=="auto_crop_rejected_content_guard":
                info["steps"].append("perspective_guard_keep_full_page")
        if points is not None:
            try:
                info["perspective_points"] = points
                if boundary is not None and boundary.crop_only:
                    result = crop_visible_page(result, points)
                    info["steps"].append("perspective_visible_crop")
                elif boundary is None or boundary.should_warp:
                    result = warp_document(result, points)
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
