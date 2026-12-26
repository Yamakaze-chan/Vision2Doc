import re
import sys
import time
import traceback
from pathlib import Path

from runtime_paths import APP_DIR, configure_runtime_environment

# Quan trọng cho PyInstaller: cấu hình model/cache trước khi PaddleOCR/PaddleX import.
configure_runtime_environment()

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from paddleocr import LayoutDetection

sys.path.append(str(APP_DIR))

from src.core.line_splitter import TextLineSplitter
from src.core.formula_recognizer import FormulaRecognizer
from src.core.ocr_reader import VietOCRLineReader
from src.core.table_structure import TableStructureAnalyzer
from src.core.label_normalize import LabelNormalizer
from src.preprocessing import (
    ImagePreprocessor, PreprocessConfig,
    DocumentPreprocessor, DocumentPreprocessConfig, load_image_oriented,
)
from src.core.layout_multiscale import predict_layout_multiscale
from src.core.layout_engine import refine_layout, sanitize_boxes, conflicting_visual_owner, write_layout_diagnostics
from src.core.residual_recovery import recover_unassigned_text_lines
from src.core.pipeline_safety import valid_bbox, run_diagnostic, write_debug_json
from src.core.output_safety import write_image, reserve_output_dir, require_fresh_target, inspect_docx, validate_table_grid
from src.core.text_row_geometry import repair_merged_text_lines
from src.core.sparse_cell import sparse_cell_crop
from src.core.line_integrity import repair_detached_bands, repair_cell_splits, repair_tiled_rows
from src.core.layout_cleanup import (
    effective_label,
    force_effective_labels,
    deduplicate_final_text_lines,
)
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig
from src.reconstruction.omml_math import normalize_formula_latex

INPUT_DIR = APP_DIR / "input"
OUTPUT_DIR = APP_DIR / "output"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TEXT_LABELS = {
    "text",
    "paragraph_title",
    "doc_title",
    "figure_title",
    "vision_title",
    "header",
    "footer",
    "footnote",
    "aside_text",
    "number",
    "formula_number",
}

PIPELINE_PATCH_VERSION = "V26-generalization-stabilization"
ENABLE_LINE_INTEGRITY = True  # Set False to use the V21 line-routing baseline.



# =========================================================
# LAYOUT PREPROCESS CONFIG
# =========================================================
# Bật/tắt toàn bộ preprocessing cho PP-DocLayout.
ENABLE_LAYOUT_PREPROCESS = False

# Có thể thêm/bỏ từng step mà không sửa pipeline.
# Khuyến nghị test lần lượt:
#   ("resize",)
#   ("resize", "illumination")
#   ("resize", "illumination", "clahe")
#   ("resize", "illumination", "clahe", "sharpen")
LAYOUT_PREPROCESS_STEPS = (
    # Ảnh bạn gửi cho thấy CLAHE + sharpen đang tạo halo/noise quanh chữ.
    # Với PP-DocLayout, ưu tiên raw image + tiled detection.
    # Khi cần thử lại preprocessing, có thể bật từng step ở đây.
    "illumination",
)

# =========================================================
# MULTI-SCALE / TILED LAYOUT DETECTION
# =========================================================
# Đây mới là phần xử lý chính cho trường hợp model miss block nhỏ.
ENABLE_LAYOUT_MULTISCALE = True

# Full page + 2x2 tiles = 5 lượt detect / trang.
# Nếu vẫn miss nhiều, tăng ROWS=3 (sẽ chậm hơn).
LAYOUT_TILE_ROWS = 2
LAYOUT_TILE_COLS = 2
LAYOUT_TILE_OVERLAP = 0.20
LAYOUT_SAVE_DEBUG_TILES = True
# Desktop quality first. Set True only after benchmarking recall.
LAYOUT_ADAPTIVE_TILES = False


def get_font(size=13):
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def overlap_ratio(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    return inter / area


def vertical_overlap_ratio(a, b):
    """Tỉ lệ giao nhau theo chiều dọc, tính trên chiều cao của bbox a."""
    y1 = max(a[1], b[1])
    y2 = min(a[3], b[3])
    if y2 <= y1:
        return 0.0
    return (y2 - y1) / max(1, a[3] - a[1])


def has_ink(image, bbox, threshold=0.008):
    """Bỏ các crop gần như trắng để tránh gọi OCR không cần thiết."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return False

    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    return np.mean(gray < 190) >= threshold



def text_fragment_stats(image, bbox):
    """Geometry/ink stats used to reject tiny OCR crops before VietOCR sees them."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return {"width": 0, "height": 0, "ink_ratio": 0.0, "components": 0, "tight_width": 0, "tight_height": 0}

    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Remove one-pixel crop borders; they are often remnants of table/formula masks.
    if mask.shape[0] > 4 and mask.shape[1] > 4:
        mask[:1, :] = 0
        mask[-1:, :] = 0
        mask[:, :1] = 0
        mask[:, -1:] = 0

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return {"width": x2-x1, "height": y2-y1, "ink_ratio": 0.0, "components": 0, "tight_width": 0, "tight_height": 0}

    n, _, cc_stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    components = 0
    for i in range(1, n):
        _, _, cw, ch, area = cc_stats[i]
        if area >= 2 and cw >= 1 and ch >= 2:
            components += 1

    return {
        "width": x2 - x1,
        "height": y2 - y1,
        "ink_ratio": float(np.mean(mask > 0)),
        "components": components,
        "tight_width": int(xs.max() - xs.min() + 1),
        "tight_height": int(ys.max() - ys.min() + 1),
    }


def _fragment_reference_height(st, line_height):
    """Return the glyph-scale height for formula-adjacent text fragments.

    A mixed line that contains a tall fraction/system can be 2-3x taller than
    the surrounding prose. Using the *parent line height* to judge a short word
    such as ``và`` or ``Cho biểu thức`` makes perfectly valid text look like a
    tiny hallucinated crop. V12 derives the scale from the fragment's own ink.
    """
    line_h = max(1.0, float(line_height))
    tight_h = max(1.0, float(st.get("tight_height") or 0))
    box_h = max(1.0, float(st.get("height") or 0))
    # Tight ink is the best signal; allow a little breathing room but never let
    # a tall neighbouring fraction dominate the decision.
    ref = max(8.0, min(line_h, max(tight_h * 1.18, min(box_h, tight_h * 1.35))))
    return ref


def should_ocr_text_fragment(image, bbox, line_height, *, min_ink_ratio=0.0035):
    """Reject genuinely tiny residual crops without deleting real short words."""
    st = text_fragment_stats(image, bbox)
    width = st["width"]
    height = st["height"]
    ref_h = _fragment_reference_height(st, line_height)

    if width < 8 or height < 4 or st["ink_ratio"] < min_ink_ratio:
        return False

    # Use the fragment's own glyph height, not a tall formula's line height.
    if width < max(12.0, ref_h * 0.65):
        return False

    if st["tight_width"] < max(4.0, ref_h * 0.24) and st["components"] <= 2:
        return False

    if width < ref_h * 1.05 and st["components"] <= 1:
        return False

    return True


def plausible_fragment_text(text, bbox, line_height, image=None):
    """Post-OCR sanity check for formula-adjacent text fragments.

    V11 compared character density against the parent line height. On a line
    containing a fraction this incorrectly discarded e.g. ``Cho biểu thức`` and
    the connector ``và``. V12 compares against the fragment's own visual height.
    """
    value = str(text or "").strip()
    if not value:
        return False

    x1, y1, x2, y2 = map(float, bbox)
    width = max(1.0, x2 - x1)
    box_h = max(1.0, y2 - y1)
    if image is not None:
        st = text_fragment_stats(image, bbox)
        ref_h = _fragment_reference_height(st, line_height)
    else:
        ref_h = max(8.0, min(max(1.0, float(line_height)), box_h))
    compact_len = len(re.sub(r"\s+", "", value))

    if width < ref_h * 3.0:
        max_chars = max(3, int(round(width / max(1.0, ref_h * 0.34))) + 2)
        if compact_len > max_chars:
            return False

    return True


def filter_formula_detections(layout_boxes, image_shape):
    """Remove only degenerate/tiny formula detections before masking text OCR.

    Small real inline expressions are preserved; this targets 1-5 px noise boxes
    that otherwise create blank holes and tiny neighbouring OCR crops.
    """
    h, w = image_shape[:2]
    min_side = max(5, int(round(min(h, w) * 0.0015)))
    min_area = max(36, int(round(h * w * 0.000002)))
    candidates = []

    for box in layout_boxes or []:
        if effective_label(box) != "formula":
            continue
        b = box.get("coordinate")
        if not b:
            continue
        x1, y1, x2, y2 = map(int, b)
        bw, bh = x2 - x1, y2 - y1
        if bw < min_side or bh < min_side or bw * bh < min_area:
            print(f"  [DROP TINY FORMULA] bbox={b} size={bw}x{bh}")
            continue
        candidates.append({"bbox": [x1, y1, x2, y2], "score": float(box.get("score") or 0.0)})

    # Geometry de-dup so the mask/router sees each formula once.
    candidates.sort(key=lambda item: (item["score"], bbox_area_local(item["bbox"])), reverse=True)
    kept = []
    for item in candidates:
        if any(same_formula_region(item["bbox"], k["bbox"], iou_threshold=0.42) for k in kept):
            continue
        kept.append(item)
    return [item["bbox"] for item in kept]


def bbox_area_local(bbox):
    x1, y1, x2, y2 = map(float, bbox)
    return max(0.0, x2-x1) * max(0.0, y2-y1)


def expand_bbox(bbox, image_shape, pad_x=0, pad_y=0):
    """Mở rộng bbox nhưng không vượt khỏi ảnh."""
    h, w = image_shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    return [
        max(0, x1 - int(pad_x)),
        max(0, y1 - int(pad_y)),
        min(w, x2 + int(pad_x)),
        min(h, y2 + int(pad_y)),
    ]


def inset_bbox(bbox, image_shape, pad=4):
    """Thu bbox vào trong để tránh border của table cell lọt vào VietOCR."""
    h, w = image_shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    max_pad_x = max(0, (x2 - x1 - 2) // 4)
    max_pad_y = max(0, (y2 - y1 - 2) // 4)
    px = min(max(0, int(pad)), max_pad_x)
    py = min(max(0, int(pad)), max_pad_y)
    return [
        max(0, x1 + px),
        max(0, y1 + py),
        min(w, x2 - px),
        min(h, y2 - py),
    ]


def infer_ocr_line_label(text, current_label):
    """Preserve the detector/layout semantic label.

    OCR text is content, not layout evidence.  Do not promote/demote labels from
    language-specific words or numbering patterns; that made the pipeline fit a
    single test document instead of general photographed documents.
    """
    return str(current_label or "").lower()


def _compose_segments_text(segments):
    parts = []
    for seg in segments or []:
        if seg.get("type") == "formula":
            value = str(seg.get("latex") or "").strip()
            if value:
                parts.append(f"\\({value}\\)")
        else:
            value = str(seg.get("text") or "").strip()
            if value:
                parts.append(value)
    return " ".join(parts).strip()


def map_bbox_between_shapes(bbox, from_shape, to_shape):
    """
    Map bbox từ ảnh detector về hệ tọa độ ảnh gốc.

    from_shape: shape của ảnh đã preprocess đưa vào PP-DocLayout.
    to_shape:   shape của ảnh gốc dùng cho OCR / table / DOCX.
    """
    from_h, from_w = from_shape[:2]
    to_h, to_w = to_shape[:2]

    sx = to_w / max(1.0, float(from_w))
    sy = to_h / max(1.0, float(from_h))

    x1, y1, x2, y2 = map(float, bbox)

    mapped = [
        int(round(x1 * sx)),
        int(round(y1 * sy)),
        int(round(x2 * sx)),
        int(round(y2 * sy)),
    ]

    return [
        max(0, min(to_w, mapped[0])),
        max(0, min(to_h, mapped[1])),
        max(0, min(to_w, mapped[2])),
        max(0, min(to_h, mapped[3])),
    ]


def expand_bbox_x_ratio(bbox, image_shape, ratio=0.001):
    """
    Mở rộng bbox theo X mỗi phía = ratio * chiều rộng ảnh.
    ratio=0.001 tương đương 0.1% chiều rộng ảnh mỗi phía.
    """
    h, w = image_shape[:2]
    pad_x = max(1, int(round(w * float(ratio))))
    x1, y1, x2, y2 = map(int, bbox)

    return [
        max(0, x1 - pad_x),
        max(0, y1),
        min(w, x2 + pad_x),
        min(h, y2),
    ]



def bbox_iou(a, b):
    """IoU giữa 2 bbox [x1,y1,x2,y2]."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1, area_a + area_b - inter)


def same_formula_region(a, b, iou_threshold=0.55):
    """So khớp formula bbox kể cả khi một bbox đã được expand vài pixel."""
    if bbox_iou(a, b) >= iou_threshold:
        return True

    ax = (a[0] + a[2]) / 2.0
    ay = (a[1] + a[3]) / 2.0
    bx = (b[0] + b[2]) / 2.0
    by = (b[1] + b[3]) / 2.0

    aw = max(1.0, a[2] - a[0])
    ah = max(1.0, a[3] - a[1])
    bw = max(1.0, b[2] - b[0])
    bh = max(1.0, b[3] - b[1])

    return (
        abs(ax - bx) <= 0.18 * max(aw, bw)
        and abs(ay - by) <= 0.22 * max(ah, bh)
    )


def formula_region_is_captured(region, captured_boxes, coverage_threshold=0.56):
    """Return True when a deferred detector box is already represented by math segments.

    V11 could emit a second standalone formula when one large detector box had
    been safely split into two inline equations. IoU with either child alone is
    small, so simple pairwise de-duplication misses it. V12 measures the union
    coverage of all captured formula rectangles over the deferred region.
    """
    if not region or not captured_boxes:
        return False
    rx1, ry1, rx2, ry2 = map(float, region)
    rw, rh = max(1.0, rx2-rx1), max(1.0, ry2-ry1)
    area = rw * rh

    # Fast containment case for small detector fragments such as x_1/x_2 that
    # were already merged into one trustworthy inline formula segment.
    rcx, rcy = (rx1+rx2)/2.0, (ry1+ry2)/2.0
    for cb in captured_boxes:
        cx1, cy1, cx2, cy2 = map(float, cb)
        if cx1 <= rcx <= cx2 and cy1 <= rcy <= cy2:
            inter = max(0.0, min(rx2,cx2)-max(rx1,cx1)) * max(0.0, min(ry2,cy2)-max(ry1,cy1))
            if inter / area >= 0.45:
                return True

    # Exact rectangle-union coverage inside the deferred box via x sweep.
    rects=[]
    for cb in captured_boxes:
        x1=max(rx1,float(cb[0])); y1=max(ry1,float(cb[1])); x2=min(rx2,float(cb[2])); y2=min(ry2,float(cb[3]))
        if x2>x1 and y2>y1:
            rects.append((x1,y1,x2,y2))
    if not rects:
        return False
    xs=sorted({rx1,rx2,*[r[0] for r in rects],*[r[2] for r in rects]})
    covered=0.0
    for xa,xb in zip(xs[:-1],xs[1:]):
        if xb<=xa: continue
        intervals=[]
        for x1,y1,x2,y2 in rects:
            if x1 < xb and x2 > xa:
                intervals.append((y1,y2))
        if not intervals: continue
        intervals.sort()
        ya,yb=intervals[0]
        ycov=0.0
        for a,b in intervals[1:]:
            if a<=yb:
                yb=max(yb,b)
            else:
                ycov += yb-ya; ya,yb=a,b
        ycov += yb-ya
        covered += (xb-xa)*ycov
    return covered / area >= float(coverage_threshold)


def bbox_center_inside(inner_bbox, outer_bbox):
    x1, y1, x2, y2 = map(float, inner_bbox)
    ox1, oy1, ox2, oy2 = map(float, outer_bbox)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def formula_latex_is_plausible(latex: str) -> bool:
    """Reject FormulaNet outputs that are clearly environment/noise tokens.

    A rejected detection is routed back through text OCR instead of deleting the
    corresponding pixels from the line. This is deliberately conservative: a
    short mathematical symbol such as ``x`` is allowed, while bare words such as
    ``array``/``aligned`` or long English-looking hallucinations are not.
    """
    value = normalize_formula_latex(latex) if latex else ""
    if not value:
        return False

    compact = re.sub(r"\s+", "", value)
    lowered = compact.lower().strip(".;,:()[]{}")
    if not lowered:
        return False

    env_only = {
        "array", "aligned", "alignedat", "matrix", "smallmatrix",
        "pmatrix", "bmatrix", "bmatrix", "vmatrix", "cases", "split",
        "gathered", "begin", "end",
    }
    if lowered in env_only:
        return False

    # A control/environment wrapper with no real body is not an equation.
    body_probe = re.sub(r"\\(?:begin|end)\{[^{}]+\}", "", value)
    body_probe = re.sub(r"\\[A-Za-z]+\*?", "", body_probe)
    body_probe = re.sub(r"[\s{}\\&]", "", body_probe)
    if not body_probe:
        return False

    # Normal mathematical signals. Long alphabetic-only outputs without any of
    # these are a common FormulaNet false positive on normal Vietnamese text.
    has_math_signal = bool(re.search(
        r"[0-9=+\-*/^_<>≤≥√∑∫{}()[\]]|"
        r"\\(?:frac|dfrac|tfrac|sqrt|begin|sin|cos|tan|cot|log|ln|"
        r"therefore|ctherefore|perp|parallel|angle|cdot|times)\b",
        value,
    ))
    alpha_only = re.fullmatch(r"[A-Za-z]+", compact)
    if alpha_only and len(compact) >= 4 and not has_math_signal:
        return False

    # Raw environment names embedded as ordinary text indicate a broken crop.
    if re.search(r"(?i)\b(?:begin|end)\s*(?:array|aligned|matrix|cases)\b", value):
        return False

    return True


def formula_box_is_substantial(bbox, line_bbox) -> bool:
    """Keep trivial one-glyph math inside VietOCR instead of fragmenting a line.

    Single letters such as A/x/y are normally read better as part of the text
    line. Tall fractions and real equations are still routed to FormulaNet.
    """
    fx1, fy1, fx2, fy2 = map(float, bbox)
    lx1, ly1, lx2, ly2 = map(float, line_bbox)
    fw = max(1.0, fx2 - fx1)
    fh = max(1.0, fy2 - fy1)
    lh = max(1.0, ly2 - ly1)

    # Tall object => fraction/radical/system; always preserve as math.
    if fh >= lh * 1.20:
        return True
    # Wide expression => equation/expression rather than a single glyph.
    if fw >= lh * 1.35:
        return True
    # Medium-sized expressions can still be real x^2 / x_1 style math.
    if fw >= lh * 0.95 and fh >= lh * 0.78:
        return True
    return False


def _formula_output_suspicious(latex: str) -> bool:
    value = normalize_formula_latex(latex) if latex else ""
    compact = re.sub(r"\s+", " ", value).strip()
    if not compact:
        return True
    if "==" in compact or "=== " in compact:
        return True
    # FormulaNet sometimes turns a Vietnamese connector inside one oversized
    # formula crop into stray alphabetic tokens such as ``a a==``.
    if re.search(r"(?<!\\)\b[A-Za-z]{2,}\b", compact):
        allowed = {"sin", "cos", "tan", "cot", "log", "ln", "lim"}
        words = {w.lower() for w in re.findall(r"(?<!\\)\b[A-Za-z]{2,}\b", compact)}
        if any(w not in allowed for w in words):
            return True
    if re.search(r"(?:^|\s)[A-Za-z](?:\s+[A-Za-z]){1,}(?:\s|=|$)", compact):
        return True
    return False


def _local_numeric_superscript_boxes(image, bbox, max_boxes=4):
    """Locate base+numeric-superscript micro-expressions inside a short formula.

    This does not classify the digit itself. It only finds script geometry so a
    second, much tighter FormulaNet pass can verify e.g. x^4 independently from
    the full polynomial. Returned boxes are page coordinates, left-to-right.
    """
    if image is None:
        return []
    H,W=image.shape[:2]
    x1,y1,x2,y2=map(int,bbox)
    x1,x2=max(0,x1),min(W,x2); y1,y2=max(0,y1),min(H,y2)
    if x2<=x1 or y2<=y1:
        return []
    crop=image[y1:y2,x1:x2]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    _,mask=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
    n,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    comps=[]
    for i in range(1,n):
        x,y,cw,ch,area=map(int,stats[i])
        if area<3 or cw<1 or ch<2:
            continue
        # Ignore very long fraction/rule remnants; this verifier is for simple
        # one-line script geometry only.
        if cw >= mask.shape[1]*0.40 and ch <= 3:
            continue
        comps.append((x,y,cw,ch,area))
    if len(comps)<2:
        return []
    heights=np.array([c[3] for c in comps],dtype=np.float32)
    tall=[c for c in comps if c[3] >= max(6.0,float(np.percentile(heights,60))*0.85)]
    if not tall:
        return []
    main_h=float(np.median([c[3] for c in tall]))
    baseline=float(np.median([c[1]+c[3] for c in tall]))
    supers=[]
    for c in comps:
        cx=c[0]+c[2]/2.0; bottom=c[1]+c[3]
        if c[3] <= main_h*0.82 and bottom <= baseline-main_h*0.12:
            # Find nearest normal-height base glyph on the left.
            bases=[]
            for b in tall:
                bcx=b[0]+b[2]/2.0
                gap=c[0]-(b[0]+b[2])
                if bcx < cx and gap <= main_h*0.95 and (cx-bcx) <= main_h*1.8:
                    bases.append((cx-bcx,b))
            if not bases:
                continue
            base=min(bases,key=lambda t:t[0])[1]
            bx1=min(base[0],c[0]); by1=min(base[1],c[1]); bx2=max(base[0]+base[2],c[0]+c[2]); by2=max(base[1]+base[3],c[1]+c[3])
            padx=max(2,int(round(main_h*0.18))); pady=max(2,int(round(main_h*0.15)))
            supers.append([max(0,x1+bx1-padx),max(0,y1+by1-pady),min(W,x1+bx2+padx),min(H,y1+by2+pady)])
    # Deduplicate overlapping micro boxes.
    out=[]
    for b in sorted(supers,key=lambda z:z[0]):
        if out and bbox_iou(out[-1],b) >= 0.45:
            out[-1]=[min(out[-1][0],b[0]),min(out[-1][1],b[1]),max(out[-1][2],b[2]),max(out[-1][3],b[3])]
        else:
            out.append(b)
    return out[:max_boxes]


def _verify_numeric_superscripts_locally(image, bbox, latex, formula_recognizer):
    """Replace numeric exponents only with a 2-of-3 local FormulaNet consensus."""
    value=str(latex or "")
    matches=list(re.finditer(r"\^\{([0-9]+)\}|\^([0-9]+)",value))
    if not matches:
        return value
    micro=_local_numeric_superscript_boxes(image,bbox,max_boxes=len(matches)+1)
    if not micro:
        return value
    # We can only map script occurrences safely when visual and LaTeX counts agree.
    if len(micro) != len(matches):
        return value
    replacements=[]
    for mb in micro:
        candidates=[]
        try:
            first=formula_recognizer.recognize_crop(image,mb,padding=1)
            if first: candidates.append(normalize_formula_latex(first))
            if hasattr(formula_recognizer,"recognize_crop_variants"):
                for v in formula_recognizer.recognize_crop_variants(image,mb,padding=1):
                    if v: candidates.append(normalize_formula_latex(v))
        except Exception as exc:
            print(f"  [SCRIPT VERIFY ERROR] bbox={mb} -> {exc}")
            candidates=[]
        digits=[]
        for cand in candidates:
            m=re.search(r"\^\{([0-9]+)\}|\^([0-9]+)",cand or "")
            if m:
                digits.append(m.group(1) or m.group(2))
        if not digits:
            replacements.append(None); continue
        counts={d:digits.count(d) for d in set(digits)}
        winner=max(counts,key=counts.get)
        replacements.append(winner if counts[winner] >= 2 else None)
    if not any(replacements):
        return value
    pieces=[]; last=0
    for m,new_digit in zip(matches,replacements):
        pieces.append(value[last:m.start()])
        if new_digit and new_digit != (m.group(1) or m.group(2)):
            pieces.append("^{"+new_digit+"}")
            print(f"  [SCRIPT LOCAL VERIFY] {(m.group(1) or m.group(2))!r} -> {new_digit!r} bbox={bbox}")
        else:
            pieces.append(m.group(0))
        last=m.end()
    pieces.append(value[last:])
    return "".join(pieces)


def recognize_formula_cached(image, bbox, formula_recognizer, cache=None, padding=2):
    """OCR formula once, with a targeted multi-view retry for hard crops."""
    key = tuple(int(v) for v in bbox)
    if cache is not None and key in cache:
        return cache[key]

    latex = formula_recognizer.recognize_crop(
        image=image,
        bbox=list(key),
        padding=padding,
    )
    latex = normalize_formula_latex(latex) if latex else ""

    h = max(1, key[3] - key[1])
    w = max(1, key[2] - key[0])
    small_superscript_candidate = h <= 46 and w >= 70 and bool(re.search(r"\^|\{[0-9]+\}", latex))
    needs_retry = (not formula_latex_is_plausible(latex)) or _formula_output_suspicious(latex) or small_superscript_candidate

    if needs_retry and hasattr(formula_recognizer, "recognize_crop_variants"):
        try:
            raw_candidates = formula_recognizer.recognize_crop_variants(
                image=image, bbox=list(key), padding=padding
            )
        except Exception as exc:
            raw_candidates = []
            print(f"  [FORMULA RETRY ERROR] bbox={list(key)} -> {exc}")

        candidates = []
        for value in [latex, *raw_candidates]:
            normalized = normalize_formula_latex(value) if value else ""
            if normalized and normalized not in candidates:
                candidates.append(normalized)

        plausible = [v for v in candidates if formula_latex_is_plausible(v)]
        if plausible:
            # Exact majority is the safest way to resolve x^2/x^4 ambiguity.
            counts = {v: 0 for v in plausible}
            for value in [normalize_formula_latex(v) if v else "" for v in [latex, *raw_candidates]]:
                if value in counts:
                    counts[value] += 1
            winner = max(plausible, key=lambda v: counts.get(v, 0))
            if counts.get(winner, 0) >= 2:
                latex = winner
            elif not formula_latex_is_plausible(latex) or _formula_output_suspicious(latex):
                clean = [v for v in plausible if not _formula_output_suspicious(v)]
                latex = clean[0] if clean else plausible[0]
            if len(candidates) > 1:
                print(f"  [FORMULA MULTIVIEW] bbox={list(key)} -> {candidates} | chosen={latex!r}")

    # V12: for short one-line formulas, verify numeric superscripts on isolated
    # base+script crops. A replacement requires 2-of-3 local FormulaNet views,
    # so this cannot change an exponent from a single noisy retry.
    if small_superscript_candidate and formula_latex_is_plausible(latex):
        latex = _verify_numeric_superscripts_locally(
            image=image, bbox=list(key), latex=latex, formula_recognizer=formula_recognizer
        )

    if cache is not None:
        cache[key] = latex
    return latex

def build_text_ocr_image(image, formula_boxes, pad_ratio=0.02, min_pad=1, max_pad=3):
    """
    Tạo ảnh CHỈ dành cho VietOCR.

    Tất cả vùng formula được tô trắng trước khi gọi VietOCR.
    FormulaRecognizer KHÔNG dùng ảnh này mà vẫn đọc trên ảnh gốc.

    Padding động giúp xóa cả nét công thức bị detector cắt sát bbox
    (superscript, subscript, dấu căn, fraction bar...).
    """
    masked = image.copy()
    h, w = image.shape[:2]

    for fb in formula_boxes or []:
        x1, y1, x2, y2 = map(int, fb)
        fh = max(1, y2 - y1)

        pad = int(round(fh * pad_ratio))
        pad = max(min_pad, min(max_pad, pad))

        bx1 = max(0, x1 - pad)
        by1 = max(0, y1 - pad)
        bx2 = min(w, x2 + pad)
        by2 = min(h, y2 + pad)

        # White-out tuyệt đối để VietOCR không còn nhìn thấy formula.
        cv2.rectangle(masked, (bx1, by1), (bx2, by2), (255, 255, 255), -1)

    return masked



def tight_ink_bbox(image, bbox, *, pad_ratio=0.08, min_component_area=2):
    """Return the tight ink bbox inside ``bbox`` in page coordinates.

    Used only as a geometry hint. If no reliable ink exists, the original bbox
    is returned so routing never loses content.
    """
    if image is None:
        return [int(v) for v in bbox]
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return [x1, y1, x2, y2]

    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros_like(mask)
    for i in range(1, n):
        cx, cy, cw, ch, area = stats[i]
        if area < min_component_area or ch < 2:
            continue
        # Reject long border remnants.
        if cw >= mask.shape[1] * 0.75 and ch <= 2:
            continue
        if ch >= mask.shape[0] * 0.80 and cw <= 2:
            continue
        keep[labels == i] = 255

    ys, xs = np.where(keep > 0)
    if len(xs) == 0:
        return [x1, y1, x2, y2]

    tx1, tx2 = int(xs.min()), int(xs.max()) + 1
    ty1, ty2 = int(ys.min()), int(ys.max()) + 1
    content_h = max(1, ty2 - ty1)
    pad = max(2, min(6, int(round(content_h * pad_ratio))))
    return [
        max(x1, x1 + tx1 - pad),
        max(y1, y1 + ty1 - pad),
        min(x2, x1 + tx2 + pad),
        min(y2, y1 + ty2 + pad),
    ]


def gap_has_text_like_ink(image, bbox, line_height):
    """True only when a formula-gap looks like real text, not operators/noise."""
    st = text_fragment_stats(image, bbox)
    if st["width"] <= 0 or st["height"] <= 0:
        return False
    if st["ink_ratio"] < 0.004:
        return False

    # V12: measure against the connector's own glyph height. A fraction makes
    # the parent line very tall, which previously caused the real word ``và``
    # between two equations to be treated as an operator-sized gap and merged
    # into one FormulaNet crop.
    ref_h = _fragment_reference_height(st, line_height)
    if st["components"] >= 3 and st["tight_width"] >= ref_h * 0.58:
        return True
    if st["components"] >= 2 and st["tight_width"] >= ref_h * 0.95:
        return True
    return False


def merge_formula_boxes_for_line(image, line_bbox, formula_boxes):
    """Cluster fragments that visually belong to the same inline expression.

    PP-DocLayout can detect ``9x^2 - 12x + 4 = 0`` as several neighbouring
    formula boxes. OCR'ing the tiny gaps between them is the main source of
    hallucinated prefixes such as ``1978``/``1933``. V8 merges such boxes unless
    the gap actually contains word-like text.
    """
    boxes = sorted(([int(v) for v in b] for b in (formula_boxes or [])), key=lambda b: (b[0], b[1]))
    if len(boxes) <= 1:
        return boxes

    lx1, ly1, lx2, ly2 = map(int, line_bbox)
    line_h = max(1, ly2 - ly1)
    merged = [boxes[0]]

    for b in boxes[1:]:
        p = merged[-1]
        v_inter = max(0, min(p[3], b[3]) - max(p[1], b[1]))
        min_h = max(1, min(p[3] - p[1], b[3] - b[1]))
        v_ratio = v_inter / min_h
        center_dy = abs(((p[1] + p[3]) / 2.0) - ((b[1] + b[3]) / 2.0))
        gap = max(0, b[0] - p[2])
        near_same_row = v_ratio >= 0.22 or center_dy <= line_h * 0.55

        should_merge = False
        if near_same_row:
            if gap <= max(4, int(round(line_h * 0.28))):
                should_merge = True
            elif gap <= max(8, int(round(line_h * 0.75))):
                gap_box = [p[2], ly1, b[0], ly2]
                should_merge = not gap_has_text_like_ink(image, gap_box, line_h)

        if should_merge:
            merged[-1] = [min(p[0], b[0]), min(p[1], b[1]), max(p[2], b[2]), max(p[3], b[3])]
        else:
            merged.append(b)
    return merged


def formula_box_has_script_geometry(image, bbox, line_bbox) -> bool:
    """Allow small x_1/x_2/a^2 style detector boxes to stay on the math route.

    V10 sent all small formula detections back to VietOCR. That avoids excessive
    fragmentation, but it also makes real subscripts become ``xị``/``x2``.
    We only opt a tiny box back in when its connected components have a clear
    main-glyph + smaller raised/lowered script relationship.
    """
    x1, y1, x2, y2 = map(int, bbox)
    lx1, ly1, lx2, ly2 = map(int, line_bbox)
    lh = max(1, ly2 - ly1)
    if x2 <= x1 or y2 <= y1 or (x2 - x1) > lh * 2.2:
        return False
    h, w = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, centroids = cv2.connectedComponentsWithStats(mask, 8)
    comps = []
    for i in range(1, n):
        cx, cy, cw, ch, area = stats[i]
        if area < 3 or ch < 3 or cw < 1:
            continue
        comps.append((cx, cy, cw, ch, area, centroids[i]))
    if not (2 <= len(comps) <= 7):
        return False
    main = max(comps, key=lambda c: c[4])
    mx, my, mw, mh, ma, mc = main
    if mh < max(6, int(round(mask.shape[0] * 0.35))):
        return False
    for comp in comps:
        if comp is main:
            continue
        cx, cy, cw, ch, area, cc = comp
        if area > ma * 0.82:
            continue
        # Script is normally to the right of the main symbol and noticeably
        # above/below its vertical centre.
        rightish = cc[0] >= mc[0] + mw * 0.12
        shifted = abs(cc[1] - mc[1]) >= max(2.0, mh * 0.16)
        smallish = ch <= mh * 1.05
        if rightish and shifted and smallish:
            return True
    return False


def refine_formula_candidate_by_structure(image, line_bbox, bbox) -> list[list[int]]:
    """Trim/split an oversized formula detection using tall math structure.

    The detector can return one bbox for ``formula + và + formula`` or for a
    tall expression followed by prose such as ``với x >= 0 ...``. Fractions and
    radicals create a tall vertical ink envelope; normal prose does not. V11
    partitions the candidate only at *real wide whitespace runs* and keeps the
    partitions that contain tall-math evidence. This avoids recursive expansion
    through every word in the trailing prose.
    """
    b = [int(v) for v in bbox]
    x1, y1, x2, y2 = b
    lx1, ly1, lx2, ly2 = map(int, line_bbox)
    line_h = max(1, ly2 - ly1)
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    if bw < line_h * 3.0 or bh < line_h * 0.90:
        return [b]

    H, W = image.shape[:2]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return [b]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8), iterations=1)

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    glyph_heights = []
    for i in range(1, n):
        cx, cy, cw, ch, area = stats[i]
        if area < 4 or ch < 2 or cw < 1:
            continue
        if cw >= mask.shape[1] * 0.72 and ch <= 3:
            continue
        if cw <= max(3, ch * 4) and ch <= mask.shape[0] * 0.78:
            glyph_heights.append(ch)
    if not glyph_heights:
        return [b]
    base_h = float(np.median(glyph_heights))
    if base_h < 4:
        return [b]

    ink = mask > 0
    spans = np.zeros(mask.shape[1], dtype=np.float32)
    col_ink = np.sum(ink, axis=0).astype(np.float32)
    for x in range(mask.shape[1]):
        ys = np.flatnonzero(ink[:, x])
        if ys.size:
            spans[x] = float(ys[-1] - ys[0] + 1)

    tall_threshold = max(base_h * 1.55, mask.shape[0] * 0.43)
    tall = spans >= tall_threshold
    if not np.any(tall):
        return [b]

    # Find genuine word/phrase gaps. Width threshold is intentionally larger
    # than an ordinary inter-character gap, so operators and factors stay in
    # the same formula island.
    low = col_ink <= max(1.0, mask.shape[0] * 0.018)
    min_gap = max(8, int(round(base_h * 0.55)))
    gap_runs = []
    st = None
    for x, on in enumerate(low):
        if on and st is None:
            st = x
        elif not on and st is not None:
            if x - st >= min_gap:
                gap_runs.append([st, x])
            st = None
    if st is not None and len(low) - st >= min_gap:
        gap_runs.append([st, len(low)])

    # Ignore outer whitespace; only internal gaps partition the candidate.
    cuts = [int(round((a + z) / 2.0)) for a, z in gap_runs if a > 2 and z < mask.shape[1] - 2]
    if not cuts:
        return [b]

    bounds = [0, *sorted(set(cuts)), mask.shape[1]]
    groups = []
    for a, z in zip(bounds[:-1], bounds[1:]):
        if z - a < max(8, int(round(base_h * 0.8))):
            continue
        local_tall = tall[a:z]
        # Small dilation lets the formula island own nearby y=/A=/parentheses.
        if not np.any(local_tall):
            continue
        sub = mask[:, a:z]
        ys, xs = np.where(sub > 0)
        if len(xs) == 0:
            continue
        gx1 = a + int(xs.min())
        gx2 = a + int(xs.max()) + 1
        gy1 = int(ys.min())
        gy2 = int(ys.max()) + 1
        pad_x = max(2, int(round(base_h * 0.20)))
        pad_y = max(2, int(round(base_h * 0.16)))
        groups.append([
            max(b[0], x1 + gx1 - pad_x),
            max(b[1], y1 + gy1 - pad_y),
            min(b[2], x1 + gx2 + pad_x),
            min(b[3], y1 + gy2 + pad_y),
        ])

    if not groups:
        return [b]

    # Merge formula islands separated only by a modest operator-sized gap. Do
    # not merge across a real word connector like "và".
    merged = [groups[0]]
    for g in groups[1:]:
        p = merged[-1]
        gap = g[0] - p[2]
        if gap <= max(4, int(round(base_h * 0.38))):
            p[0] = min(p[0], g[0]); p[1] = min(p[1], g[1])
            p[2] = max(p[2], g[2]); p[3] = max(p[3], g[3])
        else:
            merged.append(g)

    coverage = sum(max(0, g[2] - g[0]) for g in merged) / max(1.0, float(bw))
    if len(merged) >= 2 or coverage <= 0.88:
        print(f"  [FORMULA REFINE] {b} -> {merged}")
        return merged
    return [b]


def formulas_in_line(line_bbox, formula_boxes, cell_bbox=None, min_vertical_overlap=0.18):
    """
    Lấy formula thuộc dòng hiện tại theo hướng ưu tiên RECALL.

    Điểm khác bản cũ:
    - Không yêu cầu overlap dọc quá cao (0.45 rất dễ bỏ sót fraction/superscript).
    - Chấp nhận formula nếu tâm Y nằm gần dòng.
    - Không clamp chiều cao formula vào line, vì như vậy dễ cắt mất tử/mẫu,
      số mũ, chỉ số dưới hoặc dấu căn.
    """
    lx1, ly1, lx2, ly2 = map(int, line_bbox)
    line_h = max(1, ly2 - ly1)
    result = []

    for fb in formula_boxes or []:
        fx1, fy1, fx2, fy2 = map(int, fb)
        fw = max(1, fx2 - fx1)
        fh = max(1, fy2 - fy1)
        fcx = (fx1 + fx2) / 2.0
        fcy = (fy1 + fy2) / 2.0

        if cell_bbox is not None:
            cx1, cy1, cx2, cy2 = map(int, cell_bbox)
            # Formula phải có tâm nằm trong cell hiện tại.
            if not (cx1 <= fcx <= cx2 and cy1 <= fcy <= cy2):
                continue

        # Phải liên quan theo chiều ngang với line.
        horizontal_inter = max(0, min(lx2, fx2) - max(lx1, fx1))
        center_x_near = (lx1 - 4 <= fcx <= lx2 + 4)
        if horizontal_inter <= 0 and not center_x_near:
            continue

        vertical_inter = max(0, min(ly2, fy2) - max(ly1, fy1))
        overlap_formula = vertical_inter / fh
        overlap_line = vertical_inter / line_h

        # Fraction / radical có thể cao hơn line rất nhiều, nên center-near là quan trọng.
        center_y_near = (
            ly1 - 0.35 * line_h
            <= fcy
            <= ly2 + 0.35 * line_h
        )

        if not (
            center_y_near
            or overlap_formula >= min_vertical_overlap
            or overlap_line >= 0.22
        ):
            continue

        # Chỉ clamp theo cell nếu có; KHÔNG clamp theo line theo chiều dọc.
        x1, y1, x2, y2 = fx1, fy1, fx2, fy2
        if cell_bbox is not None:
            cx1, cy1, cx2, cy2 = map(int, cell_bbox)
            x1, y1 = max(x1, cx1), max(y1, cy1)
            x2, y2 = min(x2, cx2), min(y2, cy2)

        if x2 > x1 and y2 > y1:
            result.append([x1, y1, x2, y2])

    result.sort(key=lambda b: (b[0], b[1]))

    # Chỉ gộp các bbox formula thực sự chạm/chồng nhau.
    merged = []
    for b in result:
        if not merged:
            merged.append(b)
            continue

        p = merged[-1]
        h_inter = max(0, min(p[3], b[3]) - max(p[1], b[1]))
        min_h = max(1, min(p[3] - p[1], b[3] - b[1]))
        v_ratio = h_inter / min_h

        if b[0] <= p[2] + 2 and v_ratio > 0.35:
            merged[-1] = [
                min(p[0], b[0]),
                min(p[1], b[1]),
                max(p[2], b[2]),
                max(p[3], b[3]),
            ]
        else:
            merged.append(b)

    return merged



def assign_formula_boxes_to_lines(lines, formula_boxes, region_bbox=None, text_image=None):
    """Assign every formula to at most one physical OCR line.

    V5 routing rules:
    - ownership is decided once here; ``read_mixed_line`` no longer re-runs a
      second, slightly different geometry filter;
    - tall fractions/systems are allowed when a line centre lies inside their
      vertical span;
    - a formula can never be duplicated into two neighbouring lines.
    """
    normalized_lines = [[int(v) for v in line] for line in (lines or [])]
    groups = [[] for _ in normalized_lines]
    unassigned = []

    for fb in formula_boxes or []:
        fb = [int(v) for v in fb]
        if region_bbox is not None and not bbox_center_inside(fb, region_bbox):
            continue

        fx1, fy1, fx2, fy2 = fb
        fw = max(1.0, fx2 - fx1)
        fh = max(1.0, fy2 - fy1)
        fcx = (fx1 + fx2) / 2.0
        fcy = (fy1 + fy2) / 2.0

        best_index = None
        best_score = float("inf")

        for i, line in enumerate(normalized_lines):
            lx1, ly1, lx2, ly2 = line
            lw = max(1.0, lx2 - lx1)
            lh = max(1.0, ly2 - ly1)
            lcy = (ly1 + ly2) / 2.0
            ink_box = tight_ink_bbox(text_image, line) if text_image is not None else line
            ix1, iy1, ix2, iy2 = map(float, ink_box)

            horizontal_inter = max(0.0, min(lx2, fx2) - max(lx1, fx1))
            overlap_x_formula = horizontal_inter / fw
            center_x_near = (lx1 - 0.18 * max(lh, fw)) <= fcx <= (lx2 + 0.18 * max(lh, fw))
            if horizontal_inter <= 0 and not center_x_near:
                continue

            vertical_inter = max(0.0, min(ly2, fy2) - max(ly1, fy1))
            overlap_formula = vertical_inter / fh
            overlap_line = vertical_inter / lh

            # Crucial for a brace/array that is taller than the text line.
            line_center_inside_formula = (fy1 - 0.20 * lh) <= lcy <= (fy2 + 0.20 * lh)
            formula_center_near_line = abs(fcy - lcy) <= max(0.95 * lh, 0.42 * fh)

            if not (
                line_center_inside_formula
                or formula_center_near_line
                or overlap_formula >= 0.14
                or overlap_line >= 0.18
            ):
                continue

            # Normalize by a denominator that grows for tall formulas so a
            # two-row system can still attach to the text immediately before it.
            y_scale = max(lh, min(fh * 0.60, lh * 1.8))
            center_distance = abs(fcy - lcy) / max(1.0, y_scale)

            score = center_distance
            score -= 0.42 * min(1.0, overlap_line)
            score -= 0.20 * min(1.0, overlap_formula)
            score -= 0.08 * min(1.0, overlap_x_formula)
            if line_center_inside_formula:
                score -= 0.24

            # Inline expressions are usually immediately to the right of text.
            # Reward the line whose actual text ink ends closest to the formula.
            if text_image is not None:
                if fx1 >= ix2 - 2:
                    inline_gap = max(0.0, fx1 - ix2) / max(1.0, lh)
                    score -= 0.26 / (1.0 + inline_gap)
                elif fx2 <= ix1 + 2:
                    inline_gap = max(0.0, ix1 - fx2) / max(1.0, lh)
                    score -= 0.08 / (1.0 + inline_gap)

            if score < best_score:
                best_score = score
                best_index = i

        if best_index is None:
            unassigned.append(fb)
        else:
            groups[best_index].append(fb)

    # V11: do NOT union formula boxes at the ownership stage. A tiny false
    # formula detection on a connector word (e.g. "và") can otherwise bridge
    # two correct formula detections into one huge crop before the small box has
    # a chance to be rejected. read_mixed_line() performs the safe merge later,
    # after tiny/text-like candidates have been filtered.
    for i, group in enumerate(groups):
        groups[i] = sorted(group, key=lambda b: (b[0], b[1]))

    unassigned.sort(key=lambda b: (b[1], b[0]))
    return groups, unassigned


def read_mixed_line(
    image,
    line_bbox,
    ocr_reader,
    formula_recognizer,
    formula_boxes,
    cell_bbox=None,
    text_ocr_image=None,
    formula_cache=None,
):
    """Read one physical line as ordered TEXT + FORMULA segments.

    V9 deliberately avoids the old global formula mask. A layout detector is
    allowed to be imperfect: formula candidates are validated first, and any
    candidate rejected by FormulaNet is simply returned to normal text OCR.
    This preserves words/numbers instead of turning them into blank holes.
    """
    line = [int(v) for v in line_bbox]
    lx1, ly1, lx2, ly2 = line
    line_h = max(1, ly2 - ly1)

    candidates = []
    rejected_formula_boxes = []
    for fb in formula_boxes or []:
        b = [int(v) for v in fb]
        if cell_bbox is not None:
            cx1, cy1, cx2, cy2 = map(int, cell_bbox)
            fcx = (b[0] + b[2]) / 2.0
            fcy = (b[1] + b[3]) / 2.0
            if not (cx1 <= fcx <= cx2 and cy1 <= fcy <= cy2):
                continue
            b = [max(cx1, b[0]), max(cy1, b[1]), min(cx2, b[2]), min(cy2, b[3])]
        if b[2] > b[0] and b[3] > b[1]:
            if formula_box_is_substantial(b, line) or formula_box_has_script_geometry(image, b, line):
                candidates.append(b)
            else:
                rejected_formula_boxes.append(list(b))

    candidates.sort(key=lambda b: (b[0], b[1]))
    # Keep source-X tight so punctuation immediately before an equation does
    # not get swallowed by FormulaNet. Superscripts/fractions need a little more
    # Y room; FormulaRecognizer itself adds synthetic white padding afterwards.
    formula_pad_y = max(2, min(5, int(round(line_h * 0.09))))

    # V12: trust a candidate as-is when FormulaNet already recognizes the whole
    # crop cleanly. Structural refinement is only a rescue path for oversized
    # detections that contain prose (e.g. formula + "và" + formula, or a long
    # condition tail). This prevents refinement from trimming a meaningful
    # leading ``x=`` from expressions such as ``x=1-sqrt(3)``.
    refined_candidates = []
    for candidate in candidates:
        probe_box = expand_bbox(candidate, image.shape, pad_x=0, pad_y=formula_pad_y)
        if cell_bbox is not None:
            cx1, cy1, cx2, cy2 = map(int, cell_bbox)
            probe_box = [
                max(cx1, probe_box[0]), max(cy1, probe_box[1]),
                min(cx2, probe_box[2]), min(cy2, probe_box[3]),
            ]
        probe_latex = recognize_formula_cached(
            image=image,
            bbox=probe_box,
            formula_recognizer=formula_recognizer,
            cache=formula_cache,
            padding=0,
        )
        if formula_latex_is_plausible(probe_latex) and not _formula_output_suspicious(probe_latex):
            refined_candidates.append(candidate)
            print(f"  [FORMULA KEEP WHOLE] bbox={candidate} latex={probe_latex!r}")
        else:
            refined_candidates.extend(refine_formula_candidate_by_structure(image, line, candidate))
    candidates = merge_formula_boxes_for_line(image, line, refined_candidates)

    # Validate formula candidates BEFORE cutting the text line. False formula
    # detections are intentionally ignored so VietOCR sees the original pixels.
    active = []
    for fb in candidates:
        formula_box = expand_bbox(
            fb,
            image.shape,
            pad_x=0,
            pad_y=formula_pad_y,
        )
        if cell_bbox is not None:
            cx1, cy1, cx2, cy2 = map(int, cell_bbox)
            formula_box = [
                max(cx1, formula_box[0]),
                max(cy1, formula_box[1]),
                min(cx2, formula_box[2]),
                min(cy2, formula_box[3]),
            ]
        latex = recognize_formula_cached(
            image=image,
            bbox=formula_box,
            formula_recognizer=formula_recognizer,
            cache=formula_cache,
            padding=0,
        )
        if not formula_latex_is_plausible(latex):
            if latex:
                print(f"  [FORMULA->TEXT FALLBACK] bbox={formula_box} latex={latex!r}")
            rejected_formula_boxes.append(list(fb))
            continue
        active.append((fb, formula_box, latex))

    # V25: weak numeric notation embedded in prose belongs to the full text
    # crop, not a standalone Equation. Reject only with contextual geometry
    # and syntax evidence. Do not remove pixels or guess a numeric value.
    from src.core.structural_safety import inline_measurement_like
    safe_active, weak_active = [], []
    verified_full_line = None
    for fb, formula_box, latex in active:
        if inline_measurement_like(latex, fb, line):
            weak_active.append((fb, formula_box, latex))
        else:
            safe_active.append((fb, formula_box, latex))
    if weak_active and safe_active:
        # In a line with independently validated algebra, retain weak
        # neighbouring expressions rather than fragmenting a larger equation.
        safe_active = active
        weak_active = []
    if weak_active and not safe_active:
        # Preserve the old mixed output if whole-line OCR fails or produces
        # implausibly little text. Never leave the removed crop empty.
        candidate_text = ocr_reader.read_line(image, line) or ""
        prose_words = [word for word in candidate_text.split()
                       if sum(ch.isalpha() for ch in word) >= 3]
        if len(prose_words) >= 2 and any(sum(ch.isalpha() for ch in word) >= 4 for word in prose_words):
            verified_full_line = candidate_text
        else:
            safe_active = active
            weak_active = []
    for fb, formula_box, latex in weak_active:
        rejected_formula_boxes.append(list(fb))
        print(f"  [V25 FORMULA->TEXT] bbox={fb} latex={latex!r}")
    active = safe_active

    # No trustworthy formula: OCR the untouched physical line once. This is the
    # key anti-regression path for ordinary text and tiny inline symbols.
    if not active:
        if not has_ink(image, line):
            return {
                "coordinate": line, "text": "", "segments": [],
                "rejected_formula_boxes": rejected_formula_boxes,
            }
        text = verified_full_line if verified_full_line is not None else ocr_reader.read_line(image, line)
        text = text.strip() if text else ""
        return {
            "coordinate": line,
            "text": text,
            "segments": ([{
                "type": "text",
                "coordinate": line,
                "text": text,
            }] if text else []),
            "rejected_formula_boxes": rejected_formula_boxes,
        }

    segments = []
    cursor_x = lx1
    # Only a tiny safety gap is needed because fragment crop boundaries already
    # stop before/after the formula. The old 12%-of-height exclusion deleted
    # punctuation and list numbers next to equations.
    exclusion_pad = max(1, min(3, int(round(line_h * 0.025))))

    def append_text_piece(text_box, *, boundary="both"):
        if text_box[2] <= text_box[0]:
            return
        # Tighten only against visible ink, then OCR with SYNTHETIC whitespace.
        # Never expand into the neighbouring source formula: that was the cause
        # of both clipped punctuation and Transformer continuation hallucination.
        tightened = tight_ink_bbox(image, text_box, pad_ratio=0.10)
        if tightened[2] <= tightened[0] or tightened[3] <= tightened[1]:
            return
        if not should_ocr_text_fragment(image, tightened, line_h, min_ink_ratio=0.0025):
            return
        if hasattr(ocr_reader, "read_fragment"):
            text = ocr_reader.read_fragment(image, tightened, boundary=boundary)
        else:
            text = ocr_reader.read_line(image, tightened)
        text = text.strip() if text else ""
        if not plausible_fragment_text(text, tightened, line_h, image=image):
            if text:
                print(f"  [DROP OCR FRAGMENT] bbox={tightened} -> {text!r}")
            return
        segments.append({
            "type": "text",
            "coordinate": list(tightened),
            "text": text,
        })

    for raw_fb, formula_box, latex in active:
        fx1, fy1, fx2, fy2 = map(int, raw_fb)
        forbidden_x1 = max(lx1, fx1 - exclusion_pad)
        forbidden_x2 = min(lx2, fx2 + exclusion_pad)

        if forbidden_x1 > cursor_x:
            append_text_piece(
                [cursor_x, ly1, forbidden_x1, ly2],
                boundary=("right" if cursor_x == lx1 else "both"),
            )

        segments.append({
            "type": "formula",
            "coordinate": formula_box,
            "latex": latex,
        })
        cursor_x = max(cursor_x, forbidden_x2)

    if lx2 > cursor_x:
        append_text_piece([cursor_x, ly1, lx2, ly2], boundary="left")

    parts = []
    for seg in segments:
        if seg["type"] == "text":
            value = seg.get("text", "")
            if value:
                parts.append(value)
        else:
            latex = seg.get("latex", "")
            if latex:
                parts.append(f"\\({latex}\\)")

    return {
        "coordinate": line,
        "text": " ".join(parts).strip(),
        "segments": segments,
        "rejected_formula_boxes": rejected_formula_boxes,
    }



def read_cell(
    image,
    bbox,
    splitter,
    ocr_reader,
    formula_recognizer,
    formula_boxes=None,
    text_ocr_image=None,
    formula_cache=None,
):
    """OCR cell theo từng dòng, mỗi dòng có thể xen kẽ text + formula."""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = map(int, bbox)
    x1, x2 = max(0, x1), min(w, x2)
    y1, y2 = max(0, y1), min(h, y2)
    cell_bbox = [x1, y1, x2, y2]

    if x2 <= x1 or y2 <= y1:
        return {"text": "", "lines": []}
    sparse_bbox = None
    if not has_ink(image, cell_bbox):
        sparse_bbox = sparse_cell_crop(image, cell_bbox)
        if sparse_bbox is None:
            return {"text": "", "lines": []}
        print(f"  [SPARSE CELL OCR] cell={cell_bbox} crop={sparse_bbox}")

    # Bordered table: analyzer đã pad 3 px, nhưng ảnh chụp có border dày/xiên.
    # Thu thêm 4 px giúp splitter/VietOCR không hallucinate từ đường kẻ.
    ocr_bbox = inset_bbox(cell_bbox, image.shape, pad=4)
    if not has_ink(image, ocr_bbox, threshold=0.004):
        ocr_bbox = cell_bbox

    # Tách dòng trên ảnh dành cho text để fraction/superscript không tạo line giả.
    # V9: never split a table cell on the globally masked image.
    split_image = image
    # The sparse rescue identified one coherent ink band. Avoid splitting
    # tiny unit/symbol/diacritics again before the ordinary mixed OCR router.
    lines = [sparse_bbox] if sparse_bbox is not None else (splitter.split_block(split_image, ocr_bbox) or [ocr_bbox])
    if sparse_bbox is not None:
        ocr_bbox = sparse_bbox
    cell_repairs = []
    # V22: join a narrow run only when its source strokes cross the cut.
    # Formula cells and V21 sparse cells keep their previous routing.
    if (sparse_bbox is None and len(lines) == 2 and ENABLE_LINE_INTEGRITY
            and not any(overlap_ratio(cell_bbox, fb) > 0 for fb in (formula_boxes or []))):
        try:
            lines, cell_repairs = repair_cell_splits(image, lines, ocr_bbox)
        except Exception as exc:
            print(f"  [V22 GEOMETRY FALLBACK] cell={cell_bbox}: {type(exc).__name__}: {exc}")
        for evt in cell_repairs:
            print(f"  [V22 CELL GLYPH] {evt['inputs']} -> {evt['output']}")
    lines = [
        [int(v) for v in line]
        for line in lines
        if has_ink(split_image, line, threshold=0.003)
    ] or [ocr_bbox]
    formula_groups, unassigned_formulas = assign_formula_boxes_to_lines(
        lines,
        formula_boxes,
        region_bbox=cell_bbox,
        text_image=split_image,
    )
    line_results = []

    # AI token economy: gom các dòng thuần text trong cùng cell thành batch.
    # Dòng chứa formula vẫn đi read_mixed_line như cũ để giữ đúng segment order.
    prefetched_plain: dict[int, str] = {}
    ai_enabled = bool(getattr(getattr(ocr_reader, "ai_config", None), "enabled", False))
    if ai_enabled and hasattr(ocr_reader, "read_lines"):
        plain_indices = [
            i for i, group in enumerate(formula_groups)
            if not group and has_ink(split_image, lines[i], threshold=0.003)
        ]
        if plain_indices:
            values = ocr_reader.read_lines(split_image, [lines[i] for i in plain_indices])
            prefetched_plain = {i: (v.strip() if v else "") for i, v in zip(plain_indices, values)}

    for line_index, (line, line_formula_boxes) in enumerate(zip(lines, formula_groups)):
        if line_index in prefetched_plain:
            text = prefetched_plain[line_index]
            result = {
                "coordinate": line,
                "text": text,
                "segments": ([{
                    "type": "text",
                    "coordinate": line,
                    "text": text,
                }] if text else []),
            }
        else:
            result = read_mixed_line(
                image=image,
                line_bbox=line,
                ocr_reader=ocr_reader,
                formula_recognizer=formula_recognizer,
                formula_boxes=line_formula_boxes,
                cell_bbox=cell_bbox,
                text_ocr_image=image,
                formula_cache=formula_cache,
            )
        if result["text"] or result["segments"]:
            line_results.append(result)
        elif cell_repairs and not line_formula_boxes:
            # If the full glyph crop returns nothing, retain the V21 path.
            for original in cell_repairs[0]["inputs"]:
                fallback = read_mixed_line(
                    image=image, line_bbox=original, ocr_reader=ocr_reader,
                    formula_recognizer=formula_recognizer, formula_boxes=[],
                    cell_bbox=cell_bbox, text_ocr_image=image, formula_cache=formula_cache)
                if fallback["text"] or fallback["segments"]:
                    line_results.append(fallback)
            cell_repairs[0]["fallback_used"] = True

    # Formula-only line có thể biến mất khỏi TextLineSplitter vì ảnh split đã mask formula.
    # Bảo đảm mọi formula có tâm trong cell đều xuất hiện ít nhất một lần.
    captured = [
        seg.get("coordinate")
        for line_result in line_results
        for seg in line_result.get("segments", [])
        if seg.get("type") == "formula" and seg.get("coordinate")
    ]

    for fb in unassigned_formulas:
        if any(same_formula_region(fb, cb) for cb in captured):
            continue

        formula_box = expand_bbox(fb, image.shape, pad_x=2, pad_y=2)
        latex = recognize_formula_cached(
            image=image,
            bbox=formula_box,
            formula_recognizer=formula_recognizer,
            cache=formula_cache,
            padding=2,
        )
        if not formula_latex_is_plausible(latex):
            if latex:
                print(f"  [DROP INVALID CELL FORMULA] bbox={formula_box} latex={latex!r}")
            continue

        line_results.append({
            "coordinate": list(fb),
            "text": f"\\({latex}\\)",
            "segments": [{
                "type": "formula",
                "coordinate": formula_box,
                "latex": latex,
            }],
        })
        captured.append(formula_box)

    line_results.sort(key=lambda item: (item["coordinate"][1], item["coordinate"][0]))

    return {
        "text": "\n".join(line["text"] for line in line_results if line["text"]),
        "lines": line_results,
        **({"line_integrity": cell_repairs} if cell_repairs else {}),
    }


def process_table(
    image,
    bbox,
    analyzer,
    splitter,
    ocr_reader,
    formula_recognizer,
    text_boxes=None,
    formula_boxes=None,
    text_ocr_image=None,
    formula_cache=None,
):
    table_bounds = valid_bbox(bbox, image.shape[1], image.shape[0])
    if table_bounds is None:
        raise ValueError(f"Table bbox không hợp lệ: {bbox}")
    tx1, ty1, tx2, ty2 = table_bounds
    table_img = image[ty1:ty2, tx1:tx2].copy()
    if table_img.size == 0:
        raise ValueError("Table bbox rỗng")

    local_boxes = []
    for b in text_boxes or []:
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        if tx1 <= cx <= tx2 and ty1 <= cy <= ty2:
            local_boxes.append((b[0]-tx1, b[1]-ty1, b[2]-tx1, b[3]-ty1))

    result = analyzer.analyze(table_img, text_boxes=local_boxes or None)
    cells = []

    for cell in result["cells"]:
        local = valid_bbox(cell.bbox, table_img.shape[1], table_img.shape[0])
        if local is None:
            raise ValueError(f"Invalid table cell r{cell.row} c{cell.col}: {cell.bbox}")
        x1, y1, x2, y2 = local
        gb = [tx1+x1, ty1+y1, tx1+x2, ty1+y2]
        cell_content = read_cell(
            image=image,
            bbox=gb,
            splitter=splitter,
            ocr_reader=ocr_reader,
            formula_recognizer=formula_recognizer,
            formula_boxes=formula_boxes,
            text_ocr_image=text_ocr_image,
            formula_cache=formula_cache,
        )
        cells.append({
            "row": cell.row,
            "col": cell.col,
            "rowspan": cell.rowspan,
            "colspan": cell.colspan,
            "coordinate": gb,
            "text": cell_content["text"],
            "lines": cell_content["lines"],
            **({"line_integrity": cell_content["line_integrity"]} if cell_content.get("line_integrity") else {}),
        })

    return {
        "rows": result["rows"],
        "cols": result["cols"],
        "mode": result["mode"],
        "span_reliable": result["span_reliable"],
        "cells": cells,
    }


def print_mixed_result(result, prefix="MIXED", indent="  "):
    """In đầy đủ kết quả của một dòng, không cắt ngắn nội dung."""
    print(f"{indent}[{prefix}] bbox={result.get('coordinate')}")
    print(f"{indent}  FULL: {result.get('text', '')}")

    segments = result.get("segments", [])
    if not segments:
        print(f"{indent}  SEGMENTS: <none>")
        return

    for idx, seg in enumerate(segments, 1):
        stype = seg.get("type", "unknown")
        coord = seg.get("coordinate")
        if stype == "formula":
            value = seg.get("latex", "")
            print(f"{indent}  SEG {idx:02d} [FORMULA] bbox={coord} -> {value}")
        else:
            value = seg.get("text", "")
            print(f"{indent}  SEG {idx:02d} [TEXT]    bbox={coord} -> {value}")


def save_full_text_report(boxes, path):
    """Lưu toàn bộ OCR ra TXT để kiểm tra, không truncate."""
    lines = []
    for i, box in enumerate(boxes, 1):
        label = box.get("sub_label", box.get("label", "unknown"))
        lines.append(f"[{i:04d}] {label} bbox={box.get('coordinate')}")

        if box.get("segments"):
            lines.append(f"FULL: {box.get('text', '')}")
            for j, seg in enumerate(box["segments"], 1):
                if seg.get("type") == "formula":
                    lines.append(f"  SEG {j:02d} FORMULA bbox={seg.get('coordinate')} -> {seg.get('latex', '')}")
                else:
                    lines.append(f"  SEG {j:02d} TEXT    bbox={seg.get('coordinate')} -> {seg.get('text', '')}")

        table = box.get("table")
        if table:
            lines.append(f"TABLE {table['rows']}x{table['cols']} mode={table['mode']}")
            for cell in table.get("cells", []):
                lines.append(
                    f"  CELL r{cell['row']} c{cell['col']} "
                    f"rs={cell['rowspan']} cs={cell['colspan']} bbox={cell['coordinate']}"
                )
                lines.append(f"    FULL: {cell.get('text', '')}")
                for li, line in enumerate(cell.get("lines", []), 1):
                    lines.append(f"    LINE {li:02d} bbox={line.get('coordinate')} -> {line.get('text', '')}")
                    for sj, seg in enumerate(line.get("segments", []), 1):
                        if seg.get("type") == "formula":
                            lines.append(f"      SEG {sj:02d} FORMULA bbox={seg.get('coordinate')} -> {seg.get('latex', '')}")
                        else:
                            lines.append(f"      SEG {sj:02d} TEXT    bbox={seg.get('coordinate')} -> {seg.get('text', '')}")
        elif box.get("latex") is not None:
            lines.append(f"LATEX: {box.get('latex', '')}")
        elif not box.get("segments"):
            lines.append(f"TEXT: {box.get('text', '')}")

        lines.append("")

    Path(path).write_text("\n".join(lines), encoding="utf-8")


def print_table(table, index):
    print(f"\n  [TABLE {index}] {table['rows']}x{table['cols']} | {table['mode']}")
    for c in table["cells"]:
        print(f"    CELL r{c['row']} c{c['col']} rs={c['rowspan']} cs={c['colspan']} bbox={c['coordinate']}")
        print(f"      FULL: {c.get('text', '') or '<empty>'}")
        for li, line in enumerate(c.get("lines", []), 1):
            print_mixed_result(line, prefix=f"CELL r{c['row']}c{c['col']} LINE {li}", indent="      ")


def save_table_preview(image, table_bbox, table, path):
    """Ảnh bảng riêng: bên trái cell, bên phải OCR để dễ kiểm tra."""
    bounds = valid_bbox(table_bbox, image.shape[1], image.shape[0])
    if bounds is None:
        print(f"  [DEBUG WARNING] invalid table preview bbox: {table_bbox}")
        return
    tx1, ty1, tx2, ty2 = bounds
    crop = image[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return

    scale = 1.6
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    left = Image.fromarray(rgb).resize((int(crop.shape[1]*scale), int(crop.shape[0]*scale)))

    font = get_font(14)
    small = get_font(12)
    panel_w = 520
    line_h = 23
    canvas_h = max(left.height, 45 + len(table["cells"]) * line_h)
    canvas = Image.new("RGB", (left.width + panel_w, canvas_h), "white")
    canvas.paste(left, (0, 0))
    draw = ImageDraw.Draw(canvas)

    for c in table["cells"]:
        bounds = valid_bbox(c.get("coordinate"), image.shape[1], image.shape[0])
        if bounds is None:
            print(f"  [DEBUG WARNING] invalid preview cell bbox: {c.get('coordinate')}")
            continue
        x1, y1, x2, y2 = bounds
        box = [
            int((x1-tx1)*scale), int((y1-ty1)*scale),
            int((x2-tx1)*scale), int((y2-ty1)*scale),
        ]
        draw.rectangle(box, outline=(0, 120, 255), width=2)
        draw.text((box[0]+3, box[1]+2), f"r{c['row']}c{c['col']}", fill=(0, 90, 210), font=small)

    x = left.width + 15
    draw.text((x, 10), f"TABLE {table['rows']}x{table['cols']} - {table['mode']}", fill="black", font=font)
    y = 38
    for c in table["cells"]:
        text = c["text"].replace("\n", " / ") or "<empty>"
        info = f"r{c['row']} c{c['col']} [{c['rowspan']}x{c['colspan']}]  {text}"
        draw.text((x, y), info, fill="black", font=small)
        y += line_h

    canvas.save(path, quality=92)


def _bbox_nearly_equal(a, b, tolerance=3):
    if not a or not b:
        return False
    return all(abs(int(x) - int(y)) <= tolerance for x, y in zip(a[:4], b[:4]))


def draw_result(image, boxes, output_path):
    """
    Visualized V3:
    - Mỗi OCR line chỉ vẽ 1 outer bbox.
    - Nếu text segment trùng đúng outer line thì KHÔNG vẽ thêm segment box.
      Bản trước nhìn giống bbox overlap dù thực tế chỉ là line + segment.
    - Formula segment vẫn vẽ màu tím.
    """
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    font = get_font(13)

    for box in boxes:
        bbox = valid_bbox(box.get("coordinate"), image.shape[1], image.shape[0])
        if bbox is None:
            print(f"  [DEBUG WARNING] invalid outer bbox: {box.get('coordinate')}")
            continue

        x1, y1, x2, y2 = map(int, bbox)
        label = effective_label(box)

        if label == "doc_title":
            color = (220, 0, 0)
        elif label == "paragraph_title":
            color = (230, 120, 0)
        elif label in TEXT_LABELS:
            color = (0, 145, 0)
        elif label == "formula":
            color = (160, 0, 190)
        else:
            color = (80, 80, 220)

        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)

        display = box.get("text") or label
        display = str(display).replace("\n", " ")
        if len(display) > 80:
            display = display[:77] + "..."

        draw.text(
            (x1, max(0, y1 - 15)),
            display,
            fill=color,
            font=font,
        )

        for seg in box.get("segments", []):
            sb = valid_bbox(seg.get("coordinate"), image.shape[1], image.shape[0])
            if sb is None:
                print(f"  [DEBUG WARNING] invalid segment bbox: {seg.get('coordinate')}")
                continue

            stype = str(seg.get("type") or "").lower()

            # Không vẽ lại text segment nếu nó chính là outer line.
            if stype == "text" and _bbox_nearly_equal(sb, bbox):
                continue

            sx1, sy1, sx2, sy2 = map(int, sb)
            seg_color = (
                (160, 0, 200)
                if stype == "formula"
                else (0, 100, 210)
            )
            draw.rectangle(
                [sx1, sy1, sx2, sy2],
                outline=seg_color,
                width=1,
            )

        table = box.get("table")
        if table:
            for c in table.get("cells", []):
                cb = valid_bbox(c.get("coordinate"), image.shape[1], image.shape[0])
                if cb is None:
                    print(f"  [DEBUG WARNING] invalid cell bbox: {c.get('coordinate')}")
                    continue
                cx1, cy1, cx2, cy2 = cb
                draw.rectangle(
                    [cx1, cy1, cx2, cy2],
                    outline=(0, 120, 255),
                    width=1,
                )

    if not cv2.imwrite(
        str(output_path),
        cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR),
    ):
        raise IOError(f"Cannot write OCR debug image: {output_path}")


def prepare_text_line_plan(image, layout_boxes, formula_boxes, splitter, *, same_layout_coordinates=True):
    """Split regions once; repair source crops before AI batching / VietOCR."""
    plans = {}
    old_repairs, integrity = [], []
    fallbacks = {}
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    for region, box in enumerate(layout_boxes, 1):
        if effective_label(box) not in TEXT_LABELS:
            continue
        coords = box["coordinate"]
        lines = splitter.split_block(image, coords) or [coords]
        lines = [[int(v) for v in line] for line in lines]
        # Keep the established formula routing, including the tall-row repair.
        if not any(bbox_center_inside(fb, coords) or overlap_ratio(coords, fb) > .05 for fb in formula_boxes):
            lines, repairs = repair_merged_text_lines(image, lines)
            old_repairs.extend({"region_id": region, "parent_bbox": list(coords), **r} for r in repairs)
            if ENABLE_LINE_INTEGRITY:
                try:
                    lines, repairs = repair_detached_bands(gray, lines)
                except Exception as exc:
                    print(f"  [V22 GEOMETRY FALLBACK] region={region}: {type(exc).__name__}: {exc}")
                    repairs = []
                for evt in repairs:
                    integrity.append({"region_id": region, **evt})
                    fallbacks[(region, tuple(evt["output"]))] = evt["fallback"]
            if ENABLE_LINE_INTEGRITY:
                from src.core.structural_safety import merge_same_region_fragments
                try:
                    lines, repairs = merge_same_region_fragments(lines)
                    for evt in repairs:
                        integrity.append({"region_id": region, **evt})
                        expanded = []
                        for part in evt["fallback"]:
                            expanded.extend(fallbacks.get((region, tuple(part)), [part]))
                        fallbacks[(region, tuple(evt["output"]))] = expanded
                except Exception as exc:
                    print(f"  [V25 REGION ROW FALLBACK] {type(exc).__name__}: {exc}")
        plans[region] = lines
    # tile_bbox is in layout-image coordinates: do not use seam geometry with
    # a separately resized legacy layout preprocessing path.
    if ENABLE_LINE_INTEGRITY and same_layout_coordinates:
        try:
            plans, events, tile_fallbacks = repair_tiled_rows(gray, layout_boxes, plans, formula_boxes)
        except Exception as exc:
            print(f"  [V22 GEOMETRY FALLBACK] tile plan: {type(exc).__name__}: {exc}")
            events, tile_fallbacks = [], {}
        for key, parts in tile_fallbacks.items():
            expanded = []
            for part in parts:
                expanded.extend(fallbacks.get((key[0], tuple(part)), [part]))
            fallbacks[key] = expanded
        integrity.extend(events)
    return plans, old_repairs, integrity, fallbacks


def retry_integrity_crop(image, line, parts, ocr_reader):
    """An empty repaired crop must not silently delete the original text."""
    segments = []
    for part in sorted(parts, key=lambda b: (b[0], b[1])):
        if not has_ink(image, part):
            continue
        value = ocr_reader.read_line(image, part)
        if value and value.strip():
            segments.append({"type": "text", "coordinate": list(part), "text": value.strip()})
    return {"coordinate": list(line), "text": _compose_segments_text(segments), "segments": segments}


def process_single_image(model, splitter, ocr_reader, formula_recognizer,
                         table_analyzer, image_path, output_dir,
                         layout_preprocessor=None, document_preprocessor=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    docx_path = require_fresh_target(output_dir, Path(image_path).stem)
    print(f"  [PIPELINE PATCH] {PIPELINE_PATCH_VERSION}")
    verifier = getattr(ocr_reader, "reliability", None)
    if verifier is not None:
        verifier.reset()

    # Decode once and respect EXIF orientation (important for phone photos).
    source_image = load_image_oriented(image_path)
    source_h, source_w = source_image.shape[:2]
    ocr_mode = "ai_api" if bool(getattr(getattr(ocr_reader, "ai_config", None), "enabled", False)) else "vietocr"
    print(f"  [IMAGE] source={source_w}x{source_h}")
    print(f"  [TEXT OCR ENGINE] {ocr_mode}")

    # New unified preprocessing: the SAME corrected image is used by layout,
    # VietOCR, formula OCR, table OCR and DOCX reconstruction.
    preprocess_debug = {
        "pipeline_patch": PIPELINE_PATCH_VERSION,
        "splitter_patch": getattr(splitter, "PATCH_VERSION", "unknown"),
        "text_ocr_engine": ocr_mode,
        "enabled": False,
        "mode": "off",
        "steps": [],
        "original_size": {"width": source_w, "height": source_h},
    }
    if document_preprocessor is not None:
        processed = document_preprocessor.process(source_image)
        image = processed.image
        preprocess_debug.update(processed.info)
        preprocess_debug["enabled"] = processed.info.get("mode") != "off"
        print(
            f"  [DOCUMENT PREPROCESS] mode={processed.info.get('mode')} "
            f"steps={processed.info.get('steps', [])}"
        )
        run_diagnostic("document_preprocessed.png", write_image, str(output_dir / "document_preprocessed.png"), image)
    else:
        image = source_image.copy()
        print("  [DOCUMENT PREPROCESS] disabled")

    # Backward-compatible layout-only preprocessing. Kept for CLI experiments,
    # but the desktop app uses document_preprocessor and leaves this disabled.
    if layout_preprocessor is not None and document_preprocessor is None:
        layout_input = layout_preprocessor.process(image)
        print(f"  [LAYOUT PREPROCESS LEGACY] steps={list(layout_preprocessor.config.steps)}")
    else:
        layout_input = image.copy()

    layout_h, layout_w = layout_input.shape[:2]
    image_h, image_w = image.shape[:2]
    print(f"  [WORKING IMAGE] {image_w}x{image_h}")
    print(f"  [LAYOUT INPUT] {layout_w}x{layout_h}")

    layout_input_path = output_dir / "layout_input_preprocessed.png"
    if not write_image(layout_input_path, layout_input):
        raise RuntimeError(f"Không thể lưu layout input: {layout_input_path}")

    preprocess_debug.update({
        "working_size": {"width": image_w, "height": image_h},
        "layout_input_size": {"width": layout_w, "height": layout_h},
        "map_layout_to_working_scale": {
            "x": image_w / max(1.0, float(layout_w)),
            "y": image_h / max(1.0, float(layout_h)),
        },
        "multiscale": {
            "enabled": ENABLE_LAYOUT_MULTISCALE,
            "rows": LAYOUT_TILE_ROWS,
            "cols": LAYOUT_TILE_COLS,
            "overlap": LAYOUT_TILE_OVERLAP,
        },
    })
    write_debug_json(output_dir / "preprocess_info.json", preprocess_debug)

    if ENABLE_LAYOUT_MULTISCALE:
        raw_layout_boxes = predict_layout_multiscale(
            model=model,
            image=layout_input,
            output_dir=output_dir,
            include_full=True,
            rows=LAYOUT_TILE_ROWS,
            cols=LAYOUT_TILE_COLS,
            overlap=LAYOUT_TILE_OVERLAP,
            save_debug_tiles=LAYOUT_SAVE_DEBUG_TILES,
            adaptive=LAYOUT_ADAPTIVE_TILES,
        )
    else:
        output = model.predict(
            str(layout_input_path),
            batch_size=1,
            layout_nms=True,
        )

        raw_layout_boxes = []
        for res in output:
            for raw_box in res.get("boxes", []):
                get = (
                    raw_box.get
                    if isinstance(raw_box, dict)
                    else lambda k: getattr(raw_box, k, None)
                )
                coords = get("coordinate")
                if coords is None:
                    continue

                score = get("score")
                cls_id = get("cls_id")

                raw_layout_boxes.append({
                    "label": get("label"),
                    "coordinate": [int(v) for v in coords],
                    "score": float(score) if score is not None else 1.0,
                    "cls_id": int(cls_id) if cls_id is not None else 0,
                    "detect_source": "full",
                })

    raw_layout_boxes, raw_invalid = sanitize_boxes(raw_layout_boxes, layout_input.shape)
    write_debug_json(output_dir / "layout_boxes_raw.json", raw_layout_boxes)
    run_diagnostic("02_layout_raw.png", write_layout_diagnostics, layout_input, raw_layout_boxes, output_dir / "02_layout_raw.png")
    run_diagnostic("01_preprocessed.png", write_image, str(output_dir / "01_preprocessed.png"), image)

    # raw_layout_boxes hiện ở hệ tọa độ layout_input.
    # Map về hệ tọa độ WORKING IMAGE (ảnh đã perspective/rotation/tone correction).
    layout_boxes = []

    for raw_box in raw_layout_boxes:
        coords = map_bbox_between_shapes(
            raw_box["coordinate"],
            from_shape=layout_input.shape,
            to_shape=image.shape,
        )

        # Giữ yêu cầu: nới X 0.1% chiều rộng ảnh mỗi phía, không nới Y.
        coords = expand_bbox_x_ratio(
            coords,
            image.shape,
            ratio=0.001,
        )

        layout_boxes.append({
            **raw_box,
            "coordinate": coords,
        })

    # Normalize label trước, sau đó ÉP effective label về canonical label.
    # Raw Paddle label như doc_title/paragraph_title được ưu tiên nếu hợp lệ.
    layout_boxes = LabelNormalizer.normalize_boxes(
        layout_boxes,
        remove_ignored=False,
    )
    layout_boxes = force_effective_labels(layout_boxes)

    layout_boxes, cleanup = refine_layout(layout_boxes, image.shape)
    cleanup["invalid_raw"] = raw_invalid
    print(f"  [LAYOUT REFINE] {cleanup['raw_count']} -> {cleanup['refined_count']} boxes")
    for filename, payload in (
        ("layout_refinement_report.json", cleanup),
        ("multiscale_recovery_removed.json", cleanup["tile_removed"]),
        ("layout_overlap_removed.json", cleanup["overlap_removed"]),
        ("layout_boxes_clean.json", layout_boxes),
    ):
        write_debug_json(output_dir / filename, payload)
    run_diagnostic("03_layout_refined.png", write_layout_diagnostics, image, layout_boxes, output_dir / "03_layout_refined.png")

    # Run before visual ownership or residual recovery. An image falsely
    # classified as a background must never own nearby text pixels.
    from src.core.structural_safety import filter_background_visuals
    try:
        layout_boxes, rejected_visuals = filter_background_visuals(image, layout_boxes)
    except Exception as exc:
        rejected_visuals = [{"error": type(exc).__name__, "reason": "preserve_baseline"}]
    write_debug_json(output_dir / "visual_validation_report.json", rejected_visuals)
    write_debug_json(output_dir / "layout_boxes_validated.json", layout_boxes)
    print(f"  [V25 VISUAL VALIDATION] {len(rejected_visuals)} decisions")
    formula_boxes = filter_formula_detections(layout_boxes, image.shape)
    print(f"  [FORMULA ROUTER] usable={len(formula_boxes)}")

    # Ảnh debug formula-mask nhẹ. V9 KHÔNG dùng mask toàn trang này làm nguồn
    # OCR chính; text OCR đọc từ ảnh working gốc và chỉ tách quanh formula đã
    # được FormulaNet xác nhận.
    text_ocr_image = build_text_ocr_image(
        image,
        formula_boxes,
        pad_ratio=0.02,
        min_pad=1,
        max_pad=3,
    )

    # Debug để quan sát vị trí formula detector; không phải nguồn OCR chính ở V9.
    run_diagnostic("text_ocr_masked.jpg", write_image, str(output_dir / "text_ocr_masked.jpg"), text_ocr_image)

    final_boxes, table_regions = [], []
    visual_owned_lines = []
    text_plan, merged_row_repairs, line_integrity_events, integrity_fallbacks = prepare_text_line_plan(
        image, layout_boxes, formula_boxes, splitter,
        same_layout_coordinates=(image.shape[:2] == layout_input.shape[:2]))
    for evt in line_integrity_events:
        print(f"  [V22 LINE INTEGRITY] {evt['kind']} {evt['inputs']} -> {evt['output']}")
    deferred_formula_regions = []
    formula_ocr_cache = {}
    captured_formula_boxes = []
    formula_text_fallback_boxes = []

    for region_index, box in enumerate(layout_boxes, 1):
        original_label = box.get("label", "")
        label = effective_label(box)
        box["normalized_label"] = label
        coords = box["coordinate"]

        # Debug label để bắt đúng trường hợp normalized_label=None.
        if str(original_label or "").lower() in {"doc_title", "paragraph_title"}:
            print(
                f"  [LABEL] raw={original_label!r} "
                f"normalized={box.get('normalized_label')!r} "
                f"effective={label!r} "
                f"source={box.get('detect_source')!r}"
            )

        if label in TEXT_LABELS:
            # Mọi text block đều dùng chung pipeline:
            # block -> line -> mixed segments (text/formula) -> OCR theo đúng engine.
            # Formula đã bị xóa khỏi ảnh dùng để split line, tránh tử/mẫu/số mũ
            # làm TextLineSplitter sinh line giả.
            # Title không chứa formula trong đa số tài liệu và là nội dung bắt buộc.
            # Split trực tiếp ảnh gốc để tránh title bị ảnh mask/processing tác động.
            # V9: split every text block on the untouched working image.
            # Global formula masking was deleting neighbouring punctuation/text
            # and creating artificial blank bands that became OCR hallucinations.
            lines = text_plan.get(region_index, [])
            # Images (including seals) own their pixels; suppress only a line
            # that is nearly fully inside an image, never merely intersects it.
            safe_lines = []
            for line in lines:
                owner = conflicting_visual_owner(line, layout_boxes)
                if owner is None:
                    safe_lines.append(line)
                else:
                    visual_owned_lines.append({"bbox":line,"visual_bbox":owner["coordinate"],"reason":"text_owned_by_visual"})
            lines = safe_lines

            print(
                f"  [TEXT BLOCK] label={label} raw={original_label!r} "
                f"bbox={coords} lines={len(lines)} source={box.get('detect_source')!r}"
            )

            # Every overlapping parent text block must see the same formula set.
            # V7 removed formulas globally after the first block captured them,
            # causing later overlapping blocks to be OCR'ed as plain text and
            # hallucinate around masked holes. Final line de-duplication is the
            # correct place to remove duplicates.
            available_formulas = [
                fb for fb in formula_boxes
                if bbox_center_inside(fb, coords)
            ]
            formula_groups, unassigned_formulas = assign_formula_boxes_to_lines(
                lines,
                available_formulas,
                region_bbox=coords,
                text_image=image,
            )

            # AI token economy: batch các line thuần text của cùng block.
            # Không áp dụng cho line có formula để không ảnh hưởng pipeline mixed.
            prefetched_plain: dict[int, str] = {}
            ai_enabled = bool(getattr(getattr(ocr_reader, "ai_config", None), "enabled", False))
            if ai_enabled and hasattr(ocr_reader, "read_lines"):
                plain_indices = [
                    idx for idx, group in enumerate(formula_groups)
                    if not group and has_ink(image, lines[idx], threshold=0.003)
                ]
                if plain_indices:
                    values = ocr_reader.read_lines(
                        image,
                        [lines[idx] for idx in plain_indices],
                    )
                    prefetched_plain = {
                        idx: (value.strip() if value else "")
                        for idx, value in zip(plain_indices, values)
                    }

            for i, (line, line_formula_boxes) in enumerate(zip(lines, formula_groups), 1):
                line_idx = i - 1
                if line_idx in prefetched_plain:
                    text = prefetched_plain[line_idx]
                    mixed = {
                        "coordinate": list(line),
                        "text": text,
                        "segments": ([{
                            "type": "text",
                            "coordinate": list(line),
                            "text": text,
                        }] if text else []),
                    }
                else:
                    mixed = read_mixed_line(
                        image=image,
                        line_bbox=line,
                        ocr_reader=ocr_reader,
                        formula_recognizer=formula_recognizer,
                        formula_boxes=line_formula_boxes,
                        text_ocr_image=image,
                        formula_cache=formula_ocr_cache,
                    )

                original_parts = integrity_fallbacks.get((region_index, tuple(line)))
                if original_parts and not mixed.get("text") and not mixed.get("segments") and not line_formula_boxes:
                    mixed = retry_integrity_crop(image, line, original_parts, ocr_reader)
                    line_integrity_events.append({"kind": "empty_crop_fallback", "region_id": region_index,
                                                  "inputs": original_parts, "output": list(line),
                                                  "recovered": bool(mixed.get("text"))})
                # Title là nội dung quan trọng: nếu mixed pipeline trả rỗng,
                # thử VietOCR trực tiếp trên line crop (vẫn là ảnh đã mask formula).
                if (
                    label in {"doc_title", "paragraph_title"}
                    and not mixed.get("text")
                    and not mixed.get("segments")
                    and has_ink(image, line)
                ):
                    fallback_text = ocr_reader.read_line(image, line)
                    fallback_text = fallback_text.strip() if fallback_text else ""

                    if fallback_text:
                        mixed = {
                            "coordinate": list(line),
                            "text": fallback_text,
                            "segments": [{
                                "type": "text",
                                "coordinate": list(line),
                                "text": fallback_text,
                            }],
                        }
                        print(
                            f"  [TITLE OCR FALLBACK] {label} "
                            f"bbox={line} -> {fallback_text}"
                        )

                line_label = infer_ocr_line_label(mixed.get("text", ""), label)
                if line_label != label:
                    print(
                        f"  [PROMOTE LINE LABEL] {label} -> {line_label} "
                        f"bbox={line} text={mixed.get('text', '')!r}"
                    )

                print_mixed_result(mixed, prefix=f"{line_label.upper()} LINE {i}")

                final_boxes.append({
                    **box,
                    "normalized_label": line_label,
                    "sub_label": f"{line_label}_line_{i}",
                    "region_id": region_index,
                    "parent_bbox": list(coords),
                    "coordinate": line,
                    "text": mixed["text"],
                    "segments": mixed["segments"],
                })

                for rejected_fb in mixed.get("rejected_formula_boxes", []):
                    formula_text_fallback_boxes.append(list(rejected_fb))

                for seg in mixed.get("segments", []):
                    if seg.get("type") == "formula" and seg.get("coordinate"):
                        captured_formula_boxes.append(seg["coordinate"])

            # Giữ formula-only line bị mất khi split trên ảnh đã mask formula.
            for fb in unassigned_formulas:
                if any(same_formula_region(fb, cb) for cb in captured_formula_boxes):
                    continue

                formula_box = expand_bbox(fb, image.shape, pad_x=2, pad_y=2)
                latex = recognize_formula_cached(
                    image=image,
                    bbox=formula_box,
                    formula_recognizer=formula_recognizer,
                    cache=formula_ocr_cache,
                    padding=2,
                )
                if not formula_latex_is_plausible(latex):
                    if latex:
                        print(f"  [DROP INVALID FORMULA-ONLY] bbox={formula_box} latex={latex!r}")
                    formula_text_fallback_boxes.append(list(fb))
                    continue

                print(f"  [FORMULA-ONLY IN {label.upper()}] {latex}")
                final_boxes.append({
                    **box,
                    "sub_label": f"{label}_formula_only",
                    "coordinate": list(fb),
                    "text": f"\\({latex}\\)",
                    "segments": [{
                        "type": "formula",
                        "coordinate": formula_box,
                        "latex": latex,
                    }],
                })
                captured_formula_boxes.append(formula_box)

        elif label == "formula":
            # Defer toàn bộ formula. Sau khi text + table đã xử lý xong, chỉ OCR
            # những formula chưa được mixed-line/table bắt để tránh duplicate.
            deferred_formula_regions.append(box)
            continue

        elif label == "table":
            # Loại table giả nếu phần lớn vùng đó là formula
            if any(overlap_ratio(coords, f) > 0.55 for f in formula_boxes):
                print("  [SKIP TABLE] overlap formula")
                continue

            # Mở rộng bbox 1% kích thước ảnh về 4 phía
            img_h, img_w = image.shape[:2]
            pad_x = int(img_w * 0.01)
            pad_y = int(img_h * 0.01)

            x1, y1, x2, y2 = coords

            box["coordinate"] = [
                max(0, x1 - pad_x),
                max(0, y1 - pad_y),
                min(img_w, x2 + pad_x),
                min(img_h, y2 + pad_y),
            ]

            table_regions.append(box)

        else:
            final_boxes.append({**box, "text": ""})

    text_boxes = [b["coordinate"] for b in final_boxes if b.get("sub_label")]

    for i, table in enumerate(table_regions, 1):
        try:
            structure = process_table(
                image, table["coordinate"], table_analyzer,
                splitter, ocr_reader, formula_recognizer,
                text_boxes=text_boxes,
                formula_boxes=formula_boxes,
                text_ocr_image=image,
                formula_cache=formula_ocr_cache,
            )
            validate_table_grid(structure)
            print_table(structure, i)
            final_boxes.append({**table, "table": structure})

            for cell in structure.get("cells", []):
                for line_result in cell.get("lines", []):
                    for rejected_fb in line_result.get("rejected_formula_boxes", []):
                        formula_text_fallback_boxes.append(list(rejected_fb))
                    for seg in line_result.get("segments", []):
                        if seg.get("type") == "formula" and seg.get("coordinate"):
                            captured_formula_boxes.append(seg["coordinate"])

            run_diagnostic(
                f"table_{i:02d}_preview.jpg", save_table_preview,
                image, table["coordinate"], structure,
                output_dir / f"table_{i:02d}_preview.jpg"
            )
        except Exception as e:
            print(f"  ⚠ TABLE {i}: {e}")
            final_boxes.append({**table, "label": "image", "normalized_label": "image", "table": None, "error": str(e), "fallback": "table_image"})

    # Formula độc lập/display formula: chỉ thêm nếu chưa được text/table bắt.
    for box in deferred_formula_regions:
        coords = box["coordinate"]
        if any(same_formula_region(coords, cb) for cb in captured_formula_boxes) or formula_region_is_captured(coords, captured_formula_boxes):
            print("  [FORMULA EMBEDDED] already captured by mixed-line/table")
            continue
        if any(same_formula_region(coords, rb, iou_threshold=0.30) for rb in formula_text_fallback_boxes):
            print("  [FORMULA SKIP] candidate was intentionally routed back to text OCR")
            continue

        formula_box = expand_bbox(coords, image.shape, pad_x=2, pad_y=2)
        latex = recognize_formula_cached(
            image=image,
            bbox=formula_box,
            formula_recognizer=formula_recognizer,
            cache=formula_ocr_cache,
            padding=3,
        )
        if not formula_latex_is_plausible(latex):
            if latex:
                print(f"  [INVALID STANDALONE FORMULA] bbox={formula_box} latex={latex!r}")
            # A failed equation may not silently disappear. If the crop is not
            # already covered by text/table, retain pixels for manual review.
            covered = any(overlap_ratio(coords, b["coordinate"]) > .55
                          for b in final_boxes if b.get("text") or b.get("table"))
            if not covered and has_ink(image, coords, threshold=.003):
                final_boxes.append({**box,"label":"image","normalized_label":"image",
                                    "fallback":"unreadable_formula_crop","text":""})
            continue
        print(f"  [FORMULA STANDALONE] {latex}")
        final_boxes.append({
            **box,
            "coordinate": coords,
            "latex": latex,
            "segments": [{
                "type": "formula",
                "coordinate": formula_box,
                "latex": latex,
            }],
        })
        captured_formula_boxes.append(formula_box)

    # V13: recover line-shaped residual ink without inspecting document words.
    recovery_report = {}
    recovered_lines = recover_unassigned_text_lines(
        image, final_boxes, ocr_reader, layout_boxes, report=recovery_report)
    write_debug_json(output_dir / "residual_recovery_report.json", recovery_report)
    write_debug_json(output_dir / "merged_row_repairs.json", merged_row_repairs)
    cell_integrity_events = [
        {"table_bbox": b["coordinate"], "row": cell["row"], "col": cell["col"], **evt}
        for b in final_boxes for cell in (b.get("table") or {}).get("cells", [])
        for evt in cell.get("line_integrity", [])
    ]
    write_debug_json(output_dir / "line_integrity_report.json", {
        "enabled": ENABLE_LINE_INTEGRITY, "text_repairs": line_integrity_events,
        "cell_repairs": cell_integrity_events,
    })
    write_debug_json(output_dir / "visual_owned_lines.json", visual_owned_lines)
    print(f"  [RESIDUAL RECOVERY] accepted={len(recovered_lines)}")
    if recovered_lines:
        final_boxes.extend(recovered_lines)

    # Lớp cleanup cuối sau TextLineSplitter/VietOCR.
    # Loại các OCR line trùng sinh ra từ 2 parent bbox multi-scale khác nhau.
    before_final_cleanup = len(final_boxes)
    final_boxes, final_line_removed = deduplicate_final_text_lines(final_boxes)

    print(
        f"  [FINAL LINE CLEANUP] before={before_final_cleanup} "
        f"after={len(final_boxes)} removed={len(final_line_removed)}"
    )

    write_debug_json(output_dir / "final_line_overlap_removed.json", final_line_removed)
    from src.core.structural_safety import formula_syntax_warnings
    formula_review = []
    for b in final_boxes:
        segs = list(b.get("segments") or [])
        for cell in (b.get("table") or {}).get("cells", []):
            for line in cell.get("lines", []):
                segs.extend(line.get("segments") or [])
        for seg in segs:
            if seg.get("type") != "formula":
                continue
            warnings = formula_syntax_warnings(seg.get("latex", ""))
            if warnings:
                formula_review.append({"coordinate": seg.get("coordinate"), "latex": seg.get("latex"), "warnings": warnings})
    write_debug_json(output_dir / "formula_validation_report.json", {
        "routed_to_text": formula_text_fallback_boxes, "syntax_review": formula_review,
    })
    if verifier is not None:
        write_debug_json(output_dir / "ocr_reliability_report.json", {
            "engine": "VietOCR", "events": verifier.events,
        })
    write_debug_json(output_dir / "result_split.json", {
        "pipeline_patch": PIPELINE_PATCH_VERSION,
        "splitter_patch": getattr(splitter, "PATCH_VERSION", "unknown"),
        "text_ocr_engine": ocr_mode,
        "input_path": str(image_path),
        "boxes": final_boxes,
    }, indent=4)

    # Sanity check trước khi dựng Word.
    doc_title_lines = [
        b for b in final_boxes
        if effective_label(b) == "doc_title"
        and str(b.get("text") or "").strip()
    ]
    print(f"  [DOC_TITLE FOR DOCX] lines={len(doc_title_lines)}")
    for title_box in doc_title_lines:
        print(
            f"    bbox={title_box.get('coordinate')} "
            f"text={title_box.get('text')!r}"
        )

    # Dựng Word theo tọa độ của working image đã chuẩn hóa.
    # formula_mode="omml": dùng LaTeX đã OCR để tạo Word Equation native, không chèn ảnh công thức.
    rebuilder = AbsoluteDocxRebuilder(
        RebuildConfig(

        )
    )
    rebuilder.build(
        image=image,
        boxes=final_boxes,
        output_path=docx_path,
        layout_debug_path=output_dir / "document_layout.json",
    )
    write_debug_json(output_dir / "document_structure.json", rebuilder.structure_report)
    write_debug_json(output_dir / "page_geometry.json", rebuilder.geometry_report)
    order_boxes = [{"coordinate":item.bbox,"normalized_label":item.kind}
                   for item in rebuilder.render_order]
    run_diagnostic("04_reading_order.png", write_layout_diagnostics, image, order_boxes, output_dir / "04_reading_order.png", numbered=True)
    run_diagnostic("visualized.jpg", draw_result, image, final_boxes, output_dir / "visualized.jpg")
    run_diagnostic("result_full.txt", save_full_text_report, final_boxes, output_dir / "result_full.txt")
    output_check = inspect_docx(docx_path)
    fallbacks = [{"coordinate": b.get("coordinate"), "fallback": b.get("fallback")}
                 for b in final_boxes if b.get("fallback")]
    write_debug_json(output_dir / "conversion_integrity.json", {
        "container_checked": True, "docx": output_check,
        "fallback_regions": fallbacks, "requires_visual_review": bool(fallbacks),
        "note": "Container and explicit fallback checks only; no claim of content accuracy.",
    })
    print(f"  [DOCX] {docx_path}")


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    layout_preprocessor = None
    if ENABLE_LAYOUT_PREPROCESS:
        layout_preprocessor = ImagePreprocessor(
            PreprocessConfig(
                steps=LAYOUT_PREPROCESS_STEPS,

                # Ảnh mẫu 684x960 -> khoảng 1197x1680 với scale=1.75.
                resize_scale=1.75,
                resize_max_long_side=2200,

                illumination_blur_ratio=0.035,
                illumination_weight=0.82,

                clahe_clip_limit=1.8,
                clahe_grid_size=(8, 8),
                clahe_mix=0.70,

                sharpen_sigma=1.0,
                sharpen_amount=0.60,

                # Chỉ dùng nếu thêm "denoise" vào LAYOUT_PREPROCESS_STEPS.
                denoise_strength=3.0,
            )
        )
        print(
            "Preprocess PP-DocLayout:",
            " -> ".join(layout_preprocessor.config.steps),
        )
    else:
        print("Preprocess PP-DocLayout: OFF")

    print("Đang khởi tạo PP-DocLayout...")
    model = LayoutDetection(model_name="PP-DocLayout_plus-L")

    print("Đang khởi tạo VietOCR...")
    ocr_reader = VietOCRLineReader(model_name="vgg_transformer", num_threads=4)

    print("Đang khởi tạo FormulaRecognizer...")
    formula_recognizer = FormulaRecognizer(model_name="PP-FormulaNet_plus-S", cpu_threads=8)

    splitter = TextLineSplitter()
    table_analyzer = TableStructureAnalyzer()
    print("✓ Khởi tạo model hoàn tất")

    images = sorted(p for p in INPUT_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not images:
        print(f"Không có ảnh trong {INPUT_DIR}")
        return

    total = time.perf_counter()
    for i, image_path in enumerate(images, 1):
        print(f"\n[{i}/{len(images)}] {image_path.name}")
        start = time.perf_counter()
        try:
            out = reserve_output_dir(OUTPUT_DIR, image_path.stem)
            process_single_image(
                model, splitter, ocr_reader, formula_recognizer,
                table_analyzer, image_path, out,
                layout_preprocessor=layout_preprocessor,
            )
            print(f"✓ {time.perf_counter()-start:.2f}s")
        except Exception as e:
            print(f"❌ {e}")
            traceback.print_exc()

    print(f"\n✓ Tổng thời gian: {time.perf_counter()-total:.2f}s")


if __name__ == "__main__":
    main()