import json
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
from src.core.layout_multiscale import predict_layout_multiscale, deduplicate_layout_boxes
from src.core.layout_cleanup import (
    effective_label,
    force_effective_labels,
    merge_multiscale_recovery,
    resolve_layout_overlaps,
    deduplicate_final_text_lines,
)
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig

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


QUESTION_TITLE_RE = re.compile(r"^\\s*C[aâ]u\\s*\\d+", re.IGNORECASE)


def infer_ocr_line_label(text, current_label):
    """Promote câu hỏi thi bị layout detector gom vào text block thành paragraph_title."""
    label = str(current_label or "").lower()
    value = str(text or "").strip()
    if label == "text" and QUESTION_TITLE_RE.match(value):
        return "paragraph_title"
    return label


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


def bbox_center_inside(inner_bbox, outer_bbox):
    x1, y1, x2, y2 = map(float, inner_bbox)
    ox1, oy1, ox2, oy2 = map(float, outer_bbox)
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    return ox1 <= cx <= ox2 and oy1 <= cy <= oy2


def recognize_formula_cached(image, bbox, formula_recognizer, cache=None, padding=2):
    """OCR formula một lần cho mỗi crop bbox để giảm gọi FormulaNet lặp lại."""
    key = tuple(int(v) for v in bbox)
    if cache is not None and key in cache:
        return cache[key]

    latex = formula_recognizer.recognize_crop(
        image=image,
        bbox=list(key),
        padding=padding,
    )
    latex = latex.strip() if latex else ""

    if cache is not None:
        cache[key] = latex
    return latex

def build_text_ocr_image(image, formula_boxes, pad_ratio=0.12, min_pad=4, max_pad=18):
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



def assign_formula_boxes_to_lines(lines, formula_boxes, region_bbox=None):
    """
    Gán mỗi formula vào TỐI ĐA một text line.

    Điều này tránh fraction/radical cao bị formulas_in_line() match vào 2 dòng
    liền kề và OCR/ghi Word hai lần. Formula không gần dòng nào sẽ được trả
    về ở `unassigned` để tạo formula-only line.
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
            lh = max(1.0, ly2 - ly1)
            lcy = (ly1 + ly2) / 2.0

            horizontal_inter = max(0.0, min(lx2, fx2) - max(lx1, fx1))
            center_x_near = (lx1 - 0.20 * fw) <= fcx <= (lx2 + 0.20 * fw)
            if horizontal_inter <= 0 and not center_x_near:
                continue

            vertical_inter = max(0.0, min(ly2, fy2) - max(ly1, fy1))
            overlap_formula = vertical_inter / fh
            overlap_line = vertical_inter / lh
            center_distance = abs(fcy - lcy) / lh

            # Chỉ nhận line có quan hệ hình học hợp lý.
            if not (
                center_distance <= 1.15
                or overlap_formula >= 0.16
                or overlap_line >= 0.20
            ):
                continue

            # Ưu tiên tâm Y gần line, sau đó ưu tiên overlap cao.
            score = center_distance - 0.22 * max(overlap_formula, overlap_line)
            if score < best_score:
                best_score = score
                best_index = i

        if best_index is None:
            unassigned.append(fb)
        else:
            groups[best_index].append(fb)

    for group in groups:
        group.sort(key=lambda b: (b[0], b[1]))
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
    """
    Đọc một dòng xen kẽ TEXT + FORMULA.

    Quy tắc quan trọng:
    - FormulaRecognizer luôn đọc `image` gốc.
    - VietOCR luôn đọc `text_ocr_image` đã mask formula.
    - Nếu caller không truyền text_ocr_image thì tự tạo bản mask cục bộ.

    Như vậy formula không thể bị VietOCR đọc lại thành text.
    """
    line = [int(v) for v in line_bbox]
    lx1, ly1, lx2, ly2 = line
    line_h = max(1, ly2 - ly1)

    fboxes = formulas_in_line(
        line,
        formula_boxes,
        cell_bbox=cell_bbox,
    )

    if text_ocr_image is None:
        text_ocr_image = build_text_ocr_image(image, formula_boxes)

    # Padding vùng cấm quanh công thức.
    # Dùng line-height thay vì số pixel cố định để ổn hơn với ảnh độ phân giải khác nhau.
    exclusion_pad = max(4, min(16, int(round(line_h * 0.12))))
    formula_crop_pad = max(2, min(8, int(round(line_h * 0.05))))

    # Nếu không match được formula nào với line, VietOCR vẫn đọc trên ảnh đã mask.
    # Đây là lớp bảo vệ cuối cùng nếu association geometry bị hụt.
    if not fboxes:
        if not has_ink(text_ocr_image, line):
            return {
                "coordinate": line,
                "text": "",
                "segments": [],
            }

        text = ocr_reader.read_line(text_ocr_image, line)
        text = text.strip() if text else ""
        return {
            "coordinate": line,
            "text": text,
            "segments": ([{
                "type": "text",
                "coordinate": line,
                "text": text,
            }] if text else []),
        }

    segments = []
    cursor_x = lx1

    for fb in fboxes:
        fx1, fy1, fx2, fy2 = map(int, fb)

        # Vùng formula bị cấm đối với VietOCR rộng hơn bbox detector một chút.
        forbidden_x1 = max(lx1, fx1 - exclusion_pad)
        forbidden_x2 = min(lx2, fx2 + exclusion_pad)

        # 1) TEXT trước formula.
        text_box = [cursor_x, ly1, max(cursor_x, forbidden_x1), ly2]
        if (
            text_box[2] - text_box[0] >= 8
            and has_ink(text_ocr_image, text_box)
        ):
            text = ocr_reader.read_line(text_ocr_image, text_box)
            text = text.strip() if text else ""
            if text:
                segments.append({
                    "type": "text",
                    "coordinate": text_box,
                    "text": text,
                })

        # 2) FORMULA đọc trên ảnh gốc.
        formula_box = expand_bbox(
            [fx1, fy1, fx2, fy2],
            image.shape,
            pad_x=formula_crop_pad,
            pad_y=formula_crop_pad,
        )

        # Nếu đang ở trong cell thì clamp lại vào cell.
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
            padding=2,
        )

        segments.append({
            "type": "formula",
            "coordinate": formula_box,
            "latex": latex,
        })

        # Cursor nhảy qua TOÀN BỘ vùng cấm formula.
        cursor_x = max(cursor_x, forbidden_x2)

    # 3) TEXT sau formula cuối.
    tail_box = [cursor_x, ly1, lx2, ly2]
    if (
        tail_box[2] - tail_box[0] >= 8
        and has_ink(text_ocr_image, tail_box)
    ):
        text = ocr_reader.read_line(text_ocr_image, tail_box)
        text = text.strip() if text else ""
        if text:
            segments.append({
                "type": "text",
                "coordinate": tail_box,
                "text": text,
            })

    # Chuỗi debug/preview. Khi dựng DOCX nên dùng segments.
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

    if x2 <= x1 or y2 <= y1 or not has_ink(image, cell_bbox):
        return {"text": "", "lines": []}

    # Bordered table: analyzer đã pad 3 px, nhưng ảnh chụp có border dày/xiên.
    # Thu thêm 4 px giúp splitter/VietOCR không hallucinate từ đường kẻ.
    ocr_bbox = inset_bbox(cell_bbox, image.shape, pad=4)
    if not has_ink(image, ocr_bbox, threshold=0.004):
        ocr_bbox = cell_bbox

    # Tách dòng trên ảnh dành cho text để fraction/superscript không tạo line giả.
    split_image = text_ocr_image if text_ocr_image is not None else image
    lines = splitter.split_block(split_image, ocr_bbox) or [ocr_bbox]
    lines = [
        [int(v) for v in line]
        for line in lines
        if has_ink(split_image, line, threshold=0.003)
    ] or [ocr_bbox]
    formula_groups, unassigned_formulas = assign_formula_boxes_to_lines(
        lines,
        formula_boxes,
        region_bbox=cell_bbox,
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
                text_ocr_image=text_ocr_image,
                formula_cache=formula_cache,
            )
        if result["text"] or result["segments"]:
            line_results.append(result)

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
        if not latex:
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
    tx1, ty1, tx2, ty2 = map(int, bbox)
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
        x1, y1, x2, y2 = map(int, cell.bbox)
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
    tx1, ty1, tx2, ty2 = map(int, table_bbox)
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
        x1, y1, x2, y2 = c["coordinate"]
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
        bbox = box.get("coordinate")
        if not bbox:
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
            sb = seg.get("coordinate")
            if not sb:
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
                cx1, cy1, cx2, cy2 = map(int, c["coordinate"])
                draw.rectangle(
                    [cx1, cy1, cx2, cy2],
                    outline=(0, 120, 255),
                    width=1,
                )

    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR),
    )


def process_single_image(model, splitter, ocr_reader, formula_recognizer,
                         table_analyzer, image_path, output_dir,
                         layout_preprocessor=None, document_preprocessor=None):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Decode once and respect EXIF orientation (important for phone photos).
    source_image = load_image_oriented(image_path)
    source_h, source_w = source_image.shape[:2]
    print(f"  [IMAGE] source={source_w}x{source_h}")

    # New unified preprocessing: the SAME corrected image is used by layout,
    # VietOCR, formula OCR, table OCR and DOCX reconstruction.
    preprocess_debug = {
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
        cv2.imwrite(str(output_dir / "document_preprocessed.png"), image)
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
    if not cv2.imwrite(str(layout_input_path), layout_input):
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
    (output_dir / "preprocess_info.json").write_text(
        json.dumps(preprocess_debug, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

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

    # Multi-scale V3: full page là base, tile chỉ dùng để RECOVER vùng bị miss.
    # Không union toàn bộ tile detections nữa vì đó là nguồn chính gây overlap.
    before_recovery = len(layout_boxes)
    layout_boxes, recovery_removed = merge_multiscale_recovery(layout_boxes)

    print(
        f"  [MULTISCALE RECOVERY MERGE] before={before_recovery} "
        f"after={len(layout_boxes)} removed={len(recovery_removed)}"
    )

    with open(output_dir / "multiscale_recovery_removed.json", "w", encoding="utf-8") as f:
        json.dump(recovery_removed, f, ensure_ascii=False, indent=2)

    # Cleanup nhẹ lần 2: chỉ loại duplicate gần như chắc chắn.
    before_cleanup = len(layout_boxes)
    layout_boxes, overlap_removed = resolve_layout_overlaps(layout_boxes)
    layout_boxes = force_effective_labels(layout_boxes)

    print(
        f"  [LAYOUT CLEANUP V3] before={before_cleanup} "
        f"after={len(layout_boxes)} removed={len(overlap_removed)}"
    )

    with open(output_dir / "layout_overlap_removed.json", "w", encoding="utf-8") as f:
        json.dump(overlap_removed, f, ensure_ascii=False, indent=2)

    with open(output_dir / "layout_boxes_clean.json", "w", encoding="utf-8") as f:
        json.dump(layout_boxes, f, ensure_ascii=False, indent=2)

    formula_boxes = [
        b["coordinate"]
        for b in layout_boxes
        if effective_label(b) == "formula"
    ]

    # Ảnh riêng cho VietOCR: toàn bộ formula đã được xóa trắng.
    # FormulaRecognizer vẫn sử dụng `image` gốc.
    text_ocr_image = build_text_ocr_image(
        image,
        formula_boxes,
        pad_ratio=0.12,
        min_pad=4,
        max_pad=18,
    )

    # Debug cực hữu ích: đây chính xác là thứ VietOCR được phép nhìn thấy.
    cv2.imwrite(str(output_dir / "text_ocr_masked.jpg"), text_ocr_image)

    final_boxes, table_regions = [], []
    deferred_formula_regions = []
    formula_ocr_cache = {}
    captured_formula_boxes = []

    for box in layout_boxes:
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
            split_source = (
                image
                if label in {"doc_title", "paragraph_title"}
                else text_ocr_image
            )

            lines = splitter.split_block(split_source, coords) or [coords]
            lines = [[int(v) for v in line] for line in lines]

            print(
                f"  [TEXT BLOCK] label={label} raw={original_label!r} "
                f"bbox={coords} lines={len(lines)} source={box.get('detect_source')!r}"
            )

            available_formulas = [
                fb for fb in formula_boxes
                if bbox_center_inside(fb, coords)
                and not any(same_formula_region(fb, cb) for cb in captured_formula_boxes)
            ]
            formula_groups, unassigned_formulas = assign_formula_boxes_to_lines(
                lines,
                available_formulas,
                region_bbox=coords,
            )

            # AI token economy: batch các line thuần text của cùng block.
            # Không áp dụng cho line có formula để không ảnh hưởng pipeline mixed.
            prefetched_plain: dict[int, str] = {}
            ai_enabled = bool(getattr(getattr(ocr_reader, "ai_config", None), "enabled", False))
            if ai_enabled and hasattr(ocr_reader, "read_lines"):
                plain_indices = [
                    idx for idx, group in enumerate(formula_groups)
                    if not group and has_ink(text_ocr_image, lines[idx], threshold=0.003)
                ]
                if plain_indices:
                    values = ocr_reader.read_lines(
                        text_ocr_image,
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
                        text_ocr_image=text_ocr_image,
                        formula_cache=formula_ocr_cache,
                    )

                # Title là nội dung quan trọng: nếu mixed pipeline trả rỗng,
                # thử VietOCR trực tiếp trên line crop (vẫn là ảnh đã mask formula).
                if (
                    label in {"doc_title", "paragraph_title"}
                    and not mixed.get("text")
                    and not mixed.get("segments")
                    and has_ink(text_ocr_image, line)
                ):
                    fallback_text = ocr_reader.read_line(text_ocr_image, line)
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
                    "coordinate": line,
                    "text": mixed["text"],
                    "segments": mixed["segments"],
                })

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
                if not latex:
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
                text_ocr_image=text_ocr_image,
                formula_cache=formula_ocr_cache,
            )
            print_table(structure, i)
            final_boxes.append({**table, "table": structure})

            for cell in structure.get("cells", []):
                for line_result in cell.get("lines", []):
                    for seg in line_result.get("segments", []):
                        if seg.get("type") == "formula" and seg.get("coordinate"):
                            captured_formula_boxes.append(seg["coordinate"])

            save_table_preview(
                image, table["coordinate"], structure,
                output_dir / f"table_{i:02d}_preview.jpg"
            )
        except Exception as e:
            print(f"  ⚠ TABLE {i}: {e}")
            final_boxes.append({**table, "table": None, "error": str(e)})

    # Formula độc lập/display formula: chỉ thêm nếu chưa được text/table bắt.
    for box in deferred_formula_regions:
        coords = box["coordinate"]
        if any(same_formula_region(coords, cb) for cb in captured_formula_boxes):
            print("  [FORMULA EMBEDDED] already captured by mixed-line/table")
            continue

        formula_box = expand_bbox(coords, image.shape, pad_x=3, pad_y=3)
        latex = recognize_formula_cached(
            image=image,
            bbox=formula_box,
            formula_recognizer=formula_recognizer,
            cache=formula_ocr_cache,
            padding=3,
        )
        print(f"  [FORMULA STANDALONE] {latex}")
        final_boxes.append({
            **box,
            "coordinate": coords,
            "latex": latex,
            "segments": ([{
                "type": "formula",
                "coordinate": formula_box,
                "latex": latex,
            }] if latex else []),
        })
        if latex:
            captured_formula_boxes.append(formula_box)

    # Lớp cleanup cuối sau TextLineSplitter/VietOCR.
    # Loại các OCR line trùng sinh ra từ 2 parent bbox multi-scale khác nhau.
    before_final_cleanup = len(final_boxes)
    final_boxes, final_line_removed = deduplicate_final_text_lines(final_boxes)

    print(
        f"  [FINAL LINE CLEANUP] before={before_final_cleanup} "
        f"after={len(final_boxes)} removed={len(final_line_removed)}"
    )

    with open(output_dir / "final_line_overlap_removed.json", "w", encoding="utf-8") as f:
        json.dump(final_line_removed, f, ensure_ascii=False, indent=2)

    draw_result(image, final_boxes, output_dir / "visualized.jpg")
    save_full_text_report(final_boxes, output_dir / "result_full.txt")

    with open(output_dir / "result_split.json", "w", encoding="utf-8") as f:
        json.dump({"input_path": str(image_path), "boxes": final_boxes}, f,
                  ensure_ascii=False, indent=4)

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
    docx_path = output_dir / f"{image_path.stem}.docx"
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
            out = OUTPUT_DIR / image_path.stem
            out.mkdir(parents=True, exist_ok=True)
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