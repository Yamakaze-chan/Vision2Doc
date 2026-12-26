from pathlib import Path
from src.core.pipeline_safety import write_debug_json

import cv2
from src.core.output_safety import write_image
import numpy as np


def _bbox_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    inter = (x2 - x1) * (y2 - y1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / max(1, union)


def _bbox_min_coverage(a, b):
    """
    Intersection / diện tích bbox nhỏ hơn.

    Hữu ích khi full-page detect một block lớn, còn tile detect block
    nhỏ nằm gần như trọn bên trong block lớn.
    """
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    inter = (x2 - x1) * (y2 - y1)
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1, min(area_a, area_b))


def deduplicate_layout_boxes(
    boxes,
    label_key="normalized_label",
    iou_threshold=0.45,
    coverage_threshold=0.82,
):
    """
    Gộp duplicate từ full-page + tile passes.

    Chỉ suppress khi cùng label.
    Cross-label được giữ lại để không vô tình biến paragraph_title/doc_title
    thành text.
    """
    if not boxes:
        return []

    def label_of(box):
        return box.get(label_key) or box.get("label") or ""

    # Score cao hơn được xét trước.
    # Nếu score bằng nhau, ưu tiên full-page để tránh quá nhiều box vụn.
    ordered = sorted(
        boxes,
        key=lambda b: (
            float(b.get("score", 0.0)),
            1 if str(b.get("detect_source", "")).startswith("full") else 0,
        ),
        reverse=True,
    )

    kept = []

    for candidate in ordered:
        cbox = candidate.get("coordinate")
        if not cbox:
            continue

        duplicate = False
        clabel = label_of(candidate)

        for existing in kept:
            if label_of(existing) != clabel:
                continue

            ebox = existing.get("coordinate")
            if not ebox:
                continue

            if (
                _bbox_iou(cbox, ebox) >= iou_threshold
                or _bbox_min_coverage(cbox, ebox) >= coverage_threshold
            ):
                duplicate = True
                break

        if not duplicate:
            kept.append(candidate)

    kept.sort(
        key=lambda b: (
            b.get("coordinate", [0, 0, 0, 0])[1],
            b.get("coordinate", [0, 0, 0, 0])[0],
        )
    )
    return kept


def _extract_boxes_from_prediction(output, offset_x=0, offset_y=0, source="unknown"):
    boxes = []

    for res in output:
        for box in res.get("boxes", []):
            get = box.get if isinstance(box, dict) else lambda k: getattr(box, k, None)

            coords = get("coordinate")
            if coords is None:
                continue

            try:
                x1, y1, x2, y2 = [int(v) for v in coords]
            except (TypeError, ValueError, OverflowError):
                continue
            score = get("score")
            cls_id = get("cls_id")

            boxes.append({
                "label": get("label"),
                "coordinate": [
                    x1 + int(offset_x),
                    y1 + int(offset_y),
                    x2 + int(offset_x),
                    y2 + int(offset_y),
                ],
                "score": float(score) if score is not None else 1.0,
                "cls_id": int(cls_id) if cls_id is not None else 0,
                "detect_source": source,
            })

    return boxes


def _build_tiles(image_shape, rows=2, cols=2, overlap=0.20):
    """
    Chia ảnh thành lưới có overlap.

    Ví dụ rows=2, cols=2:
        +---------+---------+
        | tile 00 | tile 01 |
        +---------+---------+
        | tile 10 | tile 11 |
        +---------+---------+

    Mỗi tile được nới quanh biên cell để tránh cắt chữ/công thức.
    """
    h, w = image_shape[:2]
    rows = max(1, int(rows))
    cols = max(1, int(cols))
    overlap = max(0.0, min(0.45, float(overlap)))

    cell_h = h / float(rows)
    cell_w = w / float(cols)

    pad_y = int(round(cell_h * overlap * 0.5))
    pad_x = int(round(cell_w * overlap * 0.5))

    tiles = []

    for r in range(rows):
        for c in range(cols):
            base_x1 = int(round(c * cell_w))
            base_y1 = int(round(r * cell_h))
            base_x2 = int(round((c + 1) * cell_w))
            base_y2 = int(round((r + 1) * cell_h))

            x1 = max(0, base_x1 - pad_x)
            y1 = max(0, base_y1 - pad_y)
            x2 = min(w, base_x2 + pad_x)
            y2 = min(h, base_y2 + pad_y)

            if x2 <= x1 or y2 <= y1:
                continue

            tiles.append({
                "row": r,
                "col": c,
                "bbox": [x1, y1, x2, y2],
            })

    return tiles


def _tile_refinement_reason(image, bbox, full_boxes):
    """Optional performance mode; default remains all tiles for desktop recall."""
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2]
    if crop.size == 0:
        return False, "empty_tile", {"uncovered_ink_ratio": 0.0}
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    # Local threshold is less sensitive to shaded paper.
    side = min(gray.shape)
    if side < 5:
        return False, "tiny_tile", {"uncovered_ink_ratio": 0.0}
    block = min(51, side if side % 2 else side-1)
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV, block, 12)
    covered = np.zeros_like(ink)
    for b in full_boxes:
        if not b.get("coordinate"):
            continue
        a,c,d,e = map(int,b["coordinate"])
        left,top,right,bottom = max(0,a-x1),max(0,c-y1),min(crop.shape[1],d-x1),min(crop.shape[0],e-y1)
        if right > left and bottom > top:
            covered[top:bottom,left:right] = 255
    total = int(np.count_nonzero(ink))
    residual = int(np.count_nonzero((ink>0)&(covered==0)))
    ratio = residual / max(1,total)
    metrics = {"uncovered_ink_ratio": ratio, "ink_pixels": total, "uncovered_ink_pixels": residual}
    if residual >= max(18, int(total*.075)):
        return True, "uncovered_ink", metrics
    return False, "full_pass_sufficient", metrics


def predict_layout_multiscale(
    model,
    image,
    output_dir,
    include_full=True,
    rows=2,
    cols=2,
    overlap=0.20,
    save_debug_tiles=True,
    adaptive=False,
):
    """
    Full-page + tiled PP-DocLayout detection.

    Lý do:
    PP-DocLayout có bước resize nội bộ. Chỉ upscale nguyên trang ở bên ngoài
    thường không làm chữ nhỏ lớn hơn trong tensor cuối cùng của model.
    Khi crop theo tile, chữ thực sự chiếm tỷ lệ lớn hơn so với input model,
    nên recall với title/text nhỏ thường tốt hơn.

    Tọa độ trả về ở hệ tọa độ của `image` truyền vào hàm này.
    """
    output_dir = Path(output_dir)
    debug_dir = output_dir / "layout_multiscale"
    debug_dir.mkdir(parents=True, exist_ok=True)

    all_boxes = []
    pass_report = []

    if include_full:
        full_path = debug_dir / "full.png"
        if not write_image(full_path, image):
            raise RuntimeError(f"Không thể lưu full layout image: {full_path}")

        output = model.predict(
            str(full_path),
            batch_size=1,
            layout_nms=True,
        )
        boxes = _extract_boxes_from_prediction(
            output,
            offset_x=0,
            offset_y=0,
            source="full",
        )
        all_boxes.extend(boxes)
        pass_report.append({
            "source": "full",
            "bbox": [0, 0, image.shape[1], image.shape[0]],
            "boxes": len(boxes),
        })
        print(f"  [LAYOUT FULL] boxes={len(boxes)}")

    tiles = _build_tiles(
        image.shape,
        rows=rows,
        cols=cols,
        overlap=overlap,
    )

    full_boxes = list(all_boxes)
    for tile_index, tile in enumerate(tiles, 1):
        x1, y1, x2, y2 = tile["bbox"]
        source = f"tile_r{tile['row']}_c{tile['col']}"
        if adaptive and include_full:
            needed, reason, metrics = _tile_refinement_reason(image, tile["bbox"], full_boxes)
            if not needed:
                pass_report.append({"source":source,"bbox":tile["bbox"],"skipped":True,"reason":reason,**metrics})
                continue
        crop = image[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        tile_name = (
            f"tile_{tile_index:02d}_"
            f"r{tile['row']}_c{tile['col']}.png"
        )
        tile_path = debug_dir / tile_name

        # Dùng file path để tương thích với cách main hiện tại gọi Paddle.
        if not write_image(tile_path, crop):
            raise RuntimeError(f"Không thể lưu tile: {tile_path}")

        output = model.predict(
            str(tile_path),
            batch_size=1,
            layout_nms=True,
        )

        boxes = _extract_boxes_from_prediction(
            output,
            offset_x=x1,
            offset_y=y1,
            source=f"tile_r{tile['row']}_c{tile['col']}",
        )

        # Record seam clipping. A partial tile prediction can still represent
        # real missed text, so do not silently discard it.
        for box in boxes:
            a,b,c,d = box["coordinate"]
            box["tile_bbox"] = list(tile["bbox"])
            box["touches_internal_seam"] = bool(
                (x1>0 and a<=x1+2) or (y1>0 and b<=y1+2)
                or (x2<image.shape[1] and c>=x2-2) or (y2<image.shape[0] and d>=y2-2))
        all_boxes.extend(boxes)
        pass_report.append({
            "source": f"tile_r{tile['row']}_c{tile['col']}",
            "bbox": [x1, y1, x2, y2],
            "boxes": len(boxes),
        })

        print(
            f"  [LAYOUT TILE {tile['row']},{tile['col']}] "
            f"bbox={[x1, y1, x2, y2]} boxes={len(boxes)}"
        )

        if not save_debug_tiles:
            try:
                tile_path.unlink()
            except OSError:
                pass

    report = {
        "image_size": {
            "width": image.shape[1],
            "height": image.shape[0],
        },
        "include_full": bool(include_full),
        "adaptive": bool(adaptive),
        "rows": int(rows),
        "cols": int(cols),
        "overlap": float(overlap),
        "raw_box_count": len(all_boxes),
        "passes": pass_report,
    }

    write_debug_json(debug_dir / "multiscale_report.json", report)

    return all_boxes
