from __future__ import annotations

from typing import Any


TEXT_FAMILY = {
    "doc_title",
    "paragraph_title",
    "text",
    "figure_title",
    "vision_title",
    "header",
    "footer",
    "footnote",
    "aside_text",
    "number",
    "formula_number",
}

PROCESSABLE_LABELS = TEXT_FAMILY | {
    "formula",
    "table",
    "vision",
    "image",
    "chart",
    "flowchart",
    "figure",
    "seal",
}

ALIASES = {
    "document_title": "doc_title",
    "document-title": "doc_title",
    "doc_title_labels": "doc_title",

    "paragraph-title": "paragraph_title",
    "paragraph_title_labels": "paragraph_title",
    "abstract_title": "paragraph_title",
    "reference_title": "paragraph_title",
    "content_title": "paragraph_title",

    "text_labels": "text",

    "vision_title_labels": "vision_title",
    "figure_table_chart_title": "vision_title",
    "table_title": "vision_title",
    "chart_title": "vision_title",
    "figure_title": "figure_title",

    "vision_labels": "vision",
    "title": "doc_title",
    "heading": "paragraph_title",
    "caption": "vision_title",
    "header_image": "image",
    "footer_image": "image",
    "signature": "image",
    "seal": "image",
    "figure": "image",
    "chart": "image",
    "flowchart": "image",
    "page_number": "number",
}

LABEL_PRIORITY = {
    "doc_title": 100,
    "paragraph_title": 90,
    "figure_title": 82,
    "vision_title": 80,
    "header": 72,
    "footer": 72,
    "footnote": 72,
    "number": 68,
    "formula_number": 68,
    "text": 50,
    "aside_text": 45,
    "formula": 40,
    "table": 30,
}


def canonicalize_label(value: Any) -> str:
    label = str(value or "").strip().lower()
    return ALIASES.get(label, label)


def effective_label(box: dict[str, Any]) -> str:
    """
    Quy tắc V3:
    - Nếu raw Paddle label đã là nhãn nội bộ hợp lệ (doc_title, text, formula...),
      ưu tiên raw label.
    - Chỉ dùng normalized_label khi raw label không phải nhãn xử lý trực tiếp.

    Lý do: visualized của bản trước vẫn còn raw `doc_title` nhưng không sinh
    doc_title_line, chứng tỏ normalized label có thể đang chuyển nó sang một
    giá trị khác TEXT_LABELS.
    """
    raw = canonicalize_label(box.get("label"))
    normalized = canonicalize_label(box.get("normalized_label"))

    if raw in PROCESSABLE_LABELS:
        return raw
    if normalized in PROCESSABLE_LABELS:
        return normalized
    return normalized or raw


def force_effective_labels(boxes):
    """
    Ghi lại normalized_label bằng effective label để mọi module phía sau
    (main, layout_builder, docx_rebuilder) nhìn cùng một label.
    """
    result = []
    for source in boxes or []:
        box = dict(source)
        label = effective_label(box)
        if label:
            box["normalized_label"] = label
        result.append(box)
    return result


def bbox_area(bbox) -> float:
    if not bbox or len(bbox) < 4:
        return 0.0
    x1, y1, x2, y2 = map(float, bbox[:4])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def bbox_intersection(a, b) -> float:
    ax1, ay1, ax2, ay2 = map(float, a[:4])
    bx1, by1, bx2, by2 = map(float, b[:4])

    x1 = max(ax1, bx1)
    y1 = max(ay1, by1)
    x2 = min(ax2, bx2)
    y2 = min(ay2, by2)

    if x2 <= x1 or y2 <= y1:
        return 0.0
    return (x2 - x1) * (y2 - y1)


VISUAL_FAMILY = {"vision", "image", "chart", "flowchart", "figure", "seal"}
PROTECTED_FAMILY = VISUAL_FAMILY | {"formula", "table"}


def coverage_of(candidate, container) -> float:
    return bbox_intersection(candidate, container) / max(1.0, bbox_area(candidate))


def bbox_iou(a, b) -> float:
    inter = bbox_intersection(a, b)
    if inter <= 0:
        return 0.0
    aa = bbox_area(a)
    ba = bbox_area(b)
    return inter / max(1.0, aa + ba - inter)


def bbox_min_coverage(a, b) -> float:
    inter = bbox_intersection(a, b)
    if inter <= 0:
        return 0.0
    aa = bbox_area(a)
    ba = bbox_area(b)
    return inter / max(1.0, min(aa, ba))


def bbox_area_ratio(a, b) -> float:
    aa = max(1.0, bbox_area(a))
    ba = max(1.0, bbox_area(b))
    return max(aa, ba) / min(aa, ba)


def vertical_overlap_min(a, b) -> float:
    ay1, ay2 = float(a[1]), float(a[3])
    by1, by2 = float(b[1]), float(b[3])

    inter = max(0.0, min(ay2, by2) - max(ay1, by1))
    ah = max(1.0, ay2 - ay1)
    bh = max(1.0, by2 - by1)
    return inter / min(ah, bh)


def horizontal_overlap_min(a, b) -> float:
    ax1, ax2 = float(a[0]), float(a[2])
    bx1, bx2 = float(b[0]), float(b[2])

    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    aw = max(1.0, ax2 - ax1)
    bw = max(1.0, bx2 - bx1)
    return inter / min(aw, bw)


def center_y_distance_ratio(a, b) -> float:
    ah = max(1.0, float(a[3]) - float(a[1]))
    bh = max(1.0, float(b[3]) - float(b[1]))
    ac = (float(a[1]) + float(a[3])) / 2.0
    bc = (float(b[1]) + float(b[3])) / 2.0
    return abs(ac - bc) / max(ah, bh)


def _quality_key(box):
    label = effective_label(box)
    return (
        LABEL_PRIORITY.get(label, 0),
        float(box.get("score") or 0.0),
        1 if str(box.get("detect_source") or "").startswith("full") else 0,
        bbox_area(box.get("coordinate")),
    )


def _same_line_geometry(a, b, strict=False) -> bool:
    """
    Dùng cho text line / title line.

    strict=False cố tình mạnh hơn bản cũ vì OCR của 2 pass có thể khác text,
    nhưng geometry vẫn cho thấy chúng là cùng một dòng.
    """
    ab = a.get("coordinate")
    bb = b.get("coordinate")
    if not ab or not bb:
        return False

    iou = bbox_iou(ab, bb)
    v = vertical_overlap_min(ab, bb)
    h = horizontal_overlap_min(ab, bb)
    area_ratio = bbox_area_ratio(ab, bb)
    cy = center_y_distance_ratio(ab, bb)

    if iou >= (0.58 if strict else 0.42):
        return True

    if (
        v >= (0.86 if strict else 0.74)
        and h >= (0.86 if strict else 0.68)
        and area_ratio <= (1.8 if strict else 2.6)
        and cy <= (0.22 if strict else 0.38)
    ):
        return True

    return False


def merge_multiscale_recovery(boxes):
    """
    Full page là base.
    Tile chỉ đóng vai trò RECOVERY, không union mù quáng.

    - generic tile text nằm trong full text -> bỏ tile.
    - tile doc_title/paragraph_title có thể được giữ để cứu semantic title.
    - duplicate formula/table -> bỏ tile.
    """
    boxes = force_effective_labels(boxes)

    full = [
        b for b in boxes
        if str(b.get("detect_source") or "").startswith("full")
    ]
    tiles = [
        b for b in boxes
        if not str(b.get("detect_source") or "").startswith("full")
    ]

    accepted = list(full)
    removed = []

    tiles.sort(key=_quality_key, reverse=True)

    for candidate in tiles:
        cb = candidate.get("coordinate")
        clabel = effective_label(candidate)
        if not cb:
            continue

        drop_reason = None
        matched = None

        for existing in accepted:
            eb = existing.get("coordinate")
            elabel = effective_label(existing)
            if not eb:
                continue

            # Text family
            if clabel in TEXT_FAMILY and elabel in TEXT_FAMILY:
                coverage = bbox_min_coverage(cb, eb)
                iou = bbox_iou(cb, eb)
                v = vertical_overlap_min(cb, eb)
                h = horizontal_overlap_min(cb, eb)

                # Cùng line gần như chắc chắn.
                if _same_line_geometry(candidate, existing, strict=False):
                    # Nếu tile có semantic mạnh hơn (paragraph_title/doc_title),
                    # giữ candidate và để final-line cleanup chọn semantic tốt hơn.
                    if LABEL_PRIORITY.get(clabel, 0) > LABEL_PRIORITY.get(elabel, 0):
                        continue
                    drop_reason = "tile_duplicate_text_line"
                    matched = existing
                    break

                # Generic tile text nằm gần trọn trong full text block lớn:
                # không thêm nó, vì full block sẽ được TextLineSplitter tách dòng.
                if (
                    clabel in {"text", "aside_text"}
                    and elabel in TEXT_FAMILY
                    and coverage_of(cb, eb) >= 0.88
                    and v >= 0.72
                ):
                    drop_reason = "tile_text_inside_full_block"
                    matched = existing
                    break

                # Cùng vùng khá mạnh dù kích thước hơi khác.
                if iou >= 0.36 and v >= 0.70 and h >= 0.55:
                    if LABEL_PRIORITY.get(clabel, 0) <= LABEL_PRIORITY.get(elabel, 0):
                        drop_reason = "tile_text_overlap_full"
                        matched = existing
                        break

            # Do not produce separate text inside an already preserved visual.
            # Table text must remain available to the borderless table analyser.
            elif clabel in TEXT_FAMILY and elabel in VISUAL_FAMILY:
                if coverage_of(cb, eb) >= .93:
                    drop_reason = "tile_text_owned_by_visual"
                    matched = existing
                    break
            elif clabel in VISUAL_FAMILY and elabel in VISUAL_FAMILY:
                if bbox_iou(cb, eb) >= .55 or coverage_of(cb, eb) >= .94:
                    drop_reason = "tile_duplicate_visual"
                    matched = existing
                    break

            # Formula duplicates
            elif clabel == "formula" and elabel == "formula":
                if (
                    bbox_iou(cb, eb) >= 0.35
                    or bbox_min_coverage(cb, eb) >= 0.86
                ):
                    drop_reason = "tile_duplicate_formula"
                    matched = existing
                    break

            # Table duplicates
            elif clabel == "table" and elabel == "table":
                if (
                    bbox_iou(cb, eb) >= 0.42
                    or bbox_min_coverage(cb, eb) >= 0.88
                ):
                    drop_reason = "tile_duplicate_table"
                    matched = existing
                    break

        if drop_reason is None:
            accepted.append(candidate)
        else:
            removed.append({
                "reason": drop_reason,
                "removed_label": clabel,
                "removed_bbox": cb,
                "removed_source": candidate.get("detect_source"),
                "kept_label": effective_label(matched or {}),
                "kept_bbox": (matched or {}).get("coordinate"),
                "kept_source": (matched or {}).get("detect_source"),
            })

    accepted.sort(
        key=lambda b: (
            (b.get("coordinate") or [0, 0, 0, 0])[1],
            (b.get("coordinate") or [0, 0, 0, 0])[0],
        )
    )

    return accepted, removed


def resolve_layout_overlaps(boxes):
    """
    Cleanup nhẹ sau recovery merge.

    Chỉ loại duplicate gần như chắc chắn.
    Không loại specialized title nằm trong một text paragraph lớn.
    """
    boxes = force_effective_labels(boxes)
    ordered = sorted(boxes, key=_quality_key, reverse=True)

    kept = []
    removed = []

    for candidate in ordered:
        clabel = effective_label(candidate)
        cb = candidate.get("coordinate")
        duplicate = None
        reason = None

        for existing in kept:
            elabel = effective_label(existing)
            eb = existing.get("coordinate")
            if not cb or not eb:
                continue

            if clabel in TEXT_FAMILY and elabel in TEXT_FAMILY:
                if _same_line_geometry(candidate, existing, strict=True):
                    duplicate = existing
                    reason = "strict_text_duplicate"
                    break

            elif clabel == "formula" and elabel == "formula":
                if (
                    bbox_iou(cb, eb) >= 0.48
                    or (
                        bbox_min_coverage(cb, eb) >= 0.92
                        and bbox_area_ratio(cb, eb) <= 3.5
                    )
                ):
                    duplicate = existing
                    reason = "strict_formula_duplicate"
                    break

        if duplicate is None:
            kept.append(candidate)
        else:
            removed.append({
                "reason": reason,
                "removed_label": clabel,
                "removed_bbox": cb,
                "removed_source": candidate.get("detect_source"),
                "kept_label": effective_label(duplicate),
                "kept_bbox": duplicate.get("coordinate"),
                "kept_source": duplicate.get("detect_source"),
            })

    kept.sort(
        key=lambda b: (
            (b.get("coordinate") or [0, 0, 0, 0])[1],
            (b.get("coordinate") or [0, 0, 0, 0])[0],
        )
    )
    return kept, removed


def _line_is_formula_only(box):
    segments = box.get("segments") or []
    if not segments:
        return False

    has_formula = any(
        str(s.get("type") or "").lower() == "formula"
        for s in segments
    )
    has_text = any(
        str(s.get("type") or "").lower() == "text"
        and str(s.get("text") or "").strip()
        for s in segments
    )
    return has_formula and not has_text


def _formula_segment_count(box) -> int:
    return sum(
        1
        for seg in (box.get("segments") or [])
        if str(seg.get("type") or "").lower() == "formula"
        and str(seg.get("latex") or "").strip()
    )


def _copy_stronger_semantic_label(target, other):
    """Keep the stronger title/text label without replacing richer segments."""
    tlabel = effective_label(target)
    olabel = effective_label(other)
    if LABEL_PRIORITY.get(olabel, 0) > LABEL_PRIORITY.get(tlabel, 0):
        # At this late stage effective_label() still gives precedence to the raw
        # label, so promote both fields.
        target["label"] = olabel
        target["normalized_label"] = olabel
        sub = str(target.get("sub_label") or "")
        if sub:
            suffix = sub.split("_line_", 1)[1] if "_line_" in sub else "1"
            target["sub_label"] = f"{olabel}_line_{suffix}"


def deduplicate_final_text_lines(boxes):
    """
    Cleanup mạnh ở LINE LEVEL sau TextLineSplitter/VietOCR.

    Đây là nơi phù hợp nhất để loại:
      full text block -> line A
      tile paragraph_title -> line A
    vì lúc này cả hai đã có bbox line thực sự.

    Không yêu cầu OCR text giống nhau; geometry đủ mạnh là duplicate.
    """
    candidates = []
    passthrough = []

    for box in boxes or []:
        label = effective_label(box)
        if (
            box.get("sub_label")
            and label in TEXT_FAMILY
            and box.get("coordinate")
        ):
            candidates.append(box)
        else:
            passthrough.append(box)

    candidates.sort(key=_quality_key, reverse=True)

    kept = []
    removed = []

    for candidate in candidates:
        duplicate = None

        for existing in kept:
            # formula-only line chỉ so với formula-only line
            if _line_is_formula_only(candidate) != _line_is_formula_only(existing):
                continue

            if _same_line_geometry(candidate, existing, strict=False):
                duplicate = existing
                break

        if duplicate is None:
            kept.append(candidate)
        else:
            # Never let line-level de-duplication throw away inline math. A
            # semantic title tile can overlap a fuller text line; preserve the
            # line with more formula segments and copy the stronger label onto it.
            cand_formula = _formula_segment_count(candidate)
            kept_formula = _formula_segment_count(duplicate)
            removed_box = candidate
            kept_box = duplicate

            if cand_formula > kept_formula:
                idx = kept.index(duplicate)
                replacement = dict(candidate)
                _copy_stronger_semantic_label(replacement, duplicate)
                kept[idx] = replacement
                removed_box = duplicate
                kept_box = replacement
            else:
                _copy_stronger_semantic_label(duplicate, candidate)

            removed.append({
                "reason": "final_same_line_geometry",
                "removed_label": effective_label(removed_box),
                "removed_bbox": removed_box.get("coordinate"),
                "removed_text": removed_box.get("text", ""),
                "removed_source": removed_box.get("detect_source"),
                "kept_label": effective_label(kept_box),
                "kept_bbox": kept_box.get("coordinate"),
                "kept_text": kept_box.get("text", ""),
                "kept_source": kept_box.get("detect_source"),
            })

    result = passthrough + kept
    result = force_effective_labels(result)
    result.sort(
        key=lambda b: (
            (b.get("coordinate") or [0, 0, 0, 0])[1],
            (b.get("coordinate") or [0, 0, 0, 0])[0],
        )
    )
    return result, removed
