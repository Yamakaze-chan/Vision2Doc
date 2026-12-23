"""Layout refinement and diagnostics (no model dependency).

This module is the boundary between detector output and the existing mixed OCR.
Keep raw predictions and rejection reasons so thresholds can be benchmarked.
"""
from __future__ import annotations
import math
from pathlib import Path
import cv2
from .layout_cleanup import (
    effective_label, VISUAL_FAMILY, coverage_of,
    force_effective_labels, merge_multiscale_recovery, resolve_layout_overlaps,
)


def sanitize_boxes(boxes, shape):
    """Clip only to the actual working image; reject non-finite/empty bboxes."""
    h, w = shape[:2]
    valid, rejected = [], []
    for source in boxes:
        try:
            coords = [float(x) for x in source["coordinate"]]
            if len(coords) != 4 or not all(math.isfinite(x) for x in coords):
                raise ValueError("invalid_coordinates")
            x1, y1, x2, y2 = coords
            clipped = [
                max(0, min(w, math.floor(x1))), max(0, min(h, math.floor(y1))),
                max(0, min(w, math.ceil(x2))), max(0, min(h, math.ceil(y2))),
            ]
            if clipped[2] - clipped[0] < 2 or clipped[3] - clipped[1] < 2:
                raise ValueError("empty_or_tiny_box")
            score = float(source.get("score", 0) or 0)
            if not math.isfinite(score):
                raise ValueError("invalid_score")
        except (KeyError, ValueError, TypeError, OverflowError) as exc:
            rejected.append({"reason": str(exc), "label": str(source.get("label")), "coordinate": str(source.get("coordinate"))})
            continue
        valid.append({**source, "coordinate": clipped, "score": score})
    return valid, rejected


def refine_layout(boxes, shape):
    valid, invalid = sanitize_boxes(boxes, shape)
    valid = force_effective_labels(valid)
    merged, tile_removed = merge_multiscale_recovery(valid)
    refined, overlap_removed = resolve_layout_overlaps(merged)
    # A formula fully inside an accepted visual crop would be duplicated by
    # Formula OCR. Preserve that crop instead; partial intersections stay.
    final = []
    for box in refined:
        owner = conflicting_visual_owner(box["coordinate"], refined) if effective_label(box) == "formula" else None
        if owner is None:
            final.append(box)
        else:
            overlap_removed.append({"reason":"formula_owned_by_visual","removed_bbox":box["coordinate"],
                                    "kept_bbox":owner["coordinate"],"removed_label":"formula"})
    refined = final
    return force_effective_labels(refined), {
        "invalid": invalid, "tile_removed": tile_removed, "overlap_removed": overlap_removed,
        "raw_count": len(boxes), "valid_count": len(valid), "merged_count": len(merged), "refined_count": len(refined),
    }


def conflicting_visual_owner(bbox, boxes, min_coverage=.92):
    """Image crops already contain their pixels. Do not OCR the same region
    as a separate text line. Partial overlaps remain eligible (e.g. a caption).
    """
    for obj in boxes:
        if effective_label(obj) not in VISUAL_FAMILY or not obj.get("coordinate"):
            continue
        if coverage_of(bbox, obj["coordinate"]) >= min_coverage:
            return obj
    return None


def write_layout_diagnostics(image, boxes, path, numbered=False):
    canvas = image.copy()
    h, w = canvas.shape[:2]
    scale = max(.4, min(.8, h / 2400))
    thickness = max(1, round(h / 1000))
    palette = {"text": (55, 150, 20), "table": (200, 110, 0),
               "formula": (180, 30, 180), "doc_title": (10, 60, 220),
               "paragraph_title": (20, 130, 240), "image": (220, 100, 30)}
    for i, box in enumerate(boxes, 1):
        try:
            x1, y1, x2, y2 = map(int, box["coordinate"])
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        label = effective_label(box)
        color = palette.get(label, (100, 100, 100))
        cv2.rectangle(canvas, (x1,y1), (min(w-1,x2),min(h-1,y2)), color, thickness)
        text = f"{i}: {label}" if numbered else f"{label} {float(box.get('score',0)):.2f}"
        cv2.putText(canvas, text, (max(0,x1), max(12,y1-4)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    path = Path(path)
    if not cv2.imwrite(str(path), canvas):
        raise IOError(f"Cannot write layout debug image: {path}")
