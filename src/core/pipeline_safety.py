"""Safe diagnostics and bounds shared by the OCR pipeline (V20)."""
import json
import math
from pathlib import Path

import numpy as np


def json_default(value):
    """Preserve numeric/boolean types when exporting NumPy model results."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.str_):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def run_diagnostic(name, func, *args, **kwargs):
    """Diagnostics are best effort; never mask a real OCR/Word error."""
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        print(f"  [DEBUG WARNING] {name}: {type(exc).__name__}: {exc}")
        return None


def write_debug_json(path, payload, indent=2):
    path = Path(path)
    def write():
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=indent, default=json_default),
            encoding="utf-8",
        )
    return run_diagnostic(path.name, write)


def valid_bbox(bbox, width, height):
    """Return an image-clipped positive-area xyxy rectangle, or None.

    Coordinates use half-open crop bounds. Inverted or zero-area boxes are
    not silently swapped, since that can OCR content from a neighboring cell.
    """
    try:
        if len(bbox) != 4:
            return None
        a, b, c, d = (float(v) for v in bbox)
        if not all(math.isfinite(v) for v in (a, b, c, d)):
            return None
        if c <= a or d <= b:
            return None
        x1, y1 = max(0, math.floor(a)), max(0, math.floor(b))
        x2, y2 = min(int(width), math.ceil(c)), min(int(height), math.ceil(d))
        if x2 <= x1 or y2 <= y1:
            return None
        return [x1, y1, x2, y2]
    except (TypeError, ValueError, OverflowError):
        return None


def inset_cell_bbox(x1, y1, x2, y2, padding):
    """Limit padding on each axis so a narrow real grid cell stays nonempty."""
    x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"Invalid table grid cell: {(x1, y1, x2, y2)}")
    p = max(0, int(padding))
    px = min(p, (x2 - x1 - 1) // 2)
    py = min(p, (y2 - y1 - 1) // 2)
    return (x1 + px, y1 + py, x2 - px, y2 - py)
