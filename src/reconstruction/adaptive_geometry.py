"""V21: conservative physical-page geometry for editable Word flow.
No text content, document template, or fixed keyword rules.
"""
from __future__ import annotations
from dataclasses import dataclass
from statistics import median
import math

PT_PER_MM = 72.0 / 25.4


@dataclass(frozen=True)
class PageGeometry:
    sx_pt: float
    sy_pt: float
    margin_left_mm: float
    margin_right_mm: float
    margin_top_mm: float
    margin_bottom_mm: float
    reliable_lines: int
    source_bottom_ratio: float

    def as_dict(self):
        return dict(self.__dict__)


def estimate_page_geometry(items, ink, width, height, page_width_mm, page_height_mm):
    """Only use physical mapping on plausible page-shaped images with real
    line ink evidence. Retain V20 when page boundaries/geometry are uncertain.
    """
    if min(width, height) <= 0:
        return None
    if abs((width / height) / (page_width_mm / page_height_mm) - 1) > .12:
        return None
    reliable = []
    for item in items:
        g=ink.get(id(item), {})
        b=g.get("bbox")
        gh=g.get("glyph_height")
        if b and gh and 5 <= gh <= height * .06 and b[2]-b[0] >= width * .12:
            reliable.append(b)
    if len(reliable)<6:
        return None
    bounds=[]
    for item in items:
        b=ink.get(id(item),{}).get("bbox",item.bbox)
        if len(b)==4 and all(math.isfinite(float(v)) for v in b) and b[2]>b[0] and b[3]>b[1]:
            bounds.append(b)
    if not bounds:
        return None
    left=max(0, min(b[0] for b in bounds))
    right=min(width, max(b[2] for b in bounds))
    top=max(0,min(b[1] for b in bounds))
    bottom=min(height,max(b[3] for b in bounds))
    if right-left < width*.5 or bottom-top < height*.15:
        return None
    # Do not risk enforcing source heights on edge-clipped or packed pages.
    # Such inputs retain the proven compact V20 layout.
    if bottom>height*.94 or left<width*.008 or right>width*.992:
        return None
    sx=page_width_mm*PT_PER_MM/width
    sy=page_height_mm*PT_PER_MM/height
    # Leave a little room for glyph side bearings and line ascenders.
    lm=max(1.,min(35.,left/width*page_width_mm-1.2))
    rm=max(1.,min(35.,(width-right)/width*page_width_mm-1.2))
    tm=max(2.,min(35.,top/height*page_height_mm-1.7))
    # Keep body editable without forcing a huge source whitespace as bottom margin.
    bm=max(6.,min(15.,(height-bottom)/height*page_height_mm*.65))
    return PageGeometry(sx,sy,lm,rm,tm,bm,len(reliable),bottom/height)


def median_pitch_pt(bboxes, sy_pt, font_pt, fallback=None):
    """Estimate vertical baseline distance of physical source rows.
    The floor is intentionally conservative. AT_LEAST is used by renderer.
    """
    gaps=[(b[1]-a[1])*sy_pt for a,b in zip(bboxes,bboxes[1:])]
    good=[v for v in gaps if font_pt*.83 <= v <= font_pt*2.15]
    if good:
        pitch=float(median(good))
    else:
        pitch=fallback if fallback is not None else font_pt*1.25
    return max(font_pt*1.05,min(font_pt*1.85,pitch))


def source_gap_pt(top, previous_bottom, sy_pt, top_margin_mm, font_pt):
    """Whitespace between ink bounds, subtract ordinary line-box whitespace."""
    origin=(top_margin_mm*PT_PER_MM/sy_pt) if previous_bottom is None else previous_bottom
    raw=max(0.,(top-origin)*sy_pt)
    return max(0.,min(120.,raw-font_pt*.21))
