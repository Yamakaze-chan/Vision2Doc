"""Conservative editable paragraph grouping from physical text rows."""
from __future__ import annotations
import re
from statistics import median
from src.core.text_row_geometry import ink_geometry

_LIST = re.compile(r"^\s*(?:[-•–—]|\(?\d+[.)]|[A-Za-z][.)])\s+")


def line_text(item):
    return " ".join(str(b.text or "") for b in item.line.blocks if b.kind=="text").strip() if item.line else ""


def region_key(item):
    if item.kind != "line" or not item.line:
        return None
    sources=[b.source for b in item.line.blocks if b.source]
    ids={s.get("region_id") for s in sources if s.get("region_id") is not None}
    if len(ids)==1:
        return ("explicit",next(iter(ids)))
    if len(ids)>1 or not sources:
        return None
    # Legacy V15 debug: detector score and parent's unchanged X extent survived
    # every line of one region. No cross-region joins if evidence is absent.
    s=sources[0]
    if s.get("sub_label") and "_line_" in s["sub_label"] and s.get("score") and s.get("coordinate"):
        return ("legacy",s.get("detect_source"),s.get("label"),s["score"],s["coordinate"][0],s["coordinate"][2])
    return None


def plain_line(item):
    return (item.kind=="line" and item.line and item.line.blocks
            and all(b.kind=="text" and b.label=="text" for b in item.line.blocks))


def get_line_geometry(image, items):
    result={}
    for item in items:
        if not plain_line(item) and (item.kind!="line" or not item.line):
            continue
        if item.line and all(b.kind=="text" for b in item.line.blocks):
            result[id(item)]=ink_geometry(image,item.bbox) or {"bbox":list(item.bbox),"glyph_height":None}
    return result


def paragraph_groups(items, geometry, image_width):
    """Yield sequential lists, joining only broad, ordinary text regions.

    Formula lines, tables, visual blocks, list items and narrow/ambiguous
    regions retain the previous line-flow behavior.
    """
    out=[];i=0
    while i<len(items):
        first=items[i];key=region_key(first)
        if not plain_line(first) or key is None:
            out.append([first]);i+=1;continue
        run=[first];j=i+1
        while j<len(items) and plain_line(items[j]) and region_key(items[j])==key:
            run.append(items[j]);j+=1
        if len(run)<2:
            out.append(run);i=j;continue
        bounds=[geometry.get(id(x),{}).get("bbox",x.bbox) for x in run]
        span=max(b[2] for b in bounds)-min(b[0] for b in bounds)
        heights=[max(1,x.bbox[3]-x.bbox[1]) for x in run]
        typical=median(heights)
        if span<image_width*.60 or any(_LIST.match(line_text(x)) for x in run):
            out.extend([x] for x in run);i=j;continue
        # Line starts should line up except for an intentional first indent.
        left=median([b[0] for b in bounds[1:]])
        current=[run[0]]
        for k in range(1,len(run)):
            prev,cur=run[k-1],run[k]
            a,b=bounds[k-1],bounds[k]
            gap=cur.bbox[1]-prev.bbox[3]
            prev_fraction=(a[2]-a[0])/max(1,span)
            indent=b[0]-left
            # A short final line followed by another line generally begins a
            # new paragraph. New indent, list text, or large whitespace also
            # separates paragraphs; never rely on punctuation alone.
            if gap>typical*.85 or prev_fraction<.56 or abs(indent)>max(typical*1.45,image_width*.045):
                out.append(current);current=[cur]
            else:
                current.append(cur)
        out.append(current);i=j
    return out
