"""V22: conservative, image-based repairs BEFORE text OCR.

No string rewriting, language dictionaries or assumed document template.
The original source pixels, not a concatenated transcription, are sent to
the OCR reader. Requires only NumPy (already a pipeline dependency).
"""
from __future__ import annotations

import numpy as np
from .pipeline_safety import valid_bbox

PLAIN_LABELS = frozenset({"text", "paragraph_title", "doc_title", "figure_title",
                          "vision_title", "header", "footer", "footnote", "aside_text"})
# Any other label may own protected pixels (table, image, equation, seal,
# page numbers, unknown regions); don't expand a text crop through it.


def _gray(image):
    if image.ndim == 2:
        return image
    # Working images are OpenCV BGR. Integer luminance avoids float copies.
    b, g, r = (image[..., i].astype(np.uint16) for i in range(3))
    return ((29*b + 150*g + 77*r) >> 8).astype(np.uint8)


def _label(obj):
    return str(obj.get("normalized_label") or obj.get("label") or "").lower()


def _area(b):
    return max(0, b[2]-b[0])*max(0, b[3]-b[1])


def _inter(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def _union(a, b):
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _mask(gray, box):
    x1, y1, x2, y2 = box
    return gray[y1:y2, x1:x2] < 190


def _ink_stats(gray, b):
    m = _mask(gray, b)
    ys, xs = np.nonzero(m)
    if not len(xs):
        return None
    return {"bbox": [b[0]+int(xs.min()), b[1]+int(ys.min()),
                     b[0]+int(xs.max())+1, b[1]+int(ys.max())+1],
            "density": float(m.mean()), "active_columns": m.any(axis=0),
            "pixel_count": int(len(xs))}


def _overlap_x(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0]))


def _same_row(a,b):
    ha, hb = a[3]-a[1], b[3]-b[1]
    if min(ha,hb) <= 0:
        return False
    yover = max(0, min(a[3],b[3])-max(a[1],b[1]))
    return yover >= .78*min(ha,hb) and abs((a[1]+a[3]-b[1]-b[3])/2) <= .26*max(ha,hb)


def _accent_pair(gray, a, b):
    """A sparse detached strip immediately next to a much taller glyph band.

    Preserve both pieces in a single crop, never discard marks or OCR them
    as separate words. Compare fill relative to the body, not globally fixed
    glyph dimensions. Require evidence of alignment along X.
    """
    ha, hb = a[3]-a[1], b[3]-b[1]
    short, body = (a,b) if ha<=hb else (b,a)
    sh, bh = min(ha,hb), max(ha,hb)
    if bh < 10 or sh > .52*bh or sh < 2:
        return None
    if not -2 <= b[1]-a[3] <= max(2, round(.12*bh)):
        return None
    if _overlap_x(a,b) < .80*min(a[2]-a[0],b[2]-b[0]):
        return None
    ss, bs = _ink_stats(gray,short), _ink_stats(gray,body)
    if not ss or not bs or bs["density"] < .085:
        return None
    if ss["density"] > min(.14, .30*bs["density"]):
        return None
    if ss["pixel_count"] > .18*bs["pixel_count"]:
        return None
    if (bs["bbox"][3]-bs["bbox"][1]) < .65*bh:
        return None
    # Most mark-bearing columns are under/over the real glyphs (allow a
    # small horizontal offset for accents and slight perspective).
    mark_x = np.flatnonzero(ss["active_columns"]) + short[0]
    body_x = np.flatnonzero(bs["active_columns"]) + body[0]
    if len(mark_x)<2 or len(body_x)<4:
        return None
    # A real, short centered page number/footnote is not a distributed
    # mark strip. Conservative: leave a single isolated mark alone.
    mark_span=int(mark_x[-1]-mark_x[0]+1)
    body_span=int(body_x[-1]-body_x[0]+1)
    if mark_span < .40*body_span or np.max(np.diff(mark_x)) < max(3,.30*bh):
        return None
    pos=np.searchsorted(body_x,mark_x)
    left=body_x[np.clip(pos-1,0,len(body_x)-1)]
    right=body_x[np.clip(pos,0,len(body_x)-1)]
    if np.mean(np.minimum(abs(mark_x-left),abs(mark_x-right)) <= max(2,round(.23*bh))) < .85:
        return None
    return _union(a,b), body


def repair_detached_bands(image, lines):
    """Join at most one adjacent sparse band at a time, within one region."""
    if len(lines)<2:
        return lines, []
    gray=_gray(image)
    h,w=gray.shape
    clean=[valid_bbox(b,w,h) for b in lines]
    clean=[b for b in clean if b is not None]
    out=[]; events=[]; i=0
    while i<len(clean):
        a=clean[i]
        if i+1<len(clean):
            b=clean[i+1]
            joined=_accent_pair(gray,a,b)
            if joined:
                merged,body=joined
                out.append(merged)
                events.append({"kind":"detached_mark_band", "inputs":[a,b],
                               "output":merged,"fallback":[body]})
                i+=2; continue
        out.append(a);i+=1
    return out, events


def repair_cell_splits(image, lines, cell_bbox):
    """Repair narrow glyphs cut through their actual strokes (e.g. a short
    numeric value). Do not join ordinary multi-line cells, or infer a value.
    Caller excludes cells carrying detected formulas.
    """
    if len(lines)!=2:
        return lines, []
    h,w=image.shape[:2]
    a,b=[valid_bbox(x,w,h) for x in lines]
    cell=valid_bbox(cell_bbox,w,h)
    if not a or not b or not cell or any(_inter(x,cell)!=_area(x) for x in (a,b)):
        return lines,[]
    orig_a,orig_b=a,b
    ox,oy,X,Y=cell
    gray=_gray(image[oy:Y,ox:X])
    a,b=([x[0]-ox,x[1]-oy,x[2]-ox,x[3]-oy] for x in (a,b))
    cell=[0,0,X-ox,Y-oy]
    # The boundary must touch, otherwise two actual lines remain separate.
    if not -1<=b[1]-a[3]<=1:
        return lines,[]
    sa,sb=_ink_stats(gray,a),_ink_stats(gray,b)
    if not sa or not sb:return lines,[]
    ta,tb=sa["bbox"],sb["bbox"]
    t=_union(ta,tb);th=t[3]-t[1];tw=t[2]-t[0]
    if th<8 or tw<3 or tw>4.0*th:
        return lines,[]
    if not (.30*th <= ta[3]-ta[1] <= .78*th and .23*th<=tb[3]-tb[1]<=.78*th):
        return lines,[]
    if _overlap_x(ta,tb)<.55*min(ta[2]-ta[0],tb[2]-tb[0]):
        return lines,[]
    x1,x2=max(ta[0],tb[0]),min(ta[2],tb[2])
    above=(gray[max(a[1],a[3]-2):a[3],x1:x2]<190).any(axis=0)
    below=(gray[b[1]:min(b[3],b[1]+2),x1:x2]<190).any(axis=0)
    # Pixel continuity through the cut, not merely similar row height.
    if np.count_nonzero(above & below)<max(2,round(.06*tw)):
        return lines,[]
    pad=max(2,round(th*.14))
    out=[max(cell[0],t[0]-pad),max(cell[1],t[1]-pad),
         min(cell[2],t[2]+pad),min(cell[3],t[3]+pad)]
    if _area(out)<1:return lines,[]
    out=[out[0]+ox,out[1]+oy,out[2]+ox,out[3]+oy]
    return [out],[{"kind":"connected_cell_glyph","inputs":[orig_a,orig_b],"output":out}]


def _protected(b, protected):
    # A union may not consume meaningful area of a protected region.
    return any(_inter(b,p) > max(2, .015*min(_area(b),_area(p))) for p in protected)


def _expand_at_seam(gray, line, obj, protected):
    h,w=gray.shape
    tile=valid_bbox(obj.get("tile_bbox"),w,h)
    if not obj.get("touches_internal_seam") or not tile or not str(obj.get("detect_source","")).startswith("tile"):
        return line
    if _label(obj) not in PLAIN_LABELS:
        return line
    x1,y1,x2,y2=line; lh=y2-y1
    if lh<8 or lh>h*.075 or x2-x1<1.2*lh:
        return line
    # Tile edges are known detector cuts, not guessed X positions.
    tol=max(3,round(.18*lh))
    sides=[]
    if tile[0]>0 and abs(x1-tile[0])<=tol:sides.append(("left",tile[0]))
    if tile[2]<w and abs(x2-tile[2])<=tol:sides.append(("right",tile[2]))
    if not sides or _protected(line,protected):
        return line
    pady=max(1,min(4,round(lh*.10)))
    ylo,yhi=max(0,y1-pady),min(h,y2+pady)
    ink=(gray[ylo:yhi,:]<190)
    # A dark/noisy band is not a reliable line projection.
    if float(ink.mean())>.42:return line
    active=np.flatnonzero(ink.sum(axis=0)>=max(2,round(lh*.06)))
    if not len(active):return line
    maxgap=max(4,round(lh*.62))
    cuts=np.flatnonzero(np.diff(active)>maxgap+1)+1
    runs=np.split(active,cuts)
    revised=list(line)
    for side,seam in sides:
        for run in runs:
            if len(run)<5 or run[0]>=seam or run[-1]<seam:continue
            # A real ink run must cross the tile edge with no wide gutter.
            if side=="left":
                if x1-run[0]<max(5,.45*lh) or run[-1]<x1+lh*.5:continue
                lo=max(0,int(run[0])-2);hi=x1
                trial=[lo,ylo,revised[2],yhi]
            else:
                if run[-1]+1-x2<max(5,.45*lh) or run[0]>x2-lh*.5:continue
                lo=x2;hi=min(w,int(run[-1])+3)
                trial=[revised[0],ylo,hi,yhi]
            if hi<=lo or _protected(trial,protected):continue
            outside=ink[:,lo:hi]
            if not .018<=float(outside.mean())<=.5:continue
            # Existing row is kept; add only the vertical extent supported
            # by new ink, not a fixed padded band on every line.
            ys=np.flatnonzero(outside.any(axis=1))
            if not len(ys):continue
            trial[1]=min(revised[1],ylo+int(ys[0]))
            trial[3]=max(revised[3],ylo+int(ys[-1])+1)
            if trial[3]-trial[1] > lh+2*pady:continue
            revised=trial
            break
    return revised


def repair_tiled_rows(image, layout_boxes, plans, formula_boxes=()):
    """Repair only lines split by known internal tile edges.

    plans maps 1-based region IDs to lists of already split boxes. Protect
    math/visual/table regions and preserve genuine neighboring columns.
    Redundant fragments with the same physical row are consolidated before
    OCR; source regions which weren't affected are not deduplicated here.
    """
    gray=_gray(image);h,w=gray.shape
    protected=[valid_bbox(b.get("coordinate"),w,h) for b in layout_boxes
               if _label(b) not in PLAIN_LABELS]
    protected += [valid_bbox(b,w,h) for b in formula_boxes]
    protected=[p for p in protected if p]
    records=[]
    for region,lines in plans.items():
        obj=layout_boxes[region-1]
        for n,b in enumerate(lines):
            old=valid_bbox(b,w,h)
            if old is None:continue
            new=_expand_at_seam(gray,old,obj,protected)
            records.append({"region":region,"index":n,"old":old,"new":new,
                            "changed":new!=old,"obj":obj,"removed":False,"parts":[old]})
    if not any(r["changed"] for r in records):
        return {r: [b for b in ls] for r,ls in plans.items()}, [], {}
    # If an expanded line would reach a detected disjoint companion region
    # that did NOT overlap the original, keep the original. This avoids
    # swallowing real columns, e.g. narrow gutter newspaper layouts.
    for a in records:
        if not a["changed"]:continue
        for b in records:
            if a is b or a["region"]==b["region"] or not _same_row(a["new"],b["old"]):continue
            if _overlap_x(a["old"],b["old"])<=0 and _overlap_x(a["new"],b["old"])>.18*(b["old"][2]-b["old"][0]):
                a["new"]=a["old"];a["changed"]=False;break
    events=[]
    for a in records:
        if a["changed"]:
            events.append({"kind":"tile_seam_extension","region_id":a["region"],"inputs":[a["old"]],"output":a["new"]})
    # Consolidate only expanded same-row pairs. Width and confidence aren't
    # allowed to delete an unrelated narrow row. The union is re-OCR'd.
    for i,a in enumerate(records):
        if a["removed"]:continue
        for b in records[i+1:]:
            if b["removed"] or a["region"]==b["region"] or not (a["changed"] or b["changed"]):continue
            aa,bb=a["new"],b["new"]
            if not _same_row(aa,bb):continue
            if _overlap_x(aa,bb)<.88*min(aa[2]-aa[0],bb[2]-bb[0]):continue
            union=_union(aa,bb)
            if _protected(union,protected):continue
            if union[2]-union[0]>1.08*max(aa[2]-aa[0],bb[2]-bb[0]):continue
            # Keep the covering crop; prefer full-image region on a tie.
            def rank(r):
                return (r["new"][2]-r["new"][0],r["obj"].get("detect_source")=="full",
                        float(r["obj"].get("score") or 0))
            keep,drop=(a,b) if rank(a)>=rank(b) else (b,a)
            keep["new"]=union;keep["changed"]=True
            keep["parts"].extend(drop["parts"])
            drop["removed"]=True
            events.append({"kind":"tile_duplicate_consolidation","region_id":keep["region"],
                           "removed_region_id":drop["region"],"inputs":[aa,bb],"output":union})
            if drop is a:break
    output={r:[] for r in plans}
    fallbacks={}
    for r in records:
        if not r["removed"]:
            output[r["region"]].append(r["new"])
            if r["changed"]:
                fallbacks[(r["region"],tuple(r["new"]))]=r["parts"]
    return output,events,fallbacks
