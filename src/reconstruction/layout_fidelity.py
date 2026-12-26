"""V23: conservative native-flow formatting of the V22 Word document.

Uses only working-image pixels, detected coordinates and existing DOCX runs.
No OCR, ground truth, template names, or Word/LibreOffice dependency.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from statistics import median
import math
import os
import numpy as np
from docx.enum.table import WD_ROW_HEIGHT_RULE
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, Twips
from docx.text.paragraph import Paragraph

TABLE_KINDS = {"table", "header", "footer", "body_columns"}
PT_MM = 72 / 25.4


def norm(s):
    return " ".join(str(s or "").split())


def valid_bbox(b):
    return (isinstance(b, (tuple, list)) and len(b) == 4
            and all(math.isfinite(float(v)) for v in b)
            and b[2] > b[0] and b[3] > b[1])


def gray_image(image):
    a = np.asarray(image)
    if a.ndim == 3:
        # The green channel is identical in RGB and BGR, and avoids a large
        # float64 temporary on phone photographs. Tables/text are dark ink.
        a = a[..., 1]
    if a.ndim != 2:
        raise ValueError("Expected a working image")
    return a.astype(np.uint8, copy=False)


def dark_mask(a):
    if a.size < 4:
        return np.zeros(a.shape, dtype=bool)
    high = float(np.percentile(a, 85))
    low = float(np.percentile(a, 5))
    return a <= high - max(24, .32 * (high - low))


def ink_bounds(gray, bbox):
    """Tight ink extent; reject empty/very noisy or ambiguous crops."""
    h, w = gray.shape
    x0, y0, x1, y1 = map(lambda x: int(round(x)), bbox)
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 - x0 < 6 or y1 - y0 < 5:
        return None
    m = dark_mask(gray[y0:y1, x0:x1])
    # Ignore sparse isolated speck rows/columns; allow diacritics.
    xs = np.flatnonzero(m.sum(axis=0) >= max(2, round(m.shape[0] * .04)))
    ys = np.flatnonzero(m.sum(axis=1) >= max(2, round(m.shape[1] * .006)))
    if not len(xs) or not len(ys) or m.mean() > .45:
        return None
    return (x0+int(xs[0]), y0+int(ys[0]), x0+int(xs[-1])+1, y0+int(ys[-1])+1)


def _grid_candidates(cells, n, axis):
    """Recover expected ruling positions from symmetric cell-inset evidence."""
    starts, ends = [[] for _ in range(n+1)], [[] for _ in range(n+1)]
    position = "col" if axis == 0 else "row"
    span = position + "span"
    for c in cells:
        b = c.get("coordinate")
        if not valid_bbox(b):
            continue
        k, s = int(c.get(position, -1)), max(1, int(c.get(span, 1)))
        if 0 <= k < k+s <= n:
            starts[k].append(float(b[axis]))
            ends[k+s].append(float(b[axis+2]))
    mids, gaps = {}, []
    for k in range(1, n):
        if starts[k] and ends[k]:
            a, b = median(ends[k]), median(starts[k])
            if 0 <= b-a:
                gaps.append((b-a)/2)
                mids[k] = (a+b)/2
    if n < 2 or len(mids) != n-1 or not starts[0] or not ends[n]:
        return None
    pad = median(gaps)
    first, last = median(starts[0])-pad, median(ends[n])+pad
    result = [first] + [mids[i] for i in range(1, n)] + [last]
    if min(np.diff(result)) < 3 or pad > .12 * median(np.diff(result)):
        return None
    return result


def _confirmed_edges(gray, bbox, expected, axis):
    """Require actual dark ruling near every expected line. No extrapolated grid."""
    h, w = gray.shape
    x0, y0, x1, y1 = map(lambda x: int(round(x)), bbox)
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    m = dark_mask(gray[y0:y1, x0:x1])
    # Vertical projection for x rulings; horizontal for y rulings.
    projection = m.mean(axis=0 if axis == 0 else 1)
    offset = x0 if axis == 0 else y0
    radius = max(2, min(16, round(median(np.diff(expected))*.12)))
    picked = []
    for i, center in enumerate(expected):
        k = round(center-offset)
        lo, hi = max(0,k-radius), min(len(projection),k+radius+1)
        if lo >= hi:
            return None
        peak = float(np.max(projection[lo:hi]))
        if peak < (.50 if i in (0,len(expected)-1) else .26):
            return None
        # Closest pixel within the high-strength ruling band.
        choices = np.flatnonzero(projection[lo:hi] >= peak*.90)+lo
        chosen = min(choices,key=lambda j: abs(j-k))
        picked.append(int(chosen)+offset)
    if min(np.diff(picked)) < 3:
        return None
    return picked


def confirmed_grid(gray, bbox, structure):
    if not valid_bbox(bbox) or not structure.get("span_reliable"):
        return None
    if str(structure.get("mode","")).lower() != "bordered":
        return None
    rows, cols = int(structure.get("rows",0)), int(structure.get("cols",0))
    if not 2 <= rows <= 150 or not 2 <= cols <= 40:
        return None
    cells = structure.get("cells") or []
    ex, ey = _grid_candidates(cells,cols,0), _grid_candidates(cells,rows,1)
    if ex is None or ey is None:
        return None
    xs, ys = _confirmed_edges(gray,bbox,ex,0), _confirmed_edges(gray,bbox,ey,1)
    if xs is None or ys is None:
        return None
    return xs, ys


def _set_dxa(parent, tag, value):
    node = parent.find(qn("w:"+tag))
    if node is None:
        node = OxmlElement("w:"+tag)
        parent.append(node)
    node.set(qn("w:type"),"dxa")
    node.set(qn("w:w"), str(max(0,int(round(value)))))


def _vertical_padding(tc, twips):
    pr = tc.get_or_add_tcPr()
    mar = pr.find(qn("w:tcMar"))
    if mar is None:
        mar = OxmlElement("w:tcMar")
        pr.append(mar)
    for side in ("top","bottom"):
        _set_dxa(mar,side,twips)


def _plain_paragraph(p):
    return not any(el.tag in (qn("w:drawing"),qn("w:pict"),qn("m:oMath"),qn("m:oMathPara"),
                              qn("w:fldChar"),qn("w:instrText")) for el in p._p.iter())


def _spacer_before(table, points, doc):
    if points < 0.5:
        return
    prev = table._tbl.getprevious()
    if prev is not None and prev.tag == qn("w:p"):
        p = Paragraph(prev,doc)
        if not p.text.strip() and _plain_paragraph(p):
            old = p.paragraph_format.space_after
            p.paragraph_format.space_after = Pt((old.pt if old else 0)+points)
            return
    # Blank native flow paragraph, exact gap only (never exact text height).
    el=OxmlElement("w:p")
    table._tbl.addprevious(el)
    p=Paragraph(el,doc)
    f=p.paragraph_format
    f.space_before=f.space_after=Pt(0)
    f.line_spacing=Pt(points)
    f.line_spacing_rule=WD_LINE_SPACING.EXACTLY
    f.keep_together=False
    f.keep_with_next=False
    p.add_run("\u00a0").font.size=Pt(1)


def _gap_after(table, points, doc):
    next_el=table._tbl.getnext()
    if points < .5 or next_el is None or next_el.tag != qn("w:p"):
        return
    p=Paragraph(next_el,doc)
    old=p.paragraph_format.space_before
    p.paragraph_format.space_before=Pt((old.pt if old else 0)+points)


def _fit_grid(table, gray, bbox, structure, doc, sx, sy):
    """Keep native table identity, cell text, spans, and auto-growing rows."""
    grid = confirmed_grid(gray, bbox, structure)
    if grid is None:
        return None
    xs, ys = grid
    rows, cols = len(ys)-1, len(xs)-1
    if len(table.rows)!=rows or len(table.columns)!=cols:
        return None
    if any(row.height_rule != WD_ROW_HEIGHT_RULE.AT_LEAST for row in table.rows):
        return None
    section = doc.sections[0]
    available = section.page_width.twips-section.left_margin.twips-section.right_margin.twips
    indent = max(0, round(xs[0]*sx*20-section.left_margin.twips))
    total = min(available-indent, round((xs[-1]-xs[0])*sx*20))
    if total < cols*20 or not .8 <= total/max(1,sum(c.width.twips for c in table.columns)) <= 1.15:
        return None
    edges = [round(total*(x-xs[0])/(xs[-1]-xs[0])) for x in xs]
    widths = [b-a for a,b in zip(edges,edges[1:])]
    # Validate XML row grid (including vMerge continuations) before mutations.
    nodes = []
    for row in table.rows:
        cursor=0
        for tc in row._tr.tc_lst:
            grid_span=tc.get_or_add_tcPr().find(qn("w:gridSpan"))
            span=int(grid_span.get(qn("w:val"),"1")) if grid_span is not None else 1
            if not 0 <= cursor < cursor+span <= cols:
                return None
            proposed=sum(widths[cursor:cursor+span])
            tcw=tc.get_or_add_tcPr().find(qn("w:tcW"))
            if tcw is not None and tcw.get(qn("w:type"))=="dxa":
                old=int(tcw.get(qn("w:w"),"0"))
                if old>0 and not .78<=proposed/old<=1.25:
                    return None
            nodes.append((tc,proposed))
            cursor+=span
        if cursor!=cols:
            return None
    # Minimum row height includes source ruling height; a tiny vertical pad
    # prevents margin inflation in renderers that add cell margins to min height.
    pad_tw = round(.20*PT_MM*20)
    for col,width in zip(table.columns,widths):
        col.width=Twips(width)
    _set_dxa(table._tbl.tblPr,"tblW",total)
    _set_dxa(table._tbl.tblPr,"tblInd",indent)
    for tc,width in nodes:
        _set_dxa(tc.get_or_add_tcPr(),"tcW",width)
        _vertical_padding(tc,pad_tw)
    for row,(a,b) in zip(table.rows,zip(ys,ys[1:])):
        row.height=Pt(max(1.,(b-a)*sy-2*pad_tw/20))
        row.height_rule=WD_ROW_HEIGHT_RULE.AT_LEAST
    _spacer_before(table, min(18.,max(0.,(ys[0]-bbox[1])*sy)),doc)
    _gap_after(table, min(18.,max(0.,(bbox[3]-ys[-1])*sy)),doc)
    return {"kind":"grid_fidelity","bbox":list(bbox),"x_edges":xs,"y_edges":ys,
            "minimum_row_pt":[round(row.height.pt,2) for row in table.rows],
            "vertical_padding_mm":.20}


@lru_cache(maxsize=12)
def _font(name,bold=False):
    try:
        from PIL import ImageFont
        win=Path(os.environ.get("WINDIR",r"C:\Windows"))/"Fonts"
        arial="arial" in name.casefold()
        file=("arialbd.ttf" if bold else "arial.ttf") if arial else ("timesbd.ttf" if bold else "times.ttf")
        lib=("LiberationSans" if arial else "LiberationSerif")+("-Bold.ttf" if bold else "-Regular.ttf")
        for f in (win/file,Path("/usr/share/fonts/truetype/liberation")/lib,
                  Path("/usr/share/fonts/truetype/liberation2")/lib,Path(lib)):
            try:
                return ImageFont.truetype(str(f),100)
            except OSError:
                pass
    except (ImportError,ValueError,OSError):
        pass
    return None


def _units(text, name, bold=False):
    f=_font(name,bold)
    return f.getlength(text)/100 if f is not None and text else None


def _line_text(item):
    blocks=item.get("blocks") or []
    # Multi-inline and non-text lines retain the V22 path.
    return str(blocks[0].get("text") or "") if len(blocks)==1 and blocks[0].get("kind")=="text" else None


def _column_plan(table, record, items, gray, sx, sy, doc, font_name):
    bbox=record.get("bbox")
    if not valid_bbox(bbox) or len(table.rows)!=1 or len(table.columns)!=2:
        return None
    gutter=float(record["gutter"])
    left,right=[],[]
    for i in items:
        b=i.get("bbox")
        if i.get("kind")!="line" or not valid_bbox(b) or b[1]<bbox[1]-1 or b[3]>bbox[3]+1:
            continue
        if b[2]<=gutter:
            left.append(i)
        elif b[0]>=gutter:
            right.append(i)
    if [len(left),len(right)]!=record.get("columns"):
        return None
    plans=[]; sizes=[]; fit_limits=[]
    section=doc.sections[0]
    offset=section.left_margin.pt
    for cell,lines in zip(table.rows[0].cells,(left,right)):
        lines.sort(key=lambda i:i["bbox"][1])
        cursor=0; previous=None
        width=cell.width.pt
        for p in cell.paragraphs:
            if not p.text.strip() or not _plain_paragraph(p):
                return None
            wanted=norm(p.text)
            group=[]
            value=""
            while cursor<len(lines) and len(value)<len(wanted):
                i=lines[cursor]; cursor+=1
                text=_line_text(i)
                if not text:
                    return None
                value=norm(value+" "+text)
                group.append(i)
            if value!=wanted or not group:
                return None
            texts=[_line_text(i) for i in group]
            # V22 emits standalone separator runs. Only modify those runs,
            # never rebuild text or replace formatting of original runs.
            separators=[]; pos=0
            if len(group)>1:
                for text in texts[:-1]:
                    pos+=len(text)
                    n=0; sep=None
                    for r in p.runs:
                        if n==pos and r.text==" ":
                            sep=r; break
                        n+=len(r.text)
                    if sep is None:
                        return None
                    separators.append(sep)
                    pos+=1
                if p.text!=" ".join(texts):
                    return None
            inks=[ink_bounds(gray,i["bbox"]) for i in group]
            if any(q is None for q in inks):
                return None
            f=p.paragraph_format
            old_sizes=[r.font.size.pt for r in p.runs if r.font.size and r.text.strip()]
            if not old_sizes:
                return None
            old_size=float(median(old_sizes))
            bold=any(r.bold for r in p.runs if r.text.strip())
            group_body=all(i["blocks"][0].get("label")=="text" for i in group)
            left_indent=f.left_indent.pt if f.left_indent else 0.
            right_indent=f.right_indent.pt if f.right_indent else 0.
            first_indent=f.first_line_indent.pt if f.first_line_indent else 0.
            # Source ink rather than padded block width drives sizing. Give
            # each lane a small reserve, without encroaching on its neighbour.
            minx=min(q[0] for q in inks)*sx-offset
            new_left=max(0.,min(width-2.,minx))
            if abs(new_left-left_indent)>12:
                return None
            new_first=max(0.,(inks[0][0]-min(q[0] for q in inks))*sx)
            if new_first>width*.2:
                return None
            right_reserve=max(2.,min(right_indent,5.))
            room=width-new_left-right_reserve
            units=[_units(t,font_name,bold) for t in texts]
            if any(not u for u in units) or room<=10:
                return None
            limit=min((room-(new_first if j==0 else 0))/(u*1.035) for j,u in enumerate(units))
            if limit<old_size*.85:
                return None
            if group_body:
                for ink,u,text in zip(inks,units,texts):
                    if len(text)>=20:
                        est=(ink[2]-ink[0])*sx/u
                        if old_size*.80<=est<=old_size*1.22:
                            sizes.append(est)
                fit_limits.append(limit)
            gap=(inks[0][1]-(previous if previous is not None else bbox[1]))*sy
            plans.append((p,separators,inks,new_left,new_first,right_reserve,old_size,bold,group_body,limit,gap))
            previous=inks[-1][3]
        if cursor!=len(lines):
            return None
        offset+=width
    if len(sizes)<4 or not fit_limits:
        return None
    common=round(min(median(sizes),min(fit_limits))*2)/2
    common=min(common,math.floor(min(fit_limits)*2)/2)
    return plans,common


def _apply_columns(table, record, items, gray, sx, sy, doc, font_name):
    result=_column_plan(table,record,items,gray,sx,sy,doc,font_name)
    if result is None:
        return None
    plans, common=result
    for p,separators,inks,left,first,right,old,bold,body,limit,gap in plans:
        font=common if body and old*.85<=common<=old*1.15 else min(old,math.floor(limit*2)/2)
        f=p.paragraph_format
        f.left_indent=Pt(left); f.first_line_indent=Pt(first); f.right_indent=Pt(right)
        p.alignment=WD_ALIGN_PARAGRAPH.LEFT
        for run in p.runs:
            if run.text.strip():
                run.font.size=Pt(font)
        for run in separators:
            run.text=""
            run.add_break(WD_BREAK.LINE)
            run.font.size=Pt(font)
        gaps=[(b[1]-a[1])*sy for a,b in zip(inks,inks[1:])]
        pitch=median(gaps) if gaps else font*1.08
        f.line_spacing=Pt(max(font*1.03,min(font*1.75,pitch)))
        f.line_spacing_rule=WD_LINE_SPACING.AT_LEAST
        f.space_before=Pt(max(0.,min(18.,gap-font*.20)))
    return {"kind":"column_fidelity","bbox":list(record["bbox"]),
            "body_font_pt":common,"paragraphs":len(plans),
            "source_line_breaks":sum(len(p[1]) for p in plans)}


def apply_layout_fidelity(doc, image, layout_data, structure_report, geometry, source_tables, font_name="Times New Roman"):
    """Apply the same postpass in production and in the saved-OCR replay."""
    report={"enabled":True,"changes":[],"skipped":[]}
    if not geometry.get("enabled"):
        report["skipped"].append("uncertain_page_geometry")
        return report
    sx,sy=float(geometry["sx_pt"]),float(geometry["sy_pt"])
    if not (math.isfinite(sx) and math.isfinite(sy) and sx>0 and sy>0):
        report["skipped"].append("invalid_page_scale")
        return report
    gray=gray_image(image)
    if gray.shape!=(layout_data.get("height_px"),layout_data.get("width_px")):
        report["skipped"].append("working_image_size_mismatch")
        return report
    records=[r for r in structure_report if r.get("kind") in TABLE_KINDS]
    if len(records)!=len(doc.tables):
        report["skipped"].append("ambiguous_word_table_mapping")
        return report
    for table,record in zip(doc.tables,records):
        kind=record["kind"]
        if kind=="table":
            bbox=record["bbox"]
            matches=[s for s in source_tables if valid_bbox(s.get("coordinate")) and
                     all(abs(a-b)<=2 for a,b in zip(s["coordinate"],bbox))]
            result=_fit_grid(table,gray,bbox,matches[0]["table"],doc,sx,sy) if len(matches)==1 else None
        elif kind=="body_columns":
            result=_apply_columns(table,record,layout_data["items"],gray,sx,sy,doc,font_name)
        else:
            continue
        if result:
            report["changes"].append(result)
        else:
            report["skipped"].append({"kind":kind,"bbox":record.get("bbox"),"reason":"insufficient_geometry_or_mapping"})
    return report


def apply_layout_fidelity_safe(doc, image, layout_data, structure_report, geometry,
                               source_tables, font_name="Times New Roman"):
    """Transactional formatting: on an unexpected failure return unmodified V22."""
    from io import BytesIO
    from docx import Document
    try:
        buf=BytesIO()
        doc.save(buf)
        buf.seek(0)
        candidate=Document(buf)
        report=apply_layout_fidelity(candidate,image,layout_data,structure_report,
                                     geometry,source_tables,font_name)
        return (candidate if report["changes"] else doc),report
    except Exception as exc:
        return doc,{"enabled":True,"changes":[],"skipped":["v22_fallback"],
                    "error":f"{type(exc).__name__}: {exc}"}
