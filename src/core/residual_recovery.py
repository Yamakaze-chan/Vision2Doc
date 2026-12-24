"""Conservative last-resort text recovery, independent of Paddle/Torch.

Only line-like residual ink is sent to the OCR reader; visual/table/formula
regions own their pixels. Uncertain transcriptions are logged, not exported.
"""
from __future__ import annotations
import math
import cv2
import numpy as np
from .layout_cleanup import effective_label, PROTECTED_FAMILY, TEXT_FAMILY


def _rect(mask, bbox, pad=0):
    h,w=mask.shape
    if bbox is None or len(bbox) != 4:
        return
    x1,y1,x2,y2=map(int,bbox)
    x1,y1=max(0,x1-pad),max(0,y1-pad)
    x2,y2=min(w,x2+pad),min(h,y2+pad)
    if x2>x1 and y2>y1:
        mask[y1:y2,x1:x2]=255


def residual_candidates(image, final_boxes, layout_boxes=()):
    h,w=image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    protected=np.zeros((h,w),np.uint8)
    covered=np.zeros_like(protected)
    heights=[]
    for obj in list(layout_boxes)+list(final_boxes):
        if effective_label(obj) in PROTECTED_FAMILY or obj.get("table"):
            _rect(protected,obj.get("coordinate"),pad=2)
    for obj in final_boxes:
        bbox=obj.get("coordinate")
        if not bbox or effective_label(obj) not in TEXT_FAMILY:
            continue
        # Empty OCR output should not claim ownership of a line.
        if obj.get("text") or obj.get("segments"):
            _rect(covered,bbox,pad=1)
            if obj.get("sub_label"):
                heights.append(max(1,bbox[3]-bbox[1]))
    # Without reference lines there is insufficient evidence of text scale;
    # keep the detector results and record a diagnostic rather than hallucinate.
    if not heights or min(h,w)<5:
        return [], {"reason":"no_reference_lines","candidate_count":0}
    med=float(np.median(heights))
    block=min(101,max(15,int(round(med*3))|1))
    side=min(h,w)
    block=min(block,side if side%2 else side-1)
    if block<3:
        return [], {"reason":"tiny_image","candidate_count":0}
    ink=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                              cv2.THRESH_BINARY_INV,block,12)
    blocked=cv2.bitwise_or(covered,protected)
    ink[blocked>0]=0
    n,labels,stats,_=cv2.connectedComponentsWithStats(ink,8)
    glyphs=np.zeros_like(ink)
    for i,(x,y,cw,ch,area) in enumerate(stats[1:],1):
        # Limit candidate connected components to glyph-sized evidence.
        if area<max(3,med*.08) or ch<max(2,med*.10) or ch>med*1.6 or cw>med*3.0:
            continue
        if cw/max(1,ch)>8:
            continue
        glyphs[labels==i]=255
    # Horizontal locality prevents joining distant columns with identical Y.
    kernel=cv2.getStructuringElement(cv2.MORPH_RECT,(max(3,round(med*.65)),max(1,round(med*.16))))
    groups=cv2.dilate(glyphs,kernel)
    count,group_labels,group_stats,_=cv2.connectedComponentsWithStats(groups,8)
    results=[]
    for i, stats in enumerate(group_stats[1:],1):
        x,y,cw,ch,_ = map(int, stats)
        # Find the true (not dilated) bounds of the grouped ink.
        local=(group_labels[y:y+ch,x:x+cw]==i)&(glyphs[y:y+ch,x:x+cw]>0)
        ys,xs=np.where(local)
        if not len(xs):
            continue
        ax,ay,bx,by=x+int(xs.min()),y+int(ys.min()),x+int(xs.max())+1,y+int(ys.max())+1
        bh,bw=by-ay,bx-ax
        if not (.28*med<=bh<=1.85*med and bw>=max(14,1.5*bh)):
            continue
        comp_ids=np.unique(labels[y:y+ch,x:x+cw][local])
        if len(comp_ids)<3:
            continue
        # Disallow a crop crossing a protected region even if its remaining
        # visible glyphs look text-like.
        pad=max(1,round(med*.10))
        raw=[max(0,ax-pad),max(0,ay-pad),min(w,bx+pad),min(h,by+pad)]
        x1,y1,x2,y2=raw
        if np.mean(blocked[y1:y2,x1:x2]>0)>.08:
            continue
        density=len(xs)/max(1,bw*bh)
        if not .025<=density<=.6:
            continue
        results.append(raw)
    results.sort(key=lambda b:(b[1],b[0]))
    return results,{"candidate_count":len(results),"reference_line_height":med,
                    "protected_pixels":int(np.count_nonzero(protected)),
                    "covered_pixels":int(np.count_nonzero(covered))}


def recover_unassigned_text_lines(image, final_boxes, ocr_reader, layout_boxes=(), report=None,
                                  min_confidence=.80):
    candidates,diagnostics=residual_candidates(image,final_boxes,layout_boxes)
    diagnostics["decisions"]=[]
    accepted=[]
    recognize=getattr(ocr_reader,"read_line_with_confidence",None)
    for raw in candidates:
        # Local-only confirmation, even when the optional API OCR is enabled.
        # Keep normal detected text behavior unchanged.
        if recognize is None:
            diagnostics["decisions"].append({"bbox":raw,"reason":"confidence_unavailable"})
            continue
        try:
            text,prob=recognize(image,raw)
            text=" ".join(str(text or "").split())
            prob=float(prob) if prob is not None else None
        except Exception as exc:
            diagnostics["decisions"].append({"bbox":raw,"reason":"recognition_failed","error":str(exc)})
            continue
        decision={"bbox":raw,"text":text,"confidence":prob}
        if prob is None or not math.isfinite(prob) or not min_confidence<=prob<=1:
            diagnostics["decisions"].append({**decision,"reason":"low_or_unknown_confidence"})
            continue
        if sum(c.isalnum() for c in text)<2:
            diagnostics["decisions"].append({**decision,"reason":"not_text_like"})
            continue
        accepted.append({"label":"text","normalized_label":"text","original_label":"residual_line_recovery",
                         "detect_source":"residual_geometry_v15","coordinate":raw,"score":0.0,
                         "ocr_confidence":prob,"sub_label":"text_recovered","text":text,
                         "segments":[{"type":"text","coordinate":raw,"text":text}]})
        diagnostics["decisions"].append({**decision,"reason":"accepted"})
    diagnostics["accepted_count"]=len(accepted)
    if report is not None:
        report.update(diagnostics)
    return accepted
