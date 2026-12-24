"""V21: identify credible sparse ink inside an otherwise 'empty' table cell.
This does NOT recognize text or infer a missing symbol from its column/name.
"""
from __future__ import annotations
import cv2
import numpy as np
from src.core.pipeline_safety import valid_bbox


def sparse_cell_crop(image, bbox):
    """Return a padded tight crop for a small, coherent ink cluster.

    Only call after the normal cell ink gate rejects the crop. Ignore edge
    rulings and isolated noise; retain nearby small components (accent marks,
    punctuation). Never extend outside the detected cell.
    """
    h,w=image.shape[:2]
    bb=valid_bbox(bbox,w,h)
    if bb is None:
        return None
    x1,y1,x2,y2=bb
    roi=image[y1:y2,x1:x2]
    gray=cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY) if roi.ndim==3 else roi
    ch,cw=gray.shape[:2]
    if min(ch,cw)<7:
        return None
    # Match the original gate's luminance threshold.
    mask=(gray<190).astype(np.uint8)
    if not mask.any():
        return None
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    candidate=[]
    small=[]
    dim=min(ch,cw)
    # Pixel floors reject speckle but do not depend on full cell area.
    min_h=max(4,min(9,round(dim*.09)))
    min_area=max(9,min(28,round(dim*.32)))
    edge_margin=max(1,min(3,round(dim*.04)))
    for i,(a,b,ww,hh,area) in enumerate(stats[1:],1):
        a,b,ww,hh,area=map(int,(a,b,ww,hh,area))
        touch_x=a<=edge_margin or a+ww>=cw-edge_margin
        touch_y=b<=edge_margin or b+hh>=ch-edge_margin
        if (touch_x and hh>=.70*ch and ww<=max(3,.06*cw)) or (touch_y and ww>=.55*cw and hh<=max(3,.06*ch)):
            continue
        if area<3 or area>ch*cw*.12 or ww>cw*.8 or hh>ch*.8:
            continue
        # Rule-like isolated specks touching a cell boundary should not lead to OCR.
        if (touch_x or touch_y) and min(ww,hh)<=2:
            continue
        component=(a,b,a+ww,b+hh,area)
        small.append(component)
        if hh>=min_h and ww>=2 and area>=min_area and ww<=max(hh*4.,8):
            candidate.append(component)
    if not candidate:
        return None
    # Accept one coherent run. Widely separated specks or several rows are
    # ambiguous; leave those to normal OCR rather than guessing a line.
    anchor=max(candidate,key=lambda c:c[4])
    ref=max(min_h,anchor[3]-anchor[1])
    if any(abs((c[1]+c[3])*.5-(anchor[1]+anchor[3])*.5)>1.1*ref for c in candidate):
        return None
    lo=min(c[0] for c in candidate); hi=max(c[2] for c in candidate)
    top=min(c[1] for c in candidate); bottom=max(c[3] for c in candidate)
    if hi-lo>max(ref*9.,min(cw*.65,120)):
        return None
    near=[c for c in small if c[0]<=hi+ref and c[2]>=lo-ref and c[1]<=bottom+ref*.45 and c[3]>=top-ref*.75]
    pad=max(2,min(7,round(ref*.25)))
    return [x1+max(0,min(c[0] for c in near)-pad),
            y1+max(0,min(c[1] for c in near)-pad),
            x1+min(cw,max(c[2] for c in near)+pad),
            y1+min(ch,max(c[3] for c in near)+pad)]
