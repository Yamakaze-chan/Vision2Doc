"""Text-only row repair and ink geometry. No language-specific assumptions."""
from __future__ import annotations
import cv2
import numpy as np


def _components(image, bbox):
    x1,y1,x2,y2=map(int,bbox)
    h,w=image.shape[:2]
    x1,y1=max(0,x1),max(0,y1)
    x2,y2=min(w,x2),min(h,y2)
    if x2<=x1 or y2<=y1:
        return None
    crop=image[y1:y2,x1:x2]
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    # Same shadow normalization as the original splitter, retaining accents.
    sigma=max(5,int(min(gray.shape)*.15))
    background=cv2.GaussianBlur(gray,(0,0),sigmaX=sigma,sigmaY=sigma)
    norm=cv2.divide(gray,background,scale=255)
    _,mask=cv2.threshold(norm,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    # Geometry uses original components rather than an opening that can erase
    # small diacritics. Ignore tiny isolated noise, lines and large pen strokes.
    n,_,stats,centers=cv2.connectedComponentsWithStats(mask,8)
    stats=stats[1:].astype(float)
    centers=centers[1:]
    if not len(stats):
        return None
    candidate=(stats[:,3]>=4)&(stats[:,4]>=8)&(stats[:,2]>=2)&(stats[:,2]<3.2*stats[:,3])
    if np.count_nonzero(candidate)<4:
        return None
    ref=float(np.percentile(stats[candidate,3],65))
    glyph=candidate&(stats[:,3]>=max(4,ref*.58))&(stats[:,3]<=ref*1.7)&(stats[:,2]<=3*ref)
    if np.count_nonzero(glyph)<4:
        return None
    return (x1,y1,x2,y2),stats,centers,glyph,max(4.,ref)


def ink_geometry(image,bbox):
    """Physical ink X extent and typical glyph height, not padded OCR bbox."""
    out=_components(image,bbox)
    if out is None:
        return None
    (x1,y1,x2,y2),stats,centers,glyph,ref=out
    g=stats[glyph]
    return {"bbox":[float(x1+min(g[:,0])),float(y1+min(g[:,1])),
                    float(x1+max(g[:,0]+g[:,2])),float(y1+max(g[:,1]+g[:,3]))],
            "glyph_height":float(np.median(g[:,3]))}


def _split_suspect(image,bbox):
    out=_components(image,bbox)
    if out is None:
        return None
    (x1,y1,x2,y2),stats,centers,glyph,ref=out
    if y2-y1<2.1*ref or np.count_nonzero(glyph)<8:
        return None
    coords=centers[glyph]
    # Search only plausible shallow photographed-page slopes. Fit two tight
    # populations in corrected Y; validate both before accepting a new row.
    best=None
    for slope in np.linspace(-.065,.065,27):
        corrected=coords[:,1]-slope*(coords[:,0]-(x2-x1)/2.)
        lo,hi=np.percentile(corrected,[5,95])
        if hi-lo<ref*1.1:
            continue
        c=np.array([lo,hi],float)
        for _ in range(12):
            owners=np.argmin(abs(corrected[:,None]-c[None,:]),axis=1)
            if min(np.bincount(owners,minlength=2))<4:
                break
            updated=np.array([np.median(corrected[owners==k]) for k in range(2)])
            if np.max(abs(updated-c))<.05:
                c=updated
                break
            c=updated
        owners=np.argmin(abs(corrected[:,None]-c[None,:]),axis=1)
        a,b=[corrected[owners==k] for k in range(2)]
        if min(len(a),len(b))<4 or c[1]-c[0]<ref*1.08:
            continue
        spread=max(np.percentile(abs(a-c[0]),90),np.percentile(abs(b-c[1]),90))
        if spread>ref*.47:
            continue
        cost=float(np.mean(abs(corrected-c[owners]))+.06*abs(slope)*(x2-x1))
        if best is None or cost<best[0]:
            best=(cost,slope,c,owners)
    if best is None:
        return None
    _,slope,c,owners=best
    gs=stats[glyph]
    corrected=centers[:,1]-slope*(centers[:,0]-(x2-x1)/2.)
    groups=[]
    for k in range(2):
        g=gs[owners==k]
        # Include punctuation and marks near the row; no large shapes.
        g_left,g_right=min(g[:,0]),max(g[:,0]+g[:,2])
        near=(abs(corrected-c[k])<abs(corrected-c[1-k]))&(abs(corrected-c[k])<=ref*.98)
        small=(stats[:,3]<=2*ref)&(stats[:,2]<=3.4*ref)&(stats[:,4]>=2)
        in_x=(centers[:,0]>=g_left-ref*.95)&(centers[:,0]<=g_right+ref*.95)
        owned=stats[near&small&in_x]
        if len(owned)<4:
            return None
        # Fewer than four sizeable glyphs or an extremely narrow row is not
        # enough evidence to introduce a new OCR call.
        if g_right-g_left<ref*2.1:
            return None
        pad=max(1,round(ref*.12))
        xx1=max(0,int(min(owned[:,0]))-pad);xx2=min(x2-x1,int(max(owned[:,0]+owned[:,2]))+pad)
        yy1=max(0,int(min(owned[:,1]))-pad);yy2=min(y2-y1,int(max(owned[:,1]+owned[:,3]))+pad)
        groups.append([x1+xx1,y1+yy1,x1+xx2,y1+yy2])
    a,b=groups
    overlap_x=max(0,min(a[2],b[2])-max(a[0],b[0]))
    overlap_y=max(0,min(a[3],b[3])-max(a[1],b[1]))
    # Axis-aligned crops may overlap in Y if their X ranges do not overlap.
    # Reject if genuine glyph bands would be contaminated.
    if overlap_x>ref*.4 and overlap_y>ref*.24:
        return None
    if overlap_x>0 and overlap_y>0:
        if overlap_x<ref*.4:
            mid=(max(a[0],b[0])+min(a[2],b[2]))//2
            if a[0]<b[0]: a[2]=mid;b[0]=mid
            else: b[2]=mid;a[0]=mid
        else:
            mid=(max(a[1],b[1])+min(a[3],b[3]))//2
            a[3]=mid;b[1]=mid
    return groups


def repair_merged_text_lines(image, lines):
    """Second pass, only for text-only layout blocks.

    Repair a crop if it has strong evidence of two physical letter rows.
    Do not alter math/table routing or hallucinate a row from low ink.
    """
    if not lines:
        return [],[]
    hs=[b[3]-b[1] for b in lines]
    ref=float(np.median(hs)) if len(hs)>=3 else None
    result=[];report=[]
    for b in lines:
        h=b[3]-b[1]
        if ref is not None and h<ref*1.40:
            result.append(b);continue
        groups=_split_suspect(image,b)
        if groups:
            result.extend(groups)
            report.append({"original_bbox":b,"new_boxes":groups,"reason":"two_glyph_baselines"})
        else:
            result.append(b)
    return result,report
