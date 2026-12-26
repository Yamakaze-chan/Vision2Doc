"""V25 geometry / image evidence safeguards, independent of document templates."""
from __future__ import annotations
import re
from statistics import median
import cv2
import numpy as np

def visual_background_stats(image, bbox):
    x1,y1,x2,y2=map(int,bbox); h,w=image.shape[:2]
    x1,y1=max(0,x1),max(0,y1); x2,y2=min(w,x2),min(h,y2)
    crop=image[y1:y2,x1:x2]
    if crop.size==0: return None
    ch,cw=crop.shape[:2]
    if min(ch,cw)<80: return None
    # Fail open for small objects and interior images: pale pictures and
    # watermarks can be legitimate. Only large generic visual detections near
    # the edge of the rectified page are considered.
    if ch*cw < .045*h*w or min(x1,y1,w-x2,h-y2)>.025*min(h,w): return None
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
    my=max(2,round(ch*.012));mx=max(2,round(cw*.012))
    smooth=cv2.GaussianBlur(gray,(0,0),2)
    delta=cv2.absdiff(gray,smooth)
    g=gray[my:-my,mx:-mx]; d=delta[my:-my,mx:-mx]
    if not g.size: return None
    # Tiny isolated noise is allowable; any coherent residual protects ink
    # including faint lines, small signatures and diagrams.
    mask=(d>=16).astype(np.uint8)
    n,_,stats,_=cv2.connectedComponentsWithStats(mask,8)
    largest=int(stats[1:,cv2.CC_STAT_AREA].max()) if n>1 else 0
    # Look for darker local strokes independent of brightness and edge blur.
    wider=cv2.GaussianBlur(gray,(0,0),5)
    dark=cv2.subtract(wider,gray)[my:-my,mx:-mx]
    n2,_,st2,_=cv2.connectedComponentsWithStats((dark>=14).astype(np.uint8),8)
    largest_dark=int(st2[1:,cv2.CC_STAT_AREA].max()) if n2>1 else 0
    # Any concentrated color in the interior is a reason to preserve.
    chroma=0.
    if crop.ndim==3:
        colors=np.ptp(crop[my:-my,mx:-mx,:3].astype(np.int16),axis=2)
        chroma=float(np.percentile(colors,99.9))
    # Protect compact marks in the narrow excluded rim too; only a strong
    # component confined to the physical page edge is considered a border.
    _,_,rim_stats,_=cv2.connectedComponentsWithStats((delta>=24).astype(np.uint8),8)
    rim_mark=False
    for xx,yy,ww,hh,area in rim_stats[1:]:
        if area<12 or min(ww,hh)<7: continue
        close_page=(x1+xx<=2 or y1+yy<=2 or w-(x1+xx+ww)<=2 or h-(y1+yy+hh)<=2)
        if not close_page:
            rim_mark=True;break
    result={"rim_mark":rim_mark,"brightness_p05":float(np.percentile(g,5)),"detail_fraction":float(np.mean(d>=12)),
            "largest_detail":largest,"largest_dark":largest_dark,"chroma_p999":chroma}
    result["likely_background"]=(result["brightness_p05"]>=165 and result["detail_fraction"]<.001
                                 and largest<8 and largest_dark<12 and chroma<20 and not rim_mark)
    return result

def filter_background_visuals(image, boxes):
    out=[]; removed=[]
    for b in boxes:
        # Explicit labels are protected, as are table fallback objects.
        if str(b.get("label","")).lower()!="image" or b.get("table") or b.get("fallback"):
            out.append(b);continue
        bb=b["coordinate"];x1,y1,x2,y2=bb
        # Captions are evidence of a real visual even when faint.
        caption=False
        for c in boxes:
            if str(c.get("label","")).lower() not in {"figure_title","chart_title","vision_title","caption","figure_table_chart_title"}: continue
            a,d,e,f=c["coordinate"]
            ov=max(0,min(x2,e)-max(x1,a))
            near=min(abs(d-y2),abs(f-y1))<.04*image.shape[0]
            if ov>=.35*max(1,min(e-a,x2-x1)) and (near or (d<y2 and f>y1)):
                caption=True;break
        st=visual_background_stats(image,bb) if not caption else None
        if st and st["likely_background"]:
            removed.append({"coordinate":list(bb),"reason":"bright_smooth_page_edge_without_caption","evidence":st})
        else: out.append(b)
    return out,removed

def inline_measurement_like(latex, bbox, line):
    """Reject only ambiguous numeric measurement crops with prose on both ends.
    Strong math (relational operators, scripts, fractions, variables) survives.
    """
    val=str(latex or "")
    if not re.search(r"\\pm(?![A-Za-z])|±|\\mp(?![A-Za-z])|∓",val): return False
    x1,y1,x2,y2=bbox; a,b,c,d=line; h=max(1,d-b)
    if x1-a<2.3*h or c-x2<2.3*h: return False
    if re.search(r"[=<>^_]|\\(?:frac|dfrac|tfrac|sqrt|sum|int|lim|prod|leq?|geq?|neq|times|cdot|begin|end)\b",val):
        return False
    parts=re.split(r"\\pm(?![A-Za-z])|±|\\mp(?![A-Za-z])|∓",val,maxsplit=1)
    # Only a numeric right operand: no variable or compound algebra.
    right=re.sub(r"\\(?:mathrm|mathbf|mathsf|mathtt|left|right)\b","",parts[1])
    right=re.sub(r"[{}\s\\]","",right)
    if not re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?",right): return False
    left=parts[0]
    naked=re.sub(r"\\(?:mathrm|mathbf|mathsf|mathtt|left|right)\b","",left)
    naked=re.sub(r"[{}\s\\]","",naked)
    if not naked or re.fullmatch(r"[+-]?\d+(?:[.,]\d+)?",naked): return True
    # A malformed accent command plus multiple plain letter glyphs is a
    # possible prose fragment. Preserve legitimate single hatted variables,
    # e.g. \hat{x} \pm 2, and regular algebra like ab \pm 2.
    letters=re.sub(r"\\[A-Za-z]+","",left)
    return bool(re.search(r"\\(?:hat|tilde|acute|grave|breve|dot|ddot)\b",left) and len(re.findall(r"[A-Za-z]",letters))>=2)

def merge_same_region_fragments(lines):
    """Join nearby same-baseline pieces only with a bridging neighbouring row.
    A recurring central gutter without a spanning row is not merged.
    """
    if len(lines)<3:return list(lines),[]
    ordered=sorted([list(b) for b in lines],key=lambda b:(b[1],b[0]))
    work=ordered[:]; events=[]
    while True:
        chosen=None
        for i,a in enumerate(work):
            for j,b in enumerate(work):
                if j==i or a[2]>b[0]: continue
                ha,hb=a[3]-a[1],b[3]-b[1]; hh=max(ha,hb,1)
                ov=min(a[3],b[3])-max(a[1],b[1]);gap=b[0]-a[2]
                if min(ha,hb)<=0 or ov<.78*min(ha,hb) or abs((a[1]+a[3]-b[1]-b[3])/2)>.22*hh or gap>.55*hh:continue
                seam=(a[2]+b[0])/2
                bridge=any(k not in (i,j) and q[0]<seam-2*hh and q[2]>seam+2*hh
                    and 0<abs((q[1]+q[3]-a[1]-a[3])/2)<3.6*hh
                    and min(q[3],a[3])-max(q[1],a[1])<.2*hh for k,q in enumerate(work))
                if not bridge:continue
                chosen=(i,j,a,b);break
            if chosen:break
        if not chosen:break
        i,j,a,b=chosen; union=[a[0],min(a[1],b[1]),b[2],max(a[3],b[3])]
        work=[q for k,q in enumerate(work) if k not in (i,j)]+[union]
        events.append({"kind":"same_region_row_fragments","inputs":[a,b],"output":union,"fallback":[a,b]})
    return sorted(work,key=lambda b:(b[1],b[0])),events

def formula_syntax_warnings(latex):
    """Report likely malformed model output; never rewrite math semantics."""
    text=str(latex or "")
    warnings=[]; depth=0
    for m in re.finditer(r"\\[{}]|[{}]",text):
        char=m.group()
        if char=="{": depth+=1
        elif char=="}":
            depth-=1
            if depth<0: break
    if depth!=0: warnings.append("unbalanced_braces")
    if re.search(r"(?<![\\A-Za-z])(?:left|right|begin|end)(?![A-Za-z])",text):
        warnings.append("possible_bare_control_word")
    if len(re.findall(r"\\left(?![A-Za-z])",text))!=len(re.findall(r"\\right(?![A-Za-z])",text)):
        warnings.append("unpaired_delimiter_commands")
    return warnings
