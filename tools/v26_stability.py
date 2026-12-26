"""V26 release screening: compare each case; never certify accuracy automatically."""
from __future__ import annotations
import argparse
import csv
from pathlib import Path
import json
import math
import sys
from collections import Counter
from benchmark.score import load_json, write_json
import layout_benchmark as runner

def paired_screen(base, candidate):
    if base["manifest_sha256"] != candidate["manifest_sha256"]:
        raise ValueError("Different corpus manifests")
    a,b=base["run_meta"],candidate["run_meta"]
    for k in ("mode","preprocess","models"):
        if a.get(k)!=b.get(k):
            raise ValueError("Incompatible runs: "+k)
    if a.get("mode")!="actual_offline_ocr":
        raise ValueError("Release screening requires actual OCR runs")
    if base["render_source"]!=candidate["render_source"]:
        raise ValueError("Different render settings; rescore with matching flags")
    x,y=base["samples"],candidate["samples"]
    ids=[r["id"] for r in x]
    if len(set(ids))!=len(ids) or ids!=[r["id"] for r in y] or ids!=a["case_ids"] or ids!=b["case_ids"]:
        raise ValueError("Different case lists")
    items=[]
    for old,new in zip(x,y):
        alerts=[]; unverified=[]
        def alert(code, previous, current, severity="review"):
            alerts.append(dict(code=code,previous=previous,current=current,severity=severity))
        if new.get("status")!="ok":
            alert("conversion_not_successful",old.get("status"),new.get("status"),"block")
        else:
            if old.get("status")!="ok": unverified.append("baseline_failed")
            for key in ("table_detection_recall","table_shape_accuracy","table_span_accuracy"):
                p,q=old.get(key),new.get(key)
                if q is not None and q<1: alert(key+"_not_exact",p,q,"block")
                elif p is not None and q is None: unverified.append(key)
            if new.get("reference_visuals",0)>new.get("docx_drawings",0):
                alert("visual_count_shortfall",old.get("docx_drawings"),new.get("docx_drawings"),"block")
            if old.get("docx_drawings",0)>new.get("docx_drawings",0):
                alert("drawing_count_decreased",old.get("docx_drawings"),new.get("docx_drawings"))
            for key in ("word_token_recall","word_token_precision","word_ordered_token_recall","exact_cell_text_accuracy"):
                p,q=old.get(key),new.get(key)
                if isinstance(p,(int,float)) and isinstance(q,(int,float)) and q<p-1e-9:
                    alert(key+"_decreased",p,q)
            if new.get("page_count_exact") is False:
                alert("wrong_page_count",old.get("rendered_pages"),new.get("rendered_pages"),"block")
            if any(r.get("page_count_exact") is None for r in (old,new)):
                unverified.append("page_count")
            p,q=old.get("pdf_anchor_median_pct_diagonal"),new.get("pdf_anchor_median_pct_diagonal")
            if p is None or q is None:
                unverified.append("geometry")
            elif q>p+1e-9:
                alert("geometry_increased",p,q)
        items.append(dict(id=new["id"],alerts=alerts,unverified=unverified))
    return dict(cases=len(items),blocked_cases=sum(any(a["severity"]=="block" for a in r["alerts"]) for r in items),
                cases_with_alerts=sum(bool(r["alerts"]) for r in items),
                unverified_cases=sum(bool(r["unverified"]) for r in items),
                counts_by_code=dict(Counter(a["code"] for r in items for a in r["alerts"])),
                decision="manual_review_required",samples=items,
                note="Screening only; verify content loss, order, real visual identity and equation meaning manually.")

def holdout_check(corpus, previous):
    from v24_benchmark import validate
    root=corpus.resolve()
    data=validate(root)
    if data["dataset_kind"]!="real" or any(c["split"]!="holdout" for c in data["cases"]):
        raise ValueError("Independent holdout must be real and all cases holdout")
    used=set()
    for p in previous:
        prior=load_json(p.resolve()/"manifest.json")
        used.update(c["sha256"] for c in prior["cases"])
    duplicates=[c["id"] for c in data["cases"] if c["sha256"] in used]
    if duplicates: raise ValueError("Exact image duplicates: "+", ".join(duplicates))
    n=len(data["cases"])
    return dict(dataset_kind="real",cases=n,recommended_size_met=20<=n<=30,
                exact_byte_duplicates=0,manifest_sha256=runner.checksum(root/"manifest.json"),
                families=dict(Counter(c["family"] for c in data["cases"])),
                independence_verified=False,
                note="Exact-byte check only; reviewers must confirm unseen documents, annotation quality, near duplicates and document families.")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    pair=sub.add_parser("compare");pair.add_argument("baseline",type=Path);pair.add_argument("candidate",type=Path);pair.add_argument("--output",type=Path,required=True)
    h=sub.add_parser("holdout-check");h.add_argument("corpus",type=Path);h.add_argument("--previous",nargs="+",type=Path,required=True)
    a=p.parse_args()
    if a.command=="holdout-check":
        print(json.dumps(holdout_check(a.corpus,a.previous),ensure_ascii=False,indent=2));return
    result=paired_screen(load_json(a.baseline),load_json(a.candidate))
    a.output.mkdir(parents=True,exist_ok=False)
    write_json(a.output/"screening.json",result)
    with (a.output/"manual_review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["id","alerts","unverified","content_complete","reading_order","table_structure","visual_identity","formula_semantics","page_layout","reviewer","notes"])
        writer.writeheader()
        for r in result["samples"]:
            writer.writerow(dict(id=r["id"],alerts=";".join(x["code"] for x in r["alerts"]),unverified=";".join(r["unverified"])))
    print(json.dumps({k:v for k,v in result.items() if k!="samples"},ensure_ascii=False,indent=2))
if __name__=="__main__":main()
