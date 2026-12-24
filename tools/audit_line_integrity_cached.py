"""Audit V22 geometry against saved V21 outputs. NO OCR/model inference.

Result-split crops are V21's post-cleanup output, not the original detector
plan; the audit reports proposals, not predicted text or new accuracy.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.core.line_integrity import repair_detached_bands,repair_tiled_rows,repair_cell_splits


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def audit_case(p):
    boxes=load(p/"result_split.json")["boxes"]
    layout=load(p/"layout_boxes_clean.json")
    with Image.open(p/"01_preprocessed.png") as src:
        gray=np.asarray(src.convert("L"))
    formula=[b["coordinate"] for b in layout if (b.get("normalized_label") or b.get("label"))=="formula"]
    plans={}; mixed_regions=set(); events=[]
    for b in boxes:
        region=b.get("region_id")
        if region and b.get("sub_label"):
            if any(seg.get("type")=="formula" for seg in b.get("segments",[])):
                mixed_regions.add(region)
            if "formula_only" not in b.get("sub_label",""):
                plans.setdefault(region,[]).append(b["coordinate"])
        if b.get("table"):
            for c in b["table"]["cells"]:
                lines=c.get("lines",[])
                if any(s.get("type")=="formula" for l in lines for s in l.get("segments",[])):
                    continue
                _,rep=repair_cell_splits(gray,[l["coordinate"] for l in lines],c["coordinate"])
                events.extend(dict(r,table_bbox=b["coordinate"],row=c["row"],col=c["col"],v21_text=c["text"]) for r in rep)
    for region,lines in plans.items():
        if region in mixed_regions:
            continue
        plans[region],rep=repair_detached_bands(gray,lines)
        events.extend(dict(r,region_id=region) for r in rep)
    _,rep,_=repair_tiled_rows(gray,layout,plans,formula)
    events.extend(rep)
    return {"case":p.name,"events":events}


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--input",type=Path,nargs="+",required=True,help="V21 run directories")
    a.add_argument("--output",type=Path,required=True)
    args=a.parse_args()
    rows=[]
    for root in args.input:
        for folder in sorted(root.iterdir()):
            if folder.is_dir() and (folder/"result_split.json").is_file():
                rows.append(audit_case(folder))
    if not rows: a.error("No cached OCR cases found")
    summary={"cases":len(rows),"affected_cases":sum(bool(r["events"]) for r in rows),
             "events":dict(Counter(e["kind"] for r in rows for e in r["events"]))}
    report={"mode":"cached_source_geometry_only","note":"No OCR inference. Proposals are not recognized outputs.",
            "summary":summary,"samples":rows}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,ensure_ascii=False,indent=2)
    print(json.dumps(summary,indent=2))
    return 0


if __name__=="__main__":
    raise SystemExit(main())
