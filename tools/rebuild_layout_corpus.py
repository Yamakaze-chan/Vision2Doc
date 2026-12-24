"""Rebuild all cached OCR samples under a folder, with a separate report.

This tests reconstruction only; no inference, network, or OCR accuracy claim.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder, RebuildConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help="Root containing result_split.json + 01_preprocessed.png folders")
    p.add_argument("output", type=Path, help="New, separate directory for rebuilt files and summary")
    p.add_argument("--no-body-columns",action="store_true",help="Disable conservative body column detection")
    args=p.parse_args()
    source=args.input.resolve()
    dest=args.output.resolve()
    if not source.is_dir():
        p.error("Input must be an existing directory")
    if dest.exists():
        p.error("Output already exists; choose a new directory (no overwrite)")
    if dest==source or source in dest.parents:
        p.error("Choose an output directory outside the input tree")
    matches=sorted(source.rglob("result_split.json"))
    if not matches:
        p.error("No result_split.json files found")
    dest.mkdir(parents=True,exist_ok=False)
    summary=[]
    for path in matches:
        folder=path.parent
        relative=folder.relative_to(source)
        result={"sample":str(relative),"status":"ok"}
        try:
            image=cv2.imdecode(np.fromfile(folder/"01_preprocessed.png",dtype=np.uint8),cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("Cannot decode 01_preprocessed.png")
            data=json.loads(path.read_text(encoding="utf-8-sig"))
            target=dest/relative
            target.mkdir(parents=True,exist_ok=True)
            rb=AbsoluteDocxRebuilder(RebuildConfig(enable_body_column_bands=not args.no_body_columns))
            rb.build(image,data["boxes"],target/"rebuild_v19.docx",target/"document_layout.json")
            (target/"document_structure.json").write_text(json.dumps(rb.structure_report,ensure_ascii=False,indent=2),encoding="utf-8")
            result["input_ocr_boxes"]=len(data["boxes"])
            result["rendered_layout_items"]=len(rb.render_order)
            result["structure_counts"]=dict(Counter(x["kind"] for x in rb.structure_report))
            old=folder/"document_structure.json"
            if old.is_file():
                try:
                    result["structure_same_as_previous"]=json.loads(old.read_text(encoding="utf-8-sig"))==rb.structure_report
                except (OSError,ValueError):
                    result["previous_structure_unreadable"]=True
        except Exception as e:
            result.update(status="error",error=str(e))
        summary.append(result)
        print(result["status"],relative)
    report={"mode":"cached_ocr_reconstruction_only","sample_count":len(summary),
            "successful":sum(r["status"]=="ok" for r in summary),"samples":summary}
    (dest/"summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print("Report:",dest/"summary.json")
    return 0 if report["successful"]==len(summary) else 1


if __name__=="__main__":
    raise SystemExit(main())
