"""Replay Word reconstruction using saved offline OCR boxes (NO inference)."""
from __future__ import annotations
import argparse
import hashlib
import shutil
import sys
import time
import traceback
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.score import load_json,write_json,select
from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder,RebuildConfig


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--corpus",type=Path,default=ROOT/"benchmark_corpus")
    p.add_argument("--split",choices=["dev","holdout","all"],default="dev")
    p.add_argument("--variant",choices=["all","clean","dim","photo"],default="all")
    p.add_argument("--limit",type=int)
    p.add_argument("--legacy",action="store_true",help="Disable V21 geometry; reproduce V20 reconstruction")
    a=p.parse_args()
    source=a.input.resolve(); dest=a.output.resolve()
    if not source.is_dir() or dest==source or source in dest.parents:
        p.error("Use a new output outside the original OCR cache")
    manifest=a.corpus/"manifest.json"
    cases=select(load_json(manifest),a.split,a.variant,a.limit)
    if not cases: p.error("No cases selected")
    meta=load_json(source/"run_meta.json") if (source/"run_meta.json").is_file() else {}
    manifest_hash=hashlib.sha256(manifest.read_bytes()).hexdigest()
    if meta.get("manifest_sha256") and meta["manifest_sha256"] != manifest_hash:
        p.error("Corpus manifest differs")
    dest.mkdir(parents=True,exist_ok=False)
    write_json(dest/"run_meta.json",{"mode":"cached_ocr_reconstruction_only",
        "preprocess":meta.get("preprocess","cached"),"manifest_sha256":manifest_hash,
        "case_ids":[c["id"] for c in cases],
        "pipeline_patch":"V20-legacy-replay" if a.legacy else "V21-adaptive-page-geometry",
        "source_pipeline_patch":meta.get("pipeline_patch","unknown"),
        "source":str(source),"note":"No OCR inference; elapsed_seconds is reconstruction only"})
    errors=0
    for i,case in enumerate(cases,1):
        sid=case["id"]; folder=source/sid; out=dest/sid; out.mkdir()
        started=time.perf_counter(); result={"case_id":sid,"status":"ok"}
        try:
            data=load_json(folder/"result_split.json")
            image=cv2.imdecode(np.fromfile(str(folder/"01_preprocessed.png"),dtype=np.uint8),cv2.IMREAD_COLOR)
            if image is None: raise ValueError("Cannot decode saved working image")
            rb=AbsoluteDocxRebuilder(RebuildConfig(enable_adaptive_page_geometry=not a.legacy))
            rb.build(image,data["boxes"],out/(sid+".docx"),out/"document_layout.json")
            write_json(out/"document_structure.json",rb.structure_report)
            write_json(out/"page_geometry.json",rb.geometry_report)
            shutil.copy2(folder/"result_split.json",out/"result_split.json")
        except Exception as e:
            errors+=1
            result.update(status="error",error=f"{type(e).__name__}: {e}")
            (out/"run.log").write_text(traceback.format_exc(),encoding="utf-8")
        result["elapsed_seconds"]=time.perf_counter()-started
        write_json(out/"run.json",result)
        print(f"{i}/{len(cases)} {sid}: {result['status']}",flush=True)
    return 1 if errors else 0


if __name__=="__main__":
    raise SystemExit(main())
