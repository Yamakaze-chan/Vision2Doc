"""Replay ONLY V23 formatting on V22 Word/JSON/images, no OCR or cv2."""
from __future__ import annotations
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

from PIL import Image
from docx import Document

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.reconstruction.layout_fidelity import apply_layout_fidelity_safe


def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def write(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",required=True,type=Path)
    parser.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    src,out=args.input.resolve(),args.output.resolve()
    if not src.is_dir() or out==src or src in out.parents:
        parser.error("Use a new output directory outside the V22 input")
    meta=read(src/"run_meta.json")
    if meta.get("pipeline_patch")!="V22-line-integrity":
        parser.error("Expected original V22 benchmark run")
    out.mkdir(parents=True,exist_ok=False)
    meta.update(mode="cached_v22_docx_formatting_only",source_pipeline_patch=meta["pipeline_patch"],
                pipeline_patch="V23-layout-fidelity",
                note="Formatting only, using original V22 DOCX, working image and JSON; timings not end-to-end OCR.")
    write(out/"run_meta.json",meta)
    errors=0
    for sid in meta["case_ids"]:
        if Path(sid).name!=sid:
            raise ValueError("Invalid case ID")
        source,dest=src/sid,out/sid
        dest.mkdir()
        tick=time.perf_counter()
        try:
            data=read(source/"result_split.json")
            layout=read(source/"document_layout.json")
            structure=read(source/"document_structure.json")
            geometry=read(source/"page_geometry.json")
            doc=Document(source/(sid+".docx"))
            with Image.open(source/"01_preprocessed.png") as im:
                tables=[{"coordinate":b["coordinate"],"table":b["table"]} for b in data["boxes"] if b.get("table")]
                rebuilt,report=apply_layout_fidelity_safe(doc,im.convert("RGB"),layout,structure,geometry,tables)
            geometry["layout_fidelity_v23"]=report
            if report.get("error"):
                print(sid,"fallback:",report["error"],flush=True)
            rebuilt.save(dest/(sid+".docx"))
            for name in ("result_split.json","document_layout.json","document_structure.json","line_integrity_report.json"):
                shutil.copy2(source/name,dest/name)
            write(dest/"page_geometry.json",geometry)
            write(dest/"run.json",{"case_id":sid,"status":"ok","elapsed_seconds":time.perf_counter()-tick})
            print(sid,len(report["changes"]),report.get("error",""),flush=True)
        except Exception as exc:
            errors+=1
            write(dest/"run.json",{"case_id":sid,"status":"error","error":f"{type(exc).__name__}: {exc}"})
            print(sid,"error",exc,flush=True)
    return int(errors>0)


if __name__=="__main__":
    raise SystemExit(main())
