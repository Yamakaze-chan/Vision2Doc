"""Standalone V20 benchmark. Does not change production layout or model code."""
from __future__ import annotations
import argparse
from contextlib import redirect_stdout, redirect_stderr
import hashlib
import json
from pathlib import Path
import platform
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmark.score import load_json,write_json,select,make_report,compare_reports


def fingerprint():
    paths=[ROOT/"main.py",ROOT/"app_gui"/"model_manager.py"]+sorted((ROOT/"src").rglob("*.py"))
    digest=hashlib.sha256()
    for path in paths:
        if path.is_file():
            digest.update(str(path.relative_to(ROOT)).encode()); digest.update(path.read_bytes())
    return digest.hexdigest()


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_case(corpus,case):
    for key,hash_key in (("image","sha256"),("truth","truth_sha256"),("oracle","oracle_sha256")):
        if key not in case: continue
        path=(corpus/case[key]).resolve()
        if corpus not in path.parents or not path.is_file(): raise ValueError(f"Invalid benchmark path: {path}")
        if case.get(hash_key) and checksum(path)!=case[hash_key]:
            raise ValueError(f"Benchmark checksum mismatch: {path}")


def execute(args,oracle=False):
    corpus=args.corpus.resolve()
    manifest=load_json(corpus/"manifest.json")
    chosen=select(manifest,args.split,"clean" if oracle else args.variant,args.limit)
    if not chosen: raise ValueError("No benchmark cases selected")
    for c in chosen: validate_case(corpus,c)
    out=args.output.resolve()
    if out==corpus or corpus in out.parents or out in corpus.parents:
        raise ValueError("Output must be separate from corpus")
    out.mkdir(parents=True,exist_ok=False)
    meta={"mode":"oracle_reconstruction_only" if oracle else "actual_offline_ocr",
          "preprocess":"off_ground_truth" if oracle else args.preprocess,
          "pipeline_source_sha256":fingerprint(),
          "manifest_sha256":checksum(corpus/"manifest.json"),
          "python":sys.version,"platform":platform.platform(),"case_ids":[c["id"] for c in chosen]}
    if not oracle:
        try:
            from app_gui.model_manager import ModelManager
            manager=ModelManager(ROOT)
            manager.load() # identical model initialization to desktop
            manager.configure_ai(enabled=False)
        except Exception as exc:
            meta.update(startup_error=f"{type(exc).__name__}: {exc}")
            write_json(out/"run_meta.json",meta)
            with (out/"startup_error.log").open("w",encoding="utf-8") as log:
                traceback.print_exc(file=log)
            raise
        meta["startup_seconds"]=manager.load_seconds
        bundle=manager.bundle
        meta["pipeline_patch"]=getattr(bundle.pipeline,"PIPELINE_PATCH_VERSION","unknown")
        meta["models"]={"layout":"PP-DocLayout_plus-L","text":"vgg_transformer","formula":"PP-FormulaNet_plus-S"}
    else:
        import cv2
        import numpy as np
        from src.reconstruction.docx_rebuilder_flow import AbsoluteDocxRebuilder
        meta["pipeline_patch"]="oracle (source SHA identifies rebuild code)"
    write_json(out/"run_meta.json",meta)
    failures=0
    for i,case in enumerate(chosen,1):
        sid=case["id"]; folder=out/sid; folder.mkdir()
        path=corpus/case["image"]
        result={"case_id":sid,"status":"ok"}
        print(f"[{i}/{len(chosen)}] {sid}",flush=True)
        started=time.perf_counter()
        try:
            with (folder/"run.log").open("w",encoding="utf-8",errors="replace") as log,redirect_stdout(log),redirect_stderr(log):
                if oracle:
                    image=cv2.imdecode(np.fromfile(str(path),dtype=np.uint8),cv2.IMREAD_COLOR)
                    if image is None: raise ValueError(f"Failed to decode {path}")
                    data=load_json(corpus/case["oracle"])
                    rb=AbsoluteDocxRebuilder()
                    rb.build(image,data["boxes"],folder/(sid+".docx"),folder/"document_layout.json")
                    write_json(folder/"document_structure.json",rb.structure_report)
                else:
                    manager.process_image(path,folder,preprocess_settings={"mode":args.preprocess})
                if not (folder/(sid+".docx")).is_file(): raise RuntimeError("Expected DOCX not found")
        except Exception as e:
            failures+=1
            result.update(status="error",error=f"{type(e).__name__}: {e}")
            with (folder/"run.log").open("a",encoding="utf-8",errors="replace") as log:
                traceback.print_exc(file=log)
        result["elapsed_seconds"]=time.perf_counter()-started
        write_json(folder/"run.json",result)
        print(f"  {result['status']} ({result['elapsed_seconds']:.2f}s)",flush=True)
    print(f"Completed: {len(chosen)-failures}/{len(chosen)}; results: {out}")
    return 1 if failures else 0


def common(p,variants=True):
    p.add_argument("--corpus",type=Path,default=ROOT/"benchmark_corpus")
    p.add_argument("--split",choices=["dev","holdout","all"],default="dev")
    if variants: p.add_argument("--variant",choices=["clean","dim","photo","all"],default="all")
    p.add_argument("--limit",type=int,default=None,help="First N selected cases, useful for smoke test")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    cmd=parser.add_subparsers(dest="command",required=True)
    g=cmd.add_parser("generate",help="Regenerate synthetic corpus to a NEW path (fonts may differ)")
    g.add_argument("destination",type=Path); g.add_argument("--font-dir",type=Path)
    run=cmd.add_parser("run",help="Run real offline OCR using desktop ModelManager")
    common(run); run.add_argument("--output",type=Path,required=True)
    run.add_argument("--preprocess",choices=["auto","off"],default="auto")
    oracle=cmd.add_parser("oracle",help="Run Word reconstruction using perfect reference boxes, clean cases only")
    common(oracle,False); oracle.add_argument("--output",type=Path,required=True)
    score=cmd.add_parser("score",help="Evaluate outputs without loading any OCR model")
    common(score); score.add_argument("--input",required=True,type=Path); score.add_argument("--report",required=True,type=Path)
    pdf=score.add_mutually_exclusive_group()
    pdf.add_argument("--render",action="store_true",help="Optional render via LibreOffice and pdftotext")
    pdf.add_argument("--pdf-dir",type=Path,help="Use manually rendered <case_id>.pdf files")
    comp=cmd.add_parser("compare",help="Paired scores on identical sample set")
    comp.add_argument("baseline",type=Path); comp.add_argument("candidate",type=Path); comp.add_argument("--output",required=True,type=Path)
    args=parser.parse_args()
    if getattr(args,"limit",None) is not None and args.limit<=0: parser.error("--limit must be positive")
    if args.command=="generate":
        import os
        from benchmark.generate import generate
        if args.font_dir: os.environ["BENCHMARK_FONT_DIR"]=str(args.font_dir)
        generate(args.destination); return 0
    if args.command=="run": return execute(args)
    if args.command=="oracle": return execute(args,True)
    if args.command=="score":
        meta=args.input/"run_meta.json"
        if meta.exists():
            m=load_json(meta)
            if m.get("manifest_sha256")!=checksum(args.corpus/"manifest.json"):
                parser.error("Corpus manifest differs from the one used in run")
            selected=select(load_json(args.corpus/"manifest.json"),args.split,args.variant,args.limit)
            if [c["id"] for c in selected]!=m["case_ids"]:
                parser.error("Score must use exactly the same --split, --variant and --limit as run (oracle: --variant clean)")
        root=args.corpus.resolve()
        for c in select(load_json(root/"manifest.json"),args.split,args.variant,args.limit):
            validate_case(root,c)
        result=make_report(args.corpus,args.input,args.report,args.split,args.variant,args.limit,args.render,args.pdf_dir)
        return 1 if result["summary"]["successful"]!=result["summary"]["cases"] else 0
    if args.command=="compare":
        print(json.dumps(compare_reports(args.baseline,args.candidate,args.output),ensure_ascii=False,indent=2)); return 0


if __name__=="__main__":
    raise SystemExit(main())
