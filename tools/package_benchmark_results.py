"""Package benchmark evidence without duplicate debug images or tile crops."""
import argparse
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED

EVIDENCE={
    "run_meta.json","run.json","run.log","result_split.json","result_full.txt",
    "01_preprocessed.png","layout_boxes_clean.json","layout_boxes_raw.json",
    "layout_refinement_report.json","document_layout.json","document_structure.json",
    "page_geometry.json","preprocess_info.json","line_integrity_report.json",
    "residual_recovery_report.json","merged_row_repairs.json",
    "final_line_overlap_removed.json","visual_owned_lines.json",
    "visual_validation_report.json","layout_boxes_validated.json","ocr_reliability_report.json","formula_validation_report.json","conversion_integrity.json"
}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--score",required=True,type=Path,nargs="+")
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    run=a.run.resolve()
    scores=[x.resolve() for x in a.score]
    out=a.output.resolve()
    if out.exists():p.error("Output already exists; choose a new ZIP")
    if not (run/"run_meta.json").is_file():p.error("Invalid run directory (run_meta.json missing)")
    if any(not (s/"report.json").is_file() for s in scores):p.error("Score report.json missing")
    if len({x.name for x in [run,*scores]})!=len(scores)+1:p.error("Directories must have unique basenames")
    out.parent.mkdir(parents=True,exist_ok=True)
    count=0
    with ZipFile(out,"x",ZIP_DEFLATED,compresslevel=5) as z:
        for f in sorted(run.rglob("*")):
            if f.is_file() and (f.name in EVIDENCE or f.suffix.lower()==".docx"):
                z.write(f,run.name+"/"+f.relative_to(run).as_posix());count+=1
        for root in scores:
            for f in sorted(root.rglob("*")):
                if f.is_file() and f.suffix.lower() in (".json",".csv",".pdf"):
                    z.write(f,root.name+"/"+f.relative_to(root).as_posix());count+=1
    with ZipFile(out) as z:
        if z.testzip() is not None:raise RuntimeError("ZIP integrity check failed")
    print(f"Saved {out.name}: {count} files, {out.stat().st_size/1048576:.1f} MiB")
    return 0


if __name__=="__main__":raise SystemExit(main())
