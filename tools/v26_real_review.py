"""Screen frozen real-image structural references; never report full OCR accuracy."""
from __future__ import annotations
import argparse, csv, hashlib, json, sys, unicodedata, re
from pathlib import Path
from zipfile import ZipFile
import xml.etree.ElementTree as ET
from collections import Counter
from benchmark.score import flatten_docx, render_pdf, pdf_metrics, load_json, write_json
from layout_benchmark import validate_case
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.core.output_safety import inspect_docx

EXPECTED_PATCH="V26-generalization-stabilization"
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def norm(s): return re.sub(r"\s+"," ",unicodedata.normalize("NFC",s).casefold()).strip()
def screen(docx,truth):
    info=inspect_docx(docx)
    flat=flatten_docx(docx)
    text=norm(flat["text"])
    missing=[v for v in truth["text_probes"] if norm(v) not in text]
    # Do not remove punctuation or normalize away separator errors.
    num_missing=[v for v in truth["numeric_probes"] if not re.search(r"(?<!\d)"+re.escape(norm(v))+r"(?!\d)",text)]
    actual=Counter((x["rows"],x["cols"]) for x in flat["tables"])
    expected=Counter(map(tuple,truth["expected_data_table_shapes"]))
    flags=[]
    if not info["text_characters"]: flags.append("no_editable_text")
    if missing: flags.append("missing_selected_text_probe")
    if num_missing: flags.append("missing_exact_numeric_probe")
    if expected-actual: flags.append("data_table_shape_candidate_missing")
    if info["drawings"]<truth["min_visual_candidates"]: flags.append("visual_candidate_count_low")
    if truth["expected_native_math"] and not info["equations"]: flags.append("no_native_equation")
    # Presence is only evidence, not semantic correctness or coverage.
    with ZipFile(docx) as z:
        body=ET.fromstring(z.read("word/document.xml"))
    forbidden=[e.tag.rsplit("}",1)[-1] for e in body.iter() if e.tag.rsplit("}",1)[-1] in ("txbxContent","framePr","textbox")]
    if forbidden: flags.append("textbox_or_frame_detected")
    return {"docx_integrity":info,"table_shapes":[list(x) for x,n in actual.items() for _ in range(n)],
            "missing_text_probes":missing,"missing_numeric_probes":num_missing,
            "screening_flags":flags,"manual_review_required":True,
            "textbox_frame_elements":len(forbidden)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",required=True,type=Path);p.add_argument("--run",required=True,type=Path)
    p.add_argument("--report",required=True,type=Path)
    g=p.add_mutually_exclusive_group();g.add_argument("--render",action="store_true");g.add_argument("--pdf-dir",type=Path)
    a=p.parse_args(); corpus=a.corpus.resolve(); run=a.run.resolve(); report=a.report.resolve()
    manifest=load_json(corpus/"manifest.json");meta=load_json(run/"run_meta.json")
    if manifest.get("schema")!="v26_real_partial_reference_v1": p.error("Wrong manifest schema")
    if meta.get("mode")!="actual_offline_ocr" or meta.get("pipeline_patch")!=EXPECTED_PATCH or meta.get("preprocess")!="auto": p.error("Require actual V26 offline OCR with auto preprocessing")
    if meta.get("manifest_sha256")!=sha(corpus/"manifest.json"): p.error("Manifest changed")
    cases=manifest["cases"]
    if meta.get("case_ids")!=[c["id"] for c in cases]: p.error("Run must include full corpus in manifest order")
    for c in cases: validate_case(corpus,c)
    if any(report==x or x in report.parents or report in x.parents for x in (corpus,run)): p.error("Report must be separate")
    report.mkdir(parents=True,exist_ok=False)
    rows=[]
    for c in cases:
        sid=c["id"]; truth=load_json(corpus/c["truth"]);folder=run/sid;docx=folder/(sid+".docx")
        row={k:c[k] for k in ("id","family","document_id","page_index","scope","source")}
        row.update(notes=truth["notes"],reference_probes=truth["text_probes"],reference_numeric_probes=truth["numeric_probes"],reference_table_shapes=truth["expected_data_table_shapes"],expected_native_math=truth["expected_native_math"],min_visual_candidates=truth["min_visual_candidates"],expected_pages=truth["expected_pages"],manual_review_required=True,screening_flags=[])
        try:
            execution=load_json(folder/"run.json")
            if execution.get("case_id")!=sid or execution.get("status")!="ok": raise ValueError("Missing or unsuccessful conversion")
            row["elapsed_seconds"]=execution.get("elapsed_seconds")
            row.update(screen(docx,truth));row["conversion_status"]="ok"
            integrity=folder/"conversion_integrity.json"
            if integrity.is_file():
                row["conversion_integrity"]=load_json(integrity)
                if row["conversion_integrity"].get("fallback_regions"): row["screening_flags"].append("explicit_image_fallback_requires_review")
            else: row["screening_flags"].append("conversion_integrity_report_missing")
            if a.render or a.pdf_dir:
                try:
                    pdf=render_pdf(docx,report/"pdf") if a.render else a.pdf_dir/(sid+".pdf")
                    result=pdf_metrics(pdf,truth)
                    row.update(result)
                    if result.get("page_count_exact") is False: row["screening_flags"].append("rendered_page_count_mismatch")
                    if "render_error" in result: row["screening_flags"].append("page_count_unverified")
                except Exception as exc: row["render_error"]=str(exc); row["screening_flags"].append("page_count_unverified")
            else: row["render_status"]="not_requested"
        except Exception as exc:
            row["conversion_status"]="error";row["error"]=str(exc);row["screening_flags"].append("conversion_or_docx_integrity_error")
        rows.append(row)
    flags=Counter(flag for r in rows for flag in set(r["screening_flags"]))
    summary={"cases":len(rows),"successful":sum(r["conversion_status"]=="ok" for r in rows),"screening_flags_by_type":dict(flags),"cases_with_flags":sum(bool(r["screening_flags"]) for r in rows),"rendered_page_count_verified":sum("page_count_exact" in r for r in rows),"manual_review_pending":len(rows),"full_text_metrics_available":False}
    write_json(report/"report.json",{"evaluation_type":"partial_structural_screening_not_full_ground_truth","run_meta":meta,"summary":summary,"cases":rows})
    cols=["id","family","scope","document_id","page_index","conversion_status","notes","automatic_flags","missing_content","reading_order","layout","table_structure_and_cell_content","visual_content","formula_content","critical_numeric_symbols","editability","page_count","severity","reviewer_notes"]
    with (report/"manual_review.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader()
        for r in rows:
            x={k:r[k] for k in cols if k in r};x["automatic_flags"]=";".join(r["screening_flags"]);w.writerow(x)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return int(summary["successful"]!=summary["cases"])
if __name__=="__main__": raise SystemExit(main())
