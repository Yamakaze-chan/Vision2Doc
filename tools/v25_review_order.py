"""Supplementary V24 annotation review. Does not alter the frozen V24 corpus.

The two reviewed annotations contain a left-column note recorded after the
right column. This is an annotation repair, not production OCR logic.
"""
from pathlib import Path
import argparse
from statistics import mean
import layout_benchmark as runner
from benchmark import score

ORIGINAL_MANIFEST="57f61252ac05d87f1bd0fc625c93a0ed1237bfa0d3291cc419f5f49fac6f8173"
REVIEWED_CASES={"v24_12","v24_14"}

def corrected_text(truth):
    blocks=truth["blocks"]
    note=[i for i,b in enumerate(blocks) if b["text"].startswith("Ghi chú thực hành:")]
    right=[i for i,b in enumerate(blocks) if b["text"].startswith("B. Lưu ý bổ sung")]
    if len(note)!=1 or len(right)!=1 or note[0]<=right[0]:
        raise ValueError("Unexpected reviewed annotation")
    n,r=note[0],right[0]
    if blocks[n]["bbox"][2]>=blocks[r]["bbox"][0]:
        raise ValueError("Note no longer belongs geometrically to the left lane")
    corrected=blocks[:r]+[blocks[n]]+blocks[r:n]+blocks[n+1:]
    return "\n".join(b["text"] for b in corrected)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--corpus",type=Path,required=True)
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();corpus=a.corpus.resolve();run=a.run.resolve()
    if a.output.exists():raise FileExistsError(a.output)
    if runner.checksum(corpus/"manifest.json")!=ORIGINAL_MANIFEST:
        raise ValueError("This annotation correction applies only to the frozen V24 manifest")
    manifest=score.load_json(corpus/"manifest.json")
    meta=score.load_json(run/"run_meta.json")
    if meta["manifest_sha256"]!=ORIGINAL_MANIFEST:raise ValueError("Run uses a different manifest")
    rows=[]
    for c in manifest["cases"]:
        if c["id"] not in meta["case_ids"]:continue
        runner.validate_case(corpus,c)
        sid=c["id"];target=run/sid/(sid+".docx")
        info=score.load_json(run/sid/"run.json") if (run/sid/"run.json").is_file() else {}
        if not target.is_file() or info.get("status")!="ok": rows.append({"id":sid,"status":"failed"});continue
        truth=score.load_json(corpus/c["truth"])
        try: predicted=score.flatten_docx(target)["text"]
        except Exception:rows.append({"id":sid,"status":"failed"});continue
        original=score.text_metrics(truth["text"],predicted)
        fixed=score.text_metrics(corrected_text(truth) if sid in REVIEWED_CASES else truth["text"],predicted)
        rows.append({"id":sid,"status":"ok","annotation_reviewed":sid in REVIEWED_CASES,
                     "original":original,"reviewed":fixed})
    successful=[r for r in rows if r["status"]=="ok"]
    score.write_json(a.output,{"manifest_sha256":ORIGINAL_MANIFEST,"run_mode":meta.get("mode"),
                              "note":"Supplement only; original V24 scores remain frozen.",
                              "cases":len(rows),"successful":len(successful),
                              "original_ordered_token_recall":mean(r["original"]["ordered_token_recall"] for r in successful) if successful else None,
                              "reviewed_ordered_token_recall":mean(r["reviewed"]["ordered_token_recall"] for r in successful) if successful else None,
                              "samples":rows})
if __name__=="__main__":main()
