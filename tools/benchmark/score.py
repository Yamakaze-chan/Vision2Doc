"""Ground-truth metrics for OCR and editable Word; independent of model imports."""
from __future__ import annotations
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import csv
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

NS="http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W=lambda name: f"{{{NS}}}{name}"


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")


def normalize(text):
    # Keep Vietnamese accents, numbers, and symbols as far as tokenization allows.
    return unicodedata.normalize("NFC",str(text or "")).casefold()


def tokens(text):
    # Do not strip accents or merge text; punctuation and symbols count.
    return re.findall(r"\w+|[^\w\s]",normalize(text),flags=re.UNICODE)


def overlap(reference, prediction):
    a,b=Counter(tokens(reference)),Counter(tokens(prediction))
    common=sum((a&b).values())
    return common,sum(a.values()),sum(b.values())


def text_metrics(reference,prediction):
    a,b=tokens(reference),tokens(prediction)
    common,n,m=overlap(reference,prediction)
    ordered=sum(x.size for x in SequenceMatcher(None,a,b,autojunk=False).get_matching_blocks())
    return {"token_recall":common/n if n else None,"token_precision":common/m if m else (0.0 if n else None),
            "ordered_token_recall":ordered/n if n else None,
            "order_given_matched":ordered/common if common else None,
            "reference_tokens":n,"predicted_tokens":m,"matched_tokens":common}


def paragraph_text(node):
    parts=[]
    for el in node.iter():
        if el.tag==W("t"): parts.append(el.text or "")
        elif el.tag in (W("tab"), W("br"), W("cr")): parts.append(" ")
        elif el.tag==W("noBreakHyphen"): parts.append("-")
    return "".join(parts)


def flatten_docx(path):
    """Read real editable XML in document order, never OCR the embedded pictures.
    Cells represented by vMerge continuation are counted once for text.
    """
    with zipfile.ZipFile(path) as z:
        root=ET.fromstring(z.read("word/document.xml"))
    body=root.find(W("body"))
    if body is None: raise ValueError("No Word document body")
    tables=[]
    def cell_text(tc):
        return walk(tc)
    def parse_table(tbl):
        rows=tbl.findall(W("tr"))
        grid=tbl.find(W("tblGrid"))
        cols=len(grid.findall(W("gridCol"))) if grid is not None else 0
        width=cols
        cells=[]; active={}
        for r,tr in enumerate(rows):
            before=tr.find("./"+W("trPr")+"/"+W("gridBefore"))
            c=int(before.get(W("val"),"0")) if before is not None else 0
            next_active={}
            for tc in tr.findall(W("tc")):
                props=tc.find(W("tcPr"))
                span=props.find(W("gridSpan")) if props is not None else None
                cs=int(span.get(W("val"),"1")) if span is not None else 1
                vm=props.find(W("vMerge")) if props is not None else None
                mode=vm.get(W("val"),"continue") if vm is not None else None
                if mode=="continue" and c in active:
                    idx=active[c]; cells[idx]["rowspan"]+=1
                    next_active[c]=idx
                    # Don't duplicate merged content. Preserve actual nonempty continuation text.
                    extra=cell_text(tc).strip()
                    if extra: cells[idx]["text"]+="\n"+extra
                else:
                    idx=len(cells)
                    cells.append({"row":r,"col":c,"rowspan":1,"colspan":cs,"text":cell_text(tc)})
                    if mode=="restart": next_active[c]=idx
                c+=cs
            active=next_active
            width=max(width,c)
        tables.append({"rows":len(rows),"cols":width,"cells":cells})
        return "\n".join(c["text"] for c in cells)
    def walk(node):
        chunks=[]
        for el in node:
            if el.tag==W("p"):
                chunks.append(paragraph_text(el))
            elif el.tag==W("tbl"):
                chunks.append(parse_table(el))
            elif el.tag in (W("sdt"),W("sdtContent"),W("customXml")):
                chunks.append(walk(el))
        return "\n".join(chunks)
    text=walk(body)
    return {"text":text,"tables":tables,"drawings":sum(1 for _ in body.iter(W("drawing")))}


def raw_ocr_text(data):
    chunks=[]
    for box in data.get("boxes",[]):
        table=box.get("table")
        if table:
            chunks.extend(str(c.get("text") or "") for c in table.get("cells",[]))
        elif box.get("text"):
            chunks.append(str(box["text"]))
        elif box.get("latex"):
            chunks.append(str(box["latex"]))
        elif box.get("segments"):
            chunks.extend(str(s.get("text") or s.get("latex") or "") for s in box["segments"])
    return "\n".join(chunks)


def table_text(t):
    return "\n".join(c.get("text","") for c in t["cells"])


def table_metrics(expected,predicted):
    # Layout tables used for headers also occur in OOXML. Associate reference
    # data tables with predicted tables by text, not simply count all tables.
    pairs=[]
    for i,a in enumerate(expected):
        for j,b in enumerate(predicted):
            common,n,m=overlap(table_text(a),table_text(b))
            f1=2*common/(n+m) if n+m else 0
            pairs.append((f1,i,j))
    matched={}; used=set()
    for sim,i,j in sorted(pairs,reverse=True):
        if sim<.15 or i in matched or j in used: continue
        matched[i]=j; used.add(j)
    exact_shape=0; exact_spans=0; correct=0; denom=0
    for i,a in enumerate(expected):
        denom+=len(a["cells"])
        if i not in matched: continue
        b=predicted[matched[i]]
        if (a["rows"],a["cols"])==(b["rows"],b["cols"]):
            exact_shape+=1
        aset={(c["row"],c["col"],c["rowspan"],c["colspan"]) for c in a["cells"]}
        bset={(c["row"],c["col"],c["rowspan"],c["colspan"]) for c in b["cells"]}
        if aset==bset and (a["rows"],a["cols"])==(b["rows"],b["cols"]): exact_spans+=1
        lookup={(c["row"],c["col"]):c for c in b["cells"]}
        for c in a["cells"]:
            pred=lookup.get((c["row"],c["col"]))
            if pred is not None and tokens(c["text"])==tokens(pred["text"]):
                correct+=1
    n=len(expected)
    return {"reference_tables":n,"docx_tables_total":len(predicted),
            "matched_data_tables":len(matched),"table_detection_recall":len(matched)/n if n else None,
            "table_shape_accuracy":exact_shape/n if n else None,"table_span_accuracy":exact_spans/n if n else None,
            "exact_cell_text_accuracy":correct/denom if denom else None}


def pdf_metrics(pdf,truth):
    # pdftotext bbox output uses true rendered (not OOXML) page geometry.
    tool=shutil.which("pdftotext")
    if not tool:
        return {"render_error":"pdftotext not found; PDF geometry unavailable"}
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)/"bbox.html"
        result=subprocess.run([tool,"-bbox",str(pdf),str(out)],capture_output=True,timeout=90)
        if result.returncode or not out.exists():
            raise RuntimeError("pdftotext -bbox failed")
        root=ET.parse(out).getroot()
    def local(el): return el.tag.rsplit("}",1)[-1]
    pages=[e for e in root.iter() if local(e)=="page"]
    result={"rendered_pages":len(pages),"page_count_exact":len(pages)==truth["expected_pages"]}
    if len(pages)!=1 or truth["expected_pages"]!=1 or not truth.get("words"): return result
    p=pages[0]; pw,ph=float(p.get("width")),float(p.get("height"))
    rw,rh=truth["reference_size"]
    def centers(entries,ref=False):
        d=defaultdict(list)
        for text,bb in entries:
            tok=tokens(text)
            # Only single lexical words, not fragmented punctuation or numbers.
            if len(tok)==1 and len(tok[0])>=3 and any(c.isalpha() for c in tok[0]):
                x1,y1,x2,y2=bb
                w,h=(rw,rh) if ref else (pw,ph)
                d[tok[0]].append(((x1+x2)/2/w,(y1+y2)/2/h))
        return d
    a=centers(((w["text"],w["bbox"]) for w in truth["words"]),True)
    b=centers(((e.text or "",[float(e.attrib[k]) for k in ("xMin","yMin","xMax","yMax")]) for e in p.iter() if local(e)=="word"))
    anchors=sorted(k for k in a if len(a[k])==1 and len(b.get(k,[]))==1)
    distances=[math.hypot(a[k][0][0]-b[k][0][0],a[k][0][1]-b[k][0][1])/math.sqrt(2)*100 for k in anchors]
    result["pdf_unique_word_anchors"]=len(anchors)
    result["pdf_anchor_coverage"]=len(anchors)/max(1,sum(len(v)==1 for v in a.values()))
    result["pdf_anchor_median_pct_diagonal"]=statistics.median(distances) if len(distances)>=10 else None
    return result


def render_pdf(docx,render_dir):
    program=shutil.which("soffice") or shutil.which("libreoffice")
    if not program: raise RuntimeError("LibreOffice not found; use --pdf-dir for PDFs exported from Word")
    render_dir.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        profile=(Path(tmp)/"lo").resolve().as_uri()
        result=subprocess.run([program,f"-env:UserInstallation={profile}","--headless","--convert-to","pdf","--outdir",str(render_dir),str(docx)],capture_output=True,timeout=180)
    pdf=render_dir/(docx.stem+".pdf")
    if result.returncode or not pdf.exists(): raise RuntimeError("LibreOffice rendering failed")
    return pdf


def select(manifest,split="dev",variant="all",limit=None):
    rows=[x for x in manifest["cases"] if (split=="all" or x["split"]==split) and (variant=="all" or x["variant"]==variant)]
    return rows if limit is None else rows[:limit]


def score_case(case,corpus,run_root,report_dir,render=False,pdf_dir=None):
    truth=load_json(corpus/case["truth"])
    sid=case["id"]; folder=run_root/sid
    row={k:case[k] for k in ("id","template","family","split","variant")}
    row.update(status="missing",expected_pages=truth["expected_pages"],reference_visuals=truth["visual_count"])
    meta=folder/"run.json"
    if meta.exists():
        info=load_json(meta); row["elapsed_seconds"]=info.get("elapsed_seconds"); row["execution_status"]=info.get("status")
        if info.get("status")=="error": row.update(status="error",error=info.get("error"))
    raw=folder/"result_split.json"
    if raw.is_file():
        try:
            data=load_json(raw)
            # OCR order is not assumed to be reading order.
            tm=text_metrics(truth["text"],raw_ocr_text(data))
            row["ocr_token_recall"]=tm["token_recall"]
            row["ocr_token_precision"]=tm["token_precision"]
            row["pipeline_patch"]=data.get("pipeline_patch")
        except Exception as e: row["ocr_debug_error"]=str(e)
    expected=folder/(sid+".docx")
    if not expected.exists() or row.get("execution_status")=="error": return row
    try:
        doc=flatten_docx(expected)
        row.update(status="ok",**{f"word_{k}":v for k,v in text_metrics(truth["text"],doc["text"]).items()})
        row.update(table_metrics(truth["tables"],doc["tables"]))
        row["docx_drawings"]=doc["drawings"]
        if row.get("ocr_token_recall") is not None:
            row["word_minus_ocr_recall"]=row["word_token_recall"]-row["ocr_token_recall"]
    except Exception as e:
        row.update(status="error",error=str(e)); return row
    if render or pdf_dir:
        try:
            pdf=Path(pdf_dir)/(sid+".pdf") if pdf_dir else render_pdf(expected,report_dir/"pdf")
            if not pdf.is_file(): raise FileNotFoundError(pdf)
            row.update(pdf_metrics(pdf,truth))
        except Exception as e: row["render_error"]=str(e)
    return row


METRICS=("ocr_token_recall","word_token_recall","word_token_precision","word_ordered_token_recall",
         "word_order_given_matched","word_minus_ocr_recall","table_detection_recall","table_shape_accuracy",
         "table_span_accuracy","exact_cell_text_accuracy","page_count_exact","pdf_anchor_median_pct_diagonal","elapsed_seconds")


def summarize(rows):
    ok=[r for r in rows if r["status"]=="ok"]
    out={"cases":len(rows),"successful":len(ok),"errors":sum(r["status"]=="error" for r in rows),
         "missing":sum(r["status"]=="missing" for r in rows),"metrics":{}}
    for key in METRICS:
        vals=[r[key] for r in ok if isinstance(r.get(key),(int,float,bool))]
        if vals:
            out["metrics"][key]={"mean":sum(vals)/len(vals),"n":len(vals),"median":statistics.median(vals)}
    # Prevent failed/missing cases being invisible in mean recall; failures score zero here.
    if rows:
        out["success_adjusted_word_recall"]=sum(r.get("word_token_recall",0) or 0 for r in ok)/len(rows)
    return out


def make_report(corpus,run_root,report_dir,split="dev",variant="all",limit=None,render=False,pdf_dir=None):
    corpus,run_root,report_dir=map(lambda p:Path(p).resolve(),(corpus,run_root,report_dir))
    if not run_root.is_dir(): raise FileNotFoundError(run_root)
    manifest=load_json(corpus/"manifest.json")
    chosen=select(manifest,split,variant,limit)
    if not chosen: raise ValueError("No cases selected")
    report_dir.mkdir(parents=True,exist_ok=False)
    rows=[]
    for case in chosen:
        row=score_case(case,corpus,run_root,report_dir,render,pdf_dir)
        rows.append(row)
        print(f"[SCORE] {case['id']}: {row['status']}",flush=True)
    report={"schema_version":1,"manifest_sha256":hashlib.sha256((corpus/"manifest.json").read_bytes()).hexdigest(),
            "run_meta":load_json(run_root/"run_meta.json") if (run_root/"run_meta.json").exists() else {"mode":"external_unverified"},
            "render_source":"libreoffice" if render else ("external_pdf" if pdf_dir else "none"),
            "summary":summarize(rows),"by_split":{},"by_family":{},"by_variant":{},"samples":rows}
    for grouping,key in (("by_split","split"),("by_family","family"),("by_variant","variant")):
        for k in sorted({r[key] for r in rows}):
            report[grouping][k]=summarize([r for r in rows if r[key]==k])
    write_json(report_dir/"report.json",report)
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with (report_dir/"samples.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    print(json.dumps(report["summary"],ensure_ascii=False,indent=2),flush=True)
    return report


def compare_reports(base,candidate,out):
    a,b=map(load_json,(base,candidate))
    if a["manifest_sha256"]!=b["manifest_sha256"]: raise ValueError("Different corpus manifests")
    x={r["id"]:r for r in a["samples"]}; y={r["id"]:r for r in b["samples"]}
    if x.keys()!=y.keys(): raise ValueError("Different case sets; score the same split/variants")
    ma,mb=a.get("run_meta",{}),b.get("run_meta",{})
    if ma.get("mode")!=mb.get("mode") or ma.get("preprocess")!=mb.get("preprocess"):
        raise ValueError("Different run modes or preprocessing settings")
    if a.get("render_source")!=b.get("render_source"):
        raise ValueError("Different PDF rendering settings")
    delta={}
    for key in METRICS:
        paired=[(x[i][key],y[i][key]) for i in x if x[i]["status"]==y[i]["status"]=="ok" and isinstance(x[i].get(key),(int,float,bool)) and isinstance(y[i].get(key),(int,float,bool))]
        if paired: delta[key]={"paired_n":len(paired),"baseline_mean":statistics.mean(v[0] for v in paired),
                               "candidate_mean":statistics.mean(v[1] for v in paired),
                               "delta":statistics.mean(v[1]-v[0] for v in paired)}
    out=Path(out); out.parent.mkdir(parents=True,exist_ok=True)
    if out.exists(): raise FileExistsError(out)
    report={"paired_cases":len(x),"baseline_success":a["summary"]["successful"],"candidate_success":b["summary"]["successful"],
            "success_adjusted_recall_delta":b["summary"]["success_adjusted_word_recall"]-a["summary"]["success_adjusted_word_recall"],
            "new_failures":[i for i in x if x[i]["status"]=="ok" and y[i]["status"]!="ok"],
            "recovered_cases":[i for i in x if x[i]["status"]!="ok" and y[i]["status"]=="ok"],"metrics":delta}
    write_json(out,report)
    return report
