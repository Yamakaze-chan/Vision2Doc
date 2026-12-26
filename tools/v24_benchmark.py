"""V24 evaluation/intake layer; no production OCR or layout modifications."""
from __future__ import annotations
import argparse, collections, csv, hashlib, json, re, shutil, sys, unicodedata, zipfile
from difflib import SequenceMatcher
from pathlib import Path
from xml.etree import ElementTree as ET
import layout_benchmark as runner
from benchmark import score as old

ROOT=Path(__file__).resolve().parents[1]
MO='http://schemas.openxmlformats.org/officeDocument/2006/math'
W=old.W
EXT={'.png','.jpg','.jpeg','.bmp','.webp'}
FAMILIES={'administrative','complex_table','columns','visual','formula','multipage','degraded','other'}
SENSITIVE=re.compile(r'\d|[°±−–—%×÷≤≥≠∩²³₂₁⁰¹µΩ€₫$]|[?+*/=−-]|[A-Za-z]+[-/.][A-Za-z0-9]')
def norm(s): return unicodedata.normalize('NFC',str(s or ''))
def exact_tokens(s):
    # Do NOT lowercase, strip punctuation, normalize hyphens or change numeric values.
    return re.findall(r'\w+|[^\w\s]',norm(s),re.UNICODE)
def critical_tokens(s):
    # Full whitespace-delimited token protects entire identifiers, decimals, dates, units.
    return [t for t in norm(s).split() if SENSITIVE.search(t)]
def diff_critical(ref,pred):
    a,b=critical_tokens(ref),critical_tokens(pred)
    counts_a,counts_b=collections.Counter(a),collections.Counter(b)
    missing=list((counts_a-counts_b).elements()); added=list((counts_b-counts_a).elements())
    # Sequence-level mismatches preserve context in output; moved tokens may be flagged.
    return missing,added

def read_doc(path):
    d=old.flatten_docx(path)
    with zipfile.ZipFile(path) as z:
        body=ET.fromstring(z.read('word/document.xml')).find(W('body'))
    d['equations']=[''.join(e.itertext()) for e in body.iter(f'{{{MO}}}oMath')]
    d['textbox_count']=sum(1 for e in body.iter() if e.tag in {W('txbxContent'),W('framePr')})
    return d

def issues_for(truth,doc):
    issues=[]
    def add(code,priority,where,expected,observed,detail=''):
        issues.append(dict(code=code,priority=priority,location=where,expected=expected,observed=observed,detail=detail))
    reference,pred=truth['text'],doc['text']
    missing,added=diff_critical(reference,pred)
    if missing or added:
        add('critical_token_difference','P1','document',missing,added,'Exact token inventory; not an automatic correction or proof of substitution.')
    a,b=exact_tokens(reference),exact_tokens(pred)
    matcher=SequenceMatcher(None,a,b,autojunk=False)
    for tag,i,j,k,l in matcher.get_opcodes():
        if tag=='equal':continue
        sa=' '.join(a[i:j]); sb=' '.join(b[k:l])
        if SENSITIVE.search(sa) or SENSITIVE.search(sb):
            add('critical_context_review','P1',f'tokens {i+1}–{j}',sa,sb,'Alignment hypothesis; reordered blocks may trigger this too.')
    # Search contiguous windows in the predicted sequence using matching blocks
    # against each reference region; use multiset coverage only as a secondary signal.
    # Full disappearance is a candidate, not confirmed loss without human review.
    block_positions=[]
    for i,block in enumerate(truth['blocks']):
        if block['kind']!='text': continue
        ta=old.tokens(block['text']); tb=old.tokens(pred)
        if not ta: continue
        counts=collections.Counter(ta)
        recall=sum((counts&collections.Counter(tb)).values())/len(ta)
        sm=SequenceMatcher(None,ta,tb,autojunk=False)
        hits=[m for m in sm.get_matching_blocks() if m.size]
        longest=max(hits,key=lambda m:m.size,default=None)
        longest_ratio=longest.size/len(ta) if longest else 0
        if recall<.7 or (len(ta)>=8 and longest_ratio<.35):
            add('possible_block_loss_or_fragmentation','P1',f'block {i+1}',block['text'],'',f'inventory recall={recall:.3f}; longest contiguous match={longest_ratio:.3f}')
        if longest and longest_ratio>=.65: block_positions.append((i,longest.b))
    for prev,cur in zip(block_positions,block_positions[1:]):
        if cur[1]<prev[1]:
            add('possible_reading_order','P2',f'blocks {prev[0]+1}, {cur[0]+1}','reference order','inverted strongest matching positions','Human review required; repeated text can mislead.')
    tm=old.text_metrics(reference,pred)
    if tm['order_given_matched'] is not None and tm['order_given_matched']<.97:
        add('ordered_token_gap','P2','document',.97,tm['order_given_matched'],'Screening threshold, not a release criterion.')
    # Associate data tables using same text similarity as baseline; layout tables not counted.
    pairs=[]
    for i,x in enumerate(truth['tables']):
        for j,y in enumerate(doc['tables']):
            c,n,m=old.overlap(old.table_text(x),old.table_text(y))
            pairs.append((2*c/(n+m) if n+m else 0,i,j))
    matched={}; used=set()
    for sim,i,j in sorted(pairs,reverse=True):
        if sim>=.15 and i not in matched and j not in used: matched[i]=j; used.add(j)
    shape=lambda t:(t['rows'],t['cols'],sorted((c['row'],c['col'],c['rowspan'],c['colspan']) for c in t['cells']))
    for i,x in enumerate(truth['tables']):
        where=f'table {i+1}'
        if i not in matched:
            add('missing_or_unmatched_table','P1',where,shape(x),None); continue
        y=doc['tables'][matched[i]]
        if shape(x)!=shape(y): add('table_shape_or_span','P1',where,shape(x),shape(y))
        lookup={(c['row'],c['col']):c for c in y['cells']}
        for c in x['cells']:
            location=f'{where} row {c["row"]+1} col {c["col"]+1}'
            z=lookup.get((c['row'],c['col']))
            if z is None:
                add('missing_cell','P1',location,c['text'],None); continue
            if exact_tokens(c['text'])!=exact_tokens(z['text']):
                miss,plus=diff_critical(c['text'],z['text'])
                priority='P1' if miss or plus or (c['text'].strip() and not z['text'].strip()) else 'P2'
                add('cell_text_difference',priority,location,c['text'],z['text'])
    if doc['drawings']<truth['visual_count']:
        add('visual_count_shortfall','P1','document',truth['visual_count'],doc['drawings'],'Drawing count is not proof of figure identity.')
    if truth['visual_count'] or doc['drawings']:
        add('visual_identity_review','REVIEW','document',truth['visual_count'],doc['drawings'],'Compare image crop, content, placement and extras manually.')
    if len(doc['equations'])!=len(truth['formulas']):
        add('equation_count_difference','P1','document',len(truth['formulas']),len(doc['equations']),'OMML node count; split/merged formulas may affect count.')
    if truth['formulas'] or doc['equations']:
        add('equation_semantic_review','REVIEW','document',[x.get('latex',x.get('display')) for x in truth['formulas']],doc['equations'],'Native OMML count does not establish mathematical correctness. Compare against input image.')
    if doc['textbox_count']: add('textbox_or_frame','P1','document',0,doc['textbox_count'])
    return issues

def validate_truth(t):
    for k in ('text','blocks','tables','words','visual_count','expected_pages','reference_size','formulas'):
        if k not in t: raise ValueError('Missing ground truth key: '+k)
    if not isinstance(t['text'],str) or not t['text'].strip(): raise ValueError('Empty ground truth text')
    if not t['blocks'] or any(b.get('kind') not in {'text','table'} or not isinstance(b.get('text'),str) for b in t['blocks']):
        raise ValueError('Invalid or empty blocks')
    if exact_tokens(t['text'])!=exact_tokens(' '.join(b['text'] for b in t['blocks'])): raise ValueError('Text and ordered blocks disagree')
    if len(t['reference_size'])!=2 or any(not isinstance(v,int) or v<=0 for v in t['reference_size']): raise ValueError('Invalid reference_size')
    if t['expected_pages']!=1: raise ValueError('V24 evaluates single input page per DOCX')
    if not isinstance(t['visual_count'],int) or t['visual_count']<0 or not isinstance(t['formulas'],list): raise ValueError('Invalid visual or formula truth')
    for f in t['formulas']:
        if not isinstance(f,dict) or not (f.get('latex') or f.get('display')): raise ValueError('Formula truth requires display or latex')
    for tbl in t['tables']:
        nr,nc=tbl['rows'],tbl['cols']; occupied=set()
        if nr<=0 or nc<=0: raise ValueError('Invalid table dimensions')
        for c in tbl['cells']:
            r,col,rs,cs=(c[k] for k in ('row','col','rowspan','colspan'))
            if min(r,col)<0 or min(rs,cs)<1 or r+rs>nr or col+cs>nc or not isinstance(c['text'],str): raise ValueError('Invalid cell')
            slots={(a,b) for a in range(r,r+rs) for b in range(col,col+cs)}
            if occupied&slots: raise ValueError('Overlapping cells')
            occupied|=slots
        if len(occupied)!=nr*nc: raise ValueError('Missing table slots')
    if sum(b['kind']=='table' for b in t['blocks'])!=len(t['tables']): raise ValueError('Table blocks and table list disagree')

def validate(root):
    root=root.resolve(); m=old.load_json(root/'manifest.json')
    if m.get('dataset_kind') not in ('synthetic','real'): raise ValueError('Unknown dataset_kind')
    ids=set(); hashes=set()
    for case in m['cases']:
        sid=case['id']
        if not re.fullmatch(r'[A-Za-z0-9_-]+',sid) or sid in ids: raise ValueError('Invalid or duplicate case ID')
        if Path(case['image']).stem!=sid: raise ValueError('Image stem must equal case ID')
        if case['sha256'] in hashes: raise ValueError('Duplicate image bytes')
        ids.add(sid); hashes.add(case['sha256'])
        for k in ('sha256','truth_sha256'):
            if not re.fullmatch(r'[0-9a-f]{64}',case[k]): raise ValueError('Missing hash')
        runner.validate_case(root,case)
        validate_truth(old.load_json(root/case['truth']))
    if not ids: raise ValueError('Empty dataset')
    return m

def intake(source,root):
    from PIL import Image
    root.mkdir(parents=True,exist_ok=False); (root/'images').mkdir(); (root/'ground_truth').mkdir()
    cases=[]
    for i,p in enumerate(sorted(x for x in source.iterdir() if x.is_file() and x.suffix.lower() in EXT),1):
        sid=f'real_{i:03d}'; target=root/'images'/(sid+p.suffix.lower()); shutil.copyfile(p,target)
        with Image.open(target) as im: size=list(im.size); im.verify()
        t=dict(annotation_complete=False,text='',blocks=[],tables=[],words=[],visual_count=0,formulas=[],expected_pages=1,reference_size=size)
        rel=f'ground_truth/{sid}.json'; old.write_json(root/rel,t)
        cases.append(dict(id=sid,template=p.stem,family='other',split='holdout',variant='photo',image=target.relative_to(root).as_posix(),truth=rel))
    if not cases: raise ValueError('No supported images')
    old.write_json(root/'manifest.draft.json',dict(schema_version=1,dataset_kind='real',description='User-provided real images; manual ground truth required',cases=cases))
    print(f'{len(cases)} cases copied. Annotate before freeze.')

def freeze(root):
    draft=old.load_json(root/'manifest.draft.json')
    dest=root/'manifest.json'
    if dest.exists(): raise FileExistsError('Frozen manifest exists; use new corpus directory')
    for c in draft['cases']:
        t=old.load_json(root/c['truth'])
        if t.get('annotation_complete') is not True: raise ValueError('Annotation incomplete: '+c['id'])
        validate_truth(t)
        if c['family'] not in FAMILIES: raise ValueError('Invalid family')
        c['sha256']=runner.checksum(root/c['image']); c['truth_sha256']=runner.checksum(root/c['truth'])
    old.write_json(dest,draft)
    try: validate(root)
    except Exception: dest.unlink(); raise

def audit(corpus,run,report):
    m=validate(corpus); base=old.load_json(report/'report.json'); meta=old.load_json(run/'run_meta.json')
    if base['manifest_sha256']!=runner.checksum(corpus/'manifest.json') or meta['manifest_sha256']!=base['manifest_sha256']:
        raise ValueError('Manifest mismatch')
    ids=[row['id'] for row in base['samples']]
    if ids!=meta['case_ids']: raise ValueError('Case mismatch')
    byid={c['id']:c for c in m['cases']}; issues=[]; pages=[]
    def emit(sid,code,priority,expected,observed,detail=''):
        issues.append(dict(case_id=sid,code=code,priority=priority,location='document',expected=expected,observed=observed,detail=detail))
    for row in base['samples']:
        sid=row['id']; c=byid[sid]; t=old.load_json(corpus/c['truth'])
        start=len(issues)
        raw_missing=None; raw_added=None; word_missing=None; word_added=None
        raw_path=run/sid/'result_split.json'
        if raw_path.is_file():
            try:
                raw=old.raw_ocr_text(old.load_json(raw_path))
                raw_missing,raw_added=diff_critical(t['text'],raw)
            except Exception: pass
        if row['status']!='ok':
            emit(sid,'conversion_failed','P1','valid DOCX',row.get('error',row['status']))
        else:
            try:
                doc=read_doc(run/sid/(sid+'.docx'))
                word_missing,word_added=diff_critical(t['text'],doc['text'])
                issues.extend(dict(case_id=sid,**x) for x in issues_for(t,doc))
            except Exception as e: emit(sid,'audit_error','P1','readable OOXML',str(e))
            if row.get('page_count_exact') is False: emit(sid,'page_count_wrong','P1',t['expected_pages'],row.get('rendered_pages'))
            elif row.get('page_count_exact') is None: emit(sid,'page_count_unverified','REVIEW',t['expected_pages'],None,row.get('render_error','PDF rendering not requested'))
            if row.get('pdf_anchor_median_pct_diagonal') is None: emit(sid,'geometry_unverified','REVIEW','Enough unique matched word anchors',None)
        subset=issues[start:]
        pages.append(dict(id=sid,family=c['family'],variant=c['variant'],status=row['status'],document_id=c.get('document_id'),page_index=c.get('page_index'),p1=sum(x['priority']=='P1' for x in subset),p2=sum(x['priority']=='P2' for x in subset),review=sum(x['priority']=='REVIEW' for x in subset),pdf_pages=row.get('rendered_pages'),token_recall=row.get('word_token_recall'),geometry_pct=row.get('pdf_anchor_median_pct_diagonal'),raw_missing_critical_tokens=raw_missing,raw_added_critical_tokens=raw_added,word_missing_critical_tokens=word_missing,word_added_critical_tokens=word_added))
    out=dict(dataset_kind=m['dataset_kind'],manifest_sha256=base['manifest_sha256'],run_meta=meta,screening_only=True,cases=len(pages),cases_with_p1=sum(p['p1']>0 for p in pages),cases_with_p2=sum(p['p2']>0 for p in pages),counts_by_code=dict(collections.Counter(i['code'] for i in issues)),pages=pages,issues=issues)
    old.write_json(report/'v24_audit.json',out)
    with (report/'v24_issues.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['case_id','priority','code','location','expected','observed','detail']); w.writeheader()
        # Excel-safe user OCR strings, preserve exact strings in JSON.
        for row in issues:
            safe={}
            for k,v in row.items():
                s=v if isinstance(v,str) else json.dumps(v,ensure_ascii=False)
                safe[k]="'"+s if s.startswith(('=','+','-','@','\t','\r','\n')) else s
            w.writerow(safe)
    with (report/'v24_review.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f); w.writerow(['case_id','family','variant','P1_flags','P2_flags','status','confirmed_content_loss','confirmed_wrong_number_or_symbol','confirmed_reading_order','confirmed_table_error','confirmed_visual_error','confirmed_formula_error','confirmed_layout_error','notes'])
        for p in pages: w.writerow([p['id'],p['family'],p['variant'],p['p1'],p['p2'],p['status'],*(['']*8)])
    print(f"V24 screening: {out['cases_with_p1']}/{out['cases']} pages flagged P1; review required.")

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('validate'); q.add_argument('corpus',type=Path)
    q=sub.add_parser('intake'); q.add_argument('source',type=Path); q.add_argument('corpus',type=Path)
    q=sub.add_parser('freeze'); q.add_argument('corpus',type=Path)
    q=sub.add_parser('audit'); q.add_argument('--corpus',required=True,type=Path); q.add_argument('--run',required=True,type=Path); q.add_argument('--report',required=True,type=Path)
    a=p.parse_args()
    if a.cmd=='validate': print(f"Validated {len(validate(a.corpus)['cases'])} cases")
    elif a.cmd=='intake': intake(a.source,a.corpus)
    elif a.cmd=='freeze': freeze(a.corpus)
    else: audit(a.corpus,a.run,a.report)
if __name__=='__main__': main()
