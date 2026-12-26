"""Package V24 evidence; include manifest/truth; never include original input photos by default."""
import argparse, zipfile
from pathlib import Path
from package_benchmark_results import EVIDENCE
from v24_benchmark import validate
from benchmark.score import load_json

def main():
    p=argparse.ArgumentParser()
    for k in ('corpus','run','report','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args(); m=validate(a.corpus); meta=load_json(a.run/'run_meta.json')
    if not (a.report/'v24_audit.json').is_file(): raise ValueError('Missing audit')
    if a.output.exists(): raise FileExistsError(a.output)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(a.output,'x',zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for root,folder in [(a.run,'run'),(a.report,'score')]:
            for f in sorted(root.rglob('*')):
                if f.is_file() and (f.name in EVIDENCE or f.suffix.lower() in ('.docx','.pdf','.json','.csv','.log','.txt') or (folder=='run' and f.name=='01_preprocessed.png')):
                    z.write(f,folder+'/'+f.relative_to(root).as_posix())
        z.write(a.corpus/'manifest.json','corpus/manifest.json')
        for c in m['cases']:
            if c['id'] in meta['case_ids']: z.write(a.corpus/c['truth'],'corpus/'+c['truth'])
    with zipfile.ZipFile(a.output) as z:
        if z.testzip(): raise RuntimeError('Corrupt archive')
    print(a.output)
if __name__=='__main__': main()
