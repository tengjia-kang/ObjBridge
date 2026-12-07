"""CPU evaluation of the original 56-setting matrix (or an explicitly selected cell)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from objbridge.core import DATASETS, METHODS, ENCODERS, METRICS, load_validated, evaluate, select_alpha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache-root', type=Path, required=True, help='Contains caches/ and galleries/')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--dataset', choices=DATASETS)
    p.add_argument('--method', choices=METHODS)
    p.add_argument('--encoder', choices=ENCODERS)
    a=p.parse_args()
    records=[]
    for d in ([a.dataset] if a.dataset else DATASETS):
      for m in ([a.method] if a.method else METHODS):
       for e in ([a.encoder] if a.encoder else ENCODERS):
        base=a.cache_root/'caches'/d/m/e
        splits={}; hashes={}
        for split in ('val','test'):
            gallery_path=a.cache_root/'galleries'/d/f'{split}.json'
            gallery=json.loads(gallery_path.read_text())
            context=base/f'{split}_full.jsonl'; target=base/f'{split}_target.jsonl'
            for path in (gallery_path,context,target):
                digest=hashlib.sha256()
                with path.open('rb') as f:
                    for block in iter(lambda:f.read(1024*1024), b''): digest.update(block)
                hashes[str(path.relative_to(a.cache_root))]=digest.hexdigest()
            splits[split]=load_validated(context,target,gallery)
        alpha,val=select_alpha(splits['val'],0.5,'raw')
        records.append({'dataset':d,'method':m,'encoder':e,'alpha':alpha,
            'validation':val,'global':evaluate(splits['test'],0,0.5,'raw'),
            'objbridge':evaluate(splits['test'],alpha,0.5,'raw'),'input_sha256':hashes})
    macro={s:{k:sum(r[s][k] for r in records)/len(records) for k in METRICS} for s in ('global','objbridge')}
    result={'protocol':'original-full-gallery-float32-raw-beta0.5','settings':len(records),
        'complete_main_matrix':len(records)==56,'macro':macro,'records':records}
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/'main_results.json').write_text(json.dumps(result,indent=2)+'\n')
    flat=[{'dataset':r['dataset'],'method':r['method'],'encoder':r['encoder'],'alpha':r['alpha'],'system':s,**r[s]} for r in records for s in ('global','objbridge')]
    with (a.output/'main_results.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
    lines=['% Generated from actual supplied caches; not hardcoded paper values.',r'\begin{tabular}{llllrrrrr}',r'Dataset & Method & Encoder & System & R@1 & R@5 & R@10 & Rsum & MRR \\']
    for r in flat:
        labels=[str(r[k]).replace('_',r'\_') for k in ('dataset','method','encoder','system')]
        lines.append(' & '.join(labels+[f'{r[k]:.4f}' for k in METRICS])+r' \\')
    lines.append(r'\end{tabular}')
    (a.output/'table_main.tex').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'settings':len(records),'macro':macro},indent=2))

if __name__=='__main__': main()
