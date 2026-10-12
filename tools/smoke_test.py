#!/usr/bin/env python3
"""CPU smoke test with explicitly synthetic vectors, not benchmark results."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from objbridge.core import DATASETS,METHODS,ENCODERS

def load_builder():
    spec=importlib.util.spec_from_file_location('cache_builder',ROOT/'retrieval/build_r3bridge_shared_scene_score_caches.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def dump(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))

def main():
    builder=load_builder()
    env=dict(os.environ,PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))
    with tempfile.TemporaryDirectory(prefix='objbridge smoke ') as temp:
        root=Path(temp);bundle=root/'bundle';bank=root/'bank.npy';query=root/'query.npy'
        bank_records=root/'bank.jsonl';query_records=root/'query.jsonl'
        np.save(bank,np.array([[1,0],[0,1],[.6,.8]],np.float32))
        np.save(query,np.array([[1,0],[.6,.8]],np.float32))
        dump(bank_records,[dict(scene_id=s,embedding_idx=i) for i,s in enumerate(('scene_A','scene_A','scene_B'))])
        dump(query_records,[dict(key='q0',scene_id='scene_A'),dict(key='q1',scene_id='scene_B')])
        queries,scenes,scores=builder.shared_scores(bank_records,bank,query_records,query)
        np.testing.assert_allclose(scores,[[1,.6],[.8,1]],rtol=1e-6)
        global_rows=[dict(key='q0',scene_id='scene_A',candidates=[dict(scene_id='scene_B',score=.9),dict(scene_id='scene_A',score=.1)]),
                     dict(key='q1',scene_id='scene_B',candidates=[dict(scene_id='scene_A',score=.9),dict(scene_id='scene_B',score=.1)])]
        global_path=root/'global ranking.jsonl';dump(global_path,global_rows)
        cells=[];files=[]
        for d in DATASETS:
            for m in METHODS:
                for e in ENCODERS:
                    cells.append(dict(dataset=d,retriever=m,encoder=e))
                    for split in ('val','test'):
                        for view in ('context','target'):
                            dest=bundle/'main/caches'/d/m/e/f'{split}_{view}.jsonl'
                            builder.build_one(global_path,dest,queries,scenes,scores)
                            files.append(dict(path=str(dest.relative_to(bundle)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
        bad=root/'incomplete.jsonl';short=[dict(r,candidates=r['candidates'][:1]) for r in global_rows];dump(bad,short)
        try:builder.build_one(bad,root/'bad.jsonl',queries,scenes,scores)
        except ValueError:pass
        else:raise AssertionError('Truncated gallery was accepted')
        (bundle/'manifest.json').write_text(json.dumps(dict(cells=cells,files=files)))
        def run(script,*args):
            result=subprocess.run([sys.executable,str(ROOT/'tools'/script),*map(str,args)],cwd=ROOT,env=env,capture_output=True,text=True)
            if result.returncode:raise RuntimeError(result.stderr or result.stdout)
        run('verify_release.py','--repo',ROOT,'--artifacts',bundle)
        output=root/'evaluation'
        run('reproduce_main.py','--artifacts',bundle,'--output',output,'--skip-expected-check')
        run('make_tables.py','--results',output/'main_results.json','--output',output/'table.tex')
        results=json.loads((output/'main_results.json').read_text())
        assert len(results['records'])==56
        assert results['macro']['coarse']['R@1']==0
        assert results['macro']['objbridge']['R@1']==100
        assert 'ObjBridge' in (output/'table.tex').read_text()
        scripts=('openshape_encode_instances','encode_text_with_openshape','ulip_encode_instances',
                 'encode_text_with_ulip','uni3d_encode_instances','encode_text_with_uni3d')
        for name in scripts:
            subprocess.run([sys.executable,str(ROOT/'preprocess'/f'{name}.py'),'--help'],cwd=ROOT,stdout=subprocess.DEVNULL,check=True)
        print(json.dumps(dict(status='pass',fixture='synthetic_only',gallery_scenes=2,queries_per_cell=2,
            settings=56,cache_files=len(files),encoder_cli_checks=len(scripts),truncated_gallery_rejected=True,
            gpu_inference='not_run',real_benchmark='not_run'),indent=2))
if __name__=='__main__':main()
