import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from objbridge.core import load_validated, evaluate, select_alpha, DATASETS, METHODS, ENCODERS
from retrieval.build_r3bridge_shared_scene_score_caches import shared_scores, build_one


def cache_rows(split='val'):
    return [{'key':split+':0','gt_scene_id':'b','candidates':[
        {'scene_id':'a','coarse_rank':1,'coarse_score':0.8,'target_score':0.1},
        {'scene_id':'b','coarse_rank':2,'coarse_score':0.2,'target_score':0.9}]}]


def write(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(''.join(json.dumps(r)+'\n' for r in rows))


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        self.f=self.root/'full.jsonl';self.t=self.root/'target.jsonl'
        write(self.f,cache_rows());write(self.t,cache_rows())
    def tearDown(self):self.tmp.cleanup()
    def load(self):return load_validated(self.f,self.t,['a','b'])
    def test_alpha_validation_and_stable_ties(self):
        split=self.load()
        self.assertEqual(evaluate(split,0,0.5,'raw')['R@1'],0)
        self.assertEqual(evaluate(split,1,0.5,'raw')['R@1'],100)
        alpha,_=select_alpha(split,0.5,'raw')
        self.assertGreater(alpha,0);self.assertLess(alpha,1)
        equal=(np.ones((1,2),np.float32),)*3+(np.array([1]),)
        self.assertEqual(evaluate(equal,0.5,0.5,'raw')['MRR'],0.5)
        self.assertEqual(select_alpha(equal,0.5,'raw')[0],0)
    def test_duplicate_missing_gallery_and_rank_rejected(self):
        for modify in (lambda r:r[0]['candidates'].pop(),lambda r:r[0]['candidates'][1].update(scene_id='a'),lambda r:r[0]['candidates'][0].update(coarse_rank=2),lambda r:r.append(copy.deepcopy(r[0]))):
            rows=cache_rows();modify(rows);write(self.f,rows)
            with self.assertRaises(ValueError):self.load()
    def test_view_alignment_and_nan(self):
        rows=cache_rows();rows[0]['key']='wrong';write(self.t,rows)
        with self.assertRaises(ValueError):self.load()
        rows=cache_rows();rows[0]['candidates'][0]['target_score']=float('nan');write(self.t,rows)
        with self.assertRaises(ValueError):self.load()
    def test_independent_object_maxima(self):
        scene=self.root/'objects.jsonl';query=self.root/'query.jsonl'
        write(scene,[{'scene_id':'a','embedding_idx':0},{'scene_id':'a','embedding_idx':1},{'scene_id':'b','embedding_idx':2}])
        write(query,[{'key':'q','scene_id':'a'}])
        np.save(self.root/'bank.npy',np.array([[1,0],[0,1],[-1,0]],np.float32))
        np.save(self.root/'ctx.npy',np.array([[1,0]],np.float32));np.save(self.root/'tgt.npy',np.array([[0,1]],np.float32))
        ctx=shared_scores(scene,self.root/'bank.npy',query,self.root/'ctx.npy')[2]
        tgt=shared_scores(scene,self.root/'bank.npy',query,self.root/'tgt.npy')[2]
        self.assertEqual(float((ctx[0,0]+tgt[0,0])/2),1)
        np.save(self.root/'tgt.npy',np.ones((1,3)))
        with self.assertRaises(ValueError):shared_scores(scene,self.root/'bank.npy',query,self.root/'tgt.npy')
    def test_empty_scene_not_silently_removed(self):
        ranking=self.root/'ranking.jsonl'
        write(ranking,[{'key':'q','scene_id':'b','candidates':[{'scene_id':'a','score':1},{'scene_id':'b','score':0}]}])
        with self.assertRaises(ValueError):build_one(ranking,self.root/'out.jsonl',[{'key':'q','scene_id':'b'}],['a'],np.ones((1,1)))
    def test_complete_matrix_cli(self):
        for d in DATASETS:
            for split in ('val','test'):
                path=self.root/'galleries'/d/f'{split}.json';path.parent.mkdir(parents=True,exist_ok=True);path.write_text('["a","b"]')
            for m in METHODS:
                for e in ENCODERS:
                    for split in ('val','test'):
                        for view in ('full','target'):write(self.root/'caches'/d/m/e/f'{split}_{view}.jsonl',cache_rows(split))
        subprocess.run([sys.executable,'-m','tools.reproduce_main','--cache-root',str(self.root),'--output',str(self.root/'report')],check=True,stdout=subprocess.DEVNULL)
        result=json.loads((self.root/'report/main_results.json').read_text())
        self.assertEqual(result['settings'],56);self.assertTrue(result['complete_main_matrix'])
        self.assertEqual(result['macro']['objbridge']['R@1'],100)

if __name__=='__main__':unittest.main()
