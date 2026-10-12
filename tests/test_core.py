import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from objbridge.core import ranks, metrics, select_alpha, combine_views

class FusionTests(unittest.TestCase):
    def rows(self):
        return [dict(key='q',gt_scene_id='correct',candidates=[
            dict(scene_id='wrong',coarse_rank=1,coarse_score=.9,context_score=.1,target_score=.1),
            dict(scene_id='correct',coarse_rank=2,coarse_score=.1,context_score=.9,target_score=.9)])]
    def test_endpoints(self):
        self.assertEqual(ranks(self.rows(),0).tolist(),[2])
        self.assertEqual(ranks(self.rows(),1).tolist(),[1])
    def test_native_tie(self):
        self.assertEqual(ranks(self.rows(),.5).tolist(),[2])
    def test_validation_selection(self):
        a,curve=select_alpha(self.rows());self.assertGreater(a,.5);self.assertEqual(len(curve),101)
        self.assertEqual(metrics(ranks(self.rows(),a))['R@1'],100.)
    def test_missing_gt_fails(self):
        r=self.rows();r[0]['gt_scene_id']='absent'
        with self.assertRaises(ValueError):ranks(r,0)
    def test_duplicate_gt_fails(self):
        r=self.rows();r[0]['candidates'].append(r[0]['candidates'][1].copy())
        with self.assertRaises(ValueError):ranks(r,0)
    def test_language_alignment(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a.jsonl';q=Path(d)/'b.jsonl'
            row={'key':'q','gt_scene_id':'s','candidates':[dict(scene_id='s',coarse_rank=1,coarse_score=.2,target_score=.8)]}
            p.write_text(json.dumps(row)+'\n');q.write_text(json.dumps(row)+'\n')
            self.assertEqual(combine_views(p,q)[0]['candidates'][0]['context_score'],.8)
            row['key']='different';q.write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError):combine_views(p,q)
    def test_reordered_candidates_fails(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a';q=Path(d)/'b';row=self.rows()[0]
            for item in row['candidates']:item['target_score']=.1
            p.write_text(json.dumps(row)+'\n');row['candidates'].reverse();q.write_text(json.dumps(row)+'\n')
            with self.assertRaises(ValueError):combine_views(p,q)
if __name__=='__main__':unittest.main()
