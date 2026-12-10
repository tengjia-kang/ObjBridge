import copy
import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from objbridge.core import (
    DATASETS, ENCODERS, METHODS, evaluate, evaluate_ranks, load_validated, query_identity,
    select_alpha,
)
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

    def test_canonical_queries_reject_shared_drop_and_wrong_description(self):
        rows = cache_rows()
        rows[0]["description"] = "correct"
        second = copy.deepcopy(rows[0])
        second.update(key="val:1", description="another query")
        expected = [
            query_identity({"key": r["key"], "scene_id": r["gt_scene_id"], "description": r["description"]})
            for r in [*rows, second]
        ]
        write(self.f, rows)
        write(self.t, rows)
        with self.assertRaisesRegex(ValueError, "canonical query count"):
            load_validated(self.f, self.t, ["a", "b"], expected)
        rows[0]["description"] = "from another corpus"
        write(self.f, [*rows, second])
        write(self.t, [*rows, second])
        with self.assertRaisesRegex(ValueError, "canonical query identity"):
            load_validated(self.f, self.t, ["a", "b"], expected)

    def test_fusion_preserves_legacy_scalar_promotion(self):
        neighbor = np.nextafter(np.float32(0.2), np.float32(1))
        coarse = np.array([[0.2, neighbor]], dtype=np.float32)
        objects = np.array([[0.9, 0.9]], dtype=np.float32)
        ranks = evaluate_ranks((coarse, objects, objects, np.array([1])), 0.75)
        self.assertEqual(ranks.tolist(), [1])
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
            for split in ("val", "test"):
                gallery = self.root / "galleries" / d / f"{split}.json"
                gallery.parent.mkdir(parents=True, exist_ok=True)
                gallery.write_text(json.dumps([f"{split}-a", f"{split}-b"]))
                rows = cache_rows(split)
                rows[0].update(gt_scene_id=f"{split}-b", description="fixture query")
                for candidate in rows[0]["candidates"]:
                    candidate["scene_id"] = f"{split}-{candidate['scene_id']}"
                key, scene, digest = query_identity({
                    "key": rows[0]["key"], "scene_id": rows[0]["gt_scene_id"],
                    "description": rows[0]["description"],
                })
                write(self.root / "queries" / d / f"{split}.jsonl",
                      [{"key": key, "scene_id": scene, "description_sha256": digest}])
                for method in METHODS:
                    for encoder in ENCODERS:
                        for view in ("full", "target"):
                            write(self.root / "caches" / d / method / encoder / f"{split}_{view}.jsonl", rows)
        subprocess.run(
            [sys.executable, "-m", "tools.create_cache_manifest", "--root",
             str(self.root), "--protocol", "synthetic-test"], check=True, stdout=subprocess.DEVNULL,
        )
        subprocess.run([sys.executable,'-m','tools.reproduce_main','--cache-root',str(self.root),'--output',str(self.root/'report')],check=True,stdout=subprocess.DEVNULL)
        result=json.loads((self.root/'report/main_results.json').read_text())
        self.assertEqual(result['settings'],56);self.assertTrue(result['complete_main_matrix'])
        self.assertEqual(result["protocol"], "synthetic-test")
        self.assertEqual(result['macro']['objbridge']['R@1'],100)
        with (self.root / "caches/scanrefer/roma/bert/test_full.jsonl").open("a") as handle:
            handle.write("\n")
        mismatched = subprocess.run([
            sys.executable, "-m", "tools.reproduce_main", "--cache-root", str(self.root),
            "--output", str(self.root / "invalid"), "--dataset", "scanrefer",
            "--method", "roma", "--encoder", "bert",
        ], capture_output=True, text=True)
        self.assertNotEqual(mismatched.returncode, 0)
        self.assertIn("SHA-256 mismatch", mismatched.stderr)
        self.assertFalse((self.root / "invalid").exists())

    def test_object_bank_accepts_named_and_numeric_exports(self):
        info = self.root / "infos.pkl"
        info.write_bytes(pickle.dumps({
            "data_list": [{"lidar_points": {"lidar_path": "points/scene0000_00.bin"}}],
        }))
        gallery = self.root / "gallery.json"
        gallery.write_text('["scene0000_00"]')
        for folder in ("0", "scene0000_00"):
            with self.subTest(folder=folder):
                work = self.root / folder
                instances = work / "exports" / folder
                features = work / "features" / folder
                instances.mkdir(parents=True)
                features.mkdir(parents=True)
                stem = "inst_0000_label_chair_score_0.9000"
                (instances / f"{stem}.ply").write_text(
                    "ply\nformat ascii 1.0\nelement vertex 1\nproperty float x\n"
                    "property float y\nproperty float z\nend_header\n0 0 0\n"
                )
                np.save(features / f"{stem}.npy", np.ones(1280, dtype=np.float32))
                bank = work / "bank.jsonl"
                subprocess.run([
                    sys.executable, "preprocess/build_scene_disjoint_object_bank.py",
                    "--export-dir", str(instances.parent), "--emb-dir", str(features.parent),
                    "--info-pkl", str(info), "--scene-ids", str(gallery),
                    "--output-jsonl", str(bank), "--output-npy", str(work / "bank.npy"),
                ], check=True, stdout=subprocess.DEVNULL)
                self.assertEqual(json.loads(bank.read_text())["scene_id"], "scene0000_00")

if __name__=='__main__':unittest.main()
