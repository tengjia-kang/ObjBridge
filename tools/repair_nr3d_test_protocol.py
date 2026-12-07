#!/usr/bin/env python3
"""Repair only Nr3D test text in an isolated, geometry-preserving protocol."""
import argparse,hashlib,json
from pathlib import Path
from collections import Counter

def rows(p):return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]
def identity(r):return (str(r.get('scan_id') or r.get('scene_id')),str(r['description']))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def assert_valid_result_protocol(root):
    root=Path(root).resolve()
    for parent in (root,*root.parents):
        if (parent/'PROTOCOL_INVALIDATION.json').exists():
            raise ValueError('Invalid legacy Nr3D test results: refuse formal aggregation/export. Use the corrected protocol; see '+str(parent/'PROTOCOL_INVALIDATION.json'))
def assert_valid_nr3d_test(root):
    root=Path(root);nr=rows(root/'nr3d_test.jsonl');scan=rows(root/'scanrefer_test.jsonl')
    if not nr:raise ValueError('Nr3D test is empty')
    if Counter(map(identity,nr))==Counter(map(identity,scan)):
        raise ValueError('Invalid Nr3D test protocol: text duplicates ScanRefer. Use scene_disjoint_v2_nr3d_fixed, or regenerate with the repaired split builder.')
    manifest=root/'protocol_repair.json'
    if manifest.exists() and sha(root/'nr3d_test.jsonl')!=json.loads(manifest.read_text())['corrected_test_sha256']:raise ValueError('Corrected Nr3D test hash changed')
    return nr

def repair(legacy,source,out):
    legacy,source,out=map(Path,(legacy,source,out))
    if out.resolve()==legacy.resolve():raise ValueError('Use an isolated output directory')
    if (out/'protocol_repair.json').exists():assert_valid_nr3d_test(out);return json.loads((out/'protocol_repair.json').read_text())
    if out.exists() and any(out.iterdir()):raise FileExistsError('Refuse incomplete/nonempty repair output')
    raw=rows(source/'nr3d_val.jsonl');order=[r['scene_id'] for r in json.loads((legacy/'manifests/nr3d_test_scene_to_row.json').read_text())]
    grouped={s:[] for s in order}
    for r in raw:
        sid=identity(r)[0]
        if sid not in grouped:raise ValueError('Source test scene outside original gallery: '+sid)
        grouped[sid].append(r)
    if any(not rr for rr in grouped.values()):raise ValueError('Missing original test scene')
    corrected=[r for s in order for r in grouped[s]]
    if Counter(map(identity,corrected))==Counter(map(identity,rows(legacy/'scanrefer_test.jsonl'))):raise ValueError('Raw Nr3D source also duplicates ScanRefer')
    out.mkdir(parents=True)
    for p in legacy.iterdir():
        if p.name in ('nr3d_test.jsonl','manifests','splits.json','split_report.md','protocol_repair.json'):continue
        (out/p.name).symlink_to(p.resolve(),target_is_directory=p.is_dir())
    (out/'nr3d_test.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in corrected))
    (out/'manifests').mkdir()
    for p in (legacy/'manifests').iterdir():
        if p.name!='nr3d_test_scene_to_row.json':(out/'manifests'/p.name).symlink_to(p.resolve())
    manifest=json.loads((legacy/'manifests/nr3d_test_scene_to_row.json').read_text())
    for r in manifest:r['descriptions']=len(grouped[r['scene_id']])
    (out/'manifests/nr3d_test_scene_to_row.json').write_text(json.dumps(manifest,indent=2))
    report={'protocol':'scene_disjoint_v2_nr3d_fixed','legacy_root':str(legacy.resolve()),'raw_source':str((source/'nr3d_val.jsonl').resolve()),'raw_source_sha256':sha(source/'nr3d_val.jsonl'),'legacy_test_sha256':sha(legacy/'nr3d_test.jsonl'),'corrected_test_sha256':sha(out/'nr3d_test.jsonl'),'queries':len(corrected),'scenes':len(order),'shared_unique_queries_with_scanrefer':len(set(map(identity,corrected))&set(map(identity,rows(legacy/'scanrefer_test.jsonl')))),'train_val_unchanged':all(sha(out/f'nr3d_{s}.jsonl')==sha(legacy/f'nr3d_{s}.jsonl') for s in ('train','val')),'scene_order_unchanged':True,'geometry_reused':True,'checkpoints_reusable':True,'invalidated':'Nr3D test text embeddings, parser outputs, coarse scores, object-query scores, ranks, and every aggregate including them'}
    splits=json.loads((legacy/'splits.json').read_text());splits['protocol']=report['protocol'];splits['repair']=report;splits['datasets']['nr3d']['test']['descriptions']=len(corrected)
    (out/'splits.json').write_text(json.dumps(splits,indent=2));(out/'protocol_repair.json').write_text(json.dumps(report,indent=2));assert_valid_nr3d_test(out)
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--legacy-root',type=Path,default=Path('/path/to/scene_disjoint_v1'));p.add_argument('--source-root',type=Path,default=Path('RoMa/data'));p.add_argument('--output-root',type=Path,default=Path('/path/to/scene_disjoint_v2_nr3d_fixed'));a=p.parse_args();print(json.dumps(repair(a.legacy_root,a.source_root,a.output_root),indent=2))
