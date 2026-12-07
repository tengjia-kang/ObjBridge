"""Create an independent gallery list from the released scene-to-row manifest."""
import argparse,json
from pathlib import Path
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scene-manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 rows=json.loads(a.scene_manifest.read_text());ids=[str(r['scene_id']) for r in rows]
 if not ids or len(ids)!=len(set(ids)):raise ValueError('empty/duplicate gallery')
 if [int(r['npy_row']) for r in rows]!=list(range(len(rows))):raise ValueError('noncontiguous scene-to-feature mapping')
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(ids,indent=2)+'\n');print(f'{len(ids)} gallery scenes')
if __name__=='__main__':main()
