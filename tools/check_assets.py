"""Validate an uploaded resource's file list and SHA-256 checksums without downloading."""
import argparse,hashlib,json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--manifest',type=Path,default=Path('artifacts/resources.json'));p.add_argument('--root',type=Path,required=True);p.add_argument('--resource',required=True)
    a=p.parse_args();items=json.loads(a.manifest.read_text())['resources'];r=next((r for r in items if r['id']==a.resource),None)
    if r is None:raise ValueError('unknown resource ID')
    if not r.get('files'):raise ValueError(f'{a.resource}: file manifest pending upload; see docs/ASSETS.md')
    for item in r['files']:
        path=(a.root/item['path']).resolve()
        if not path.is_relative_to(a.root.resolve()):raise ValueError('resource path escapes root')
        if not path.is_file():raise FileNotFoundError(path)
        expected=item.get('sha256')
        if not expected:raise ValueError(f'checksum pending: {item["path"]}')
        h=hashlib.sha256()
        with path.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        if h.hexdigest()!=expected:raise ValueError(f'checksum mismatch: {item["path"]}')
    print(f'Validated {len(r["files"])} files for {a.resource}')
if __name__=='__main__':main()
