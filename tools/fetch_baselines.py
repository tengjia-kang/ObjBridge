"""Obtain separately licensed baseline source at the recorded fork revisions."""
import argparse
import json
import re
import subprocess
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SKIP={'runs','outputs','checkpoints','data','vocab','tests','docs','experiments','exp_results','__pycache__','.git','scripts','imgs','fig','weights','logs'}


def portable(text):
    text=re.sub(r'/home/[^/]+/[^\s\"\'`;,)}]*',lambda m:'python' if m.group().endswith('/bin/python') else '/path/to/'+m.group().rstrip('/').split('/')[-1],text)
    text=re.sub(r'/mnt/(?:disk_sda|newdisk|disk_sdb)/[^/]+/[^\s\"\'`;,)}]*',lambda m:'/path/to/'+m.group().rstrip('/').split('/')[-1],text)
    text = text.replace('${GPU_ID:-0}','${GPU_ID:?Set GPU_ID explicitly}').replace('${PWD}/../../../tools/train_with_early_stop.py','${OBJBRIDGE_ROOT:?}/tools/train_with_early_stop.py')
    text = text.replace('if [[ -n "${OUTPUT_ROOT:-}" ]]; then\n  RUN_ROOT=', 'if [[ -n "${RUN_ROOT:-}" ]]; then\n  RUN_ROOT="${RUN_ROOT}"\nelif [[ -n "${OUTPUT_ROOT:-}" ]]; then\n  RUN_ROOT=') if 'RUN_FOLDER=' in text else text
    if 'ESA_ROOT=' in text:
        text = text.replace('"${RUN_BASE}/${DATASET}/${TEXT_ENCODER}/checkpoint"', '"${RUN_ROOT:-${RUN_BASE}/${DATASET}/${TEXT_ENCODER}}/checkpoint"')
        for encoder in ('bigru','bert'):
            text = text.replace('${RUN_BASE}/${DATASET}/'+encoder, '${RUN_ROOT:-${RUN_BASE}/${DATASET}/'+encoder+'}')
    if 'MODEL_DIR="${OUTPUT_ROOT}/${DATASET}/${TEXT_ENCODER}/checkpoint"' in text:
        text = text.replace('${OUTPUT_ROOT}/${DATASET}/${TEXT_ENCODER}', '${RUN_ROOT:-${OUTPUT_ROOT}/${DATASET}/${TEXT_ENCODER}}')
    if 'RESUME_CHECKPOINT' not in text and 'AUTO_RESUME' in text:
        text = text.replace('if [[ "${AUTO_RESUME:-0}"', 'if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then\n  EXTRA+=(--resume "${RESUME_CHECKPOINT}")\nelif [[ "${AUTO_RESUME:-0}"', 1)
        text = text.replace('[[ "${AUTO_RESUME:-0}" == 1 && -s "${RUN_ROOT}/checkpoint.pth" ]] && EXTRA+=(--resume "${RUN_ROOT}/checkpoint.pth")', 'if [[ -n "${RESUME_CHECKPOINT:-}" ]]; then\n  EXTRA+=(--resume "${RESUME_CHECKPOINT}")\nelif [[ "${AUTO_RESUME:-0}" == 1 && -s "${RUN_ROOT}/checkpoint.pth" ]]; then\n  EXTRA+=(--resume "${RUN_ROOT}/checkpoint.pth")\nfi')
    return text



def main():
    pins = json.loads((ROOT / "configs/baseline_sources.json").read_text())
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", action="append", choices=pins)
    p.add_argument("--source", action="append", default=[], metavar="METHOD=GIT_SOURCE",
                   help="Use a permitted mirror or local Git repository at the same pinned commit")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args()
    sources = {}
    for option in a.source:
        name, separator, source = option.partition("=")
        if not separator or name not in pins or not source or name in sources:
            p.error(f"invalid or duplicate --source for {name!r}")
        sources[name] = source

    for name in (a.method or [n for n,v in pins.items() if not v['bundled_in_git']]):
        item=pins[name];dest=ROOT/item['destination']
        print(json.dumps({'method':name,**item,'source_override':name in sources}), flush=True)
        if not a.execute: continue
        if dest.exists():
            raise FileExistsError(f'{dest} exists; refusing to overwrite local copies')
        dest.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='.objbridge-fetch-', dir=dest.parent) as tmp:
            checkout = Path(tmp) / 'source'
            staged = Path(tmp) / 'prepared'
            try:
                subprocess.run(['git', 'clone', '--no-checkout', '--filter=blob:none', '--',
                                sources.get(name, item['url']), str(checkout)], check=True)
            except subprocess.CalledProcessError as error:
                p.exit(1, f"Could not fetch {name}. Supply an accessible source with "
                       f"--source {name}=GIT_SOURCE at pinned revision {item['revision']}\n")
            subprocess.run(['git','-C',str(checkout),'checkout','--detach',item['revision']],check=True)
            selected=[]
            for path in checkout.rglob('*'):
                rel=path.relative_to(checkout)
                if not path.is_file() or path.is_symlink() or any(x in SKIP for x in rel.parts): continue
                if name=='roma' and rel.parts[0] not in ('BiGRU','BERT'): continue
                if name=='crcl' and rel.parts[0]!='crcl-roma-adaptation': continue
                if name=='rcl_sgraf' and rel.parts[0]!='RCL-SGRAF': continue
                if path.suffix=='.py' or path.name in ('LICENSE','LICENSE.txt','requirements.txt'): selected.append(path)
            if name!='roma': selected.append(checkout/({'crcl':'crcl-roma-adaptation/','rcl_sgraf':'RCL-SGRAF/'}.get(name,'')+'scripts/train_roma.sh'))
            for path in selected:
                target=staged/path.relative_to(checkout);target.parent.mkdir(parents=True,exist_ok=True)
                target.write_text(portable(path.read_text()) if path.suffix in ('.py','.sh') else path.read_text())
            if dest.exists():
                raise FileExistsError(f'{dest} appeared during fetch; preserve the existing copy')
            staged.rename(dest)
    print('Dry run only; pass --execute to fetch.' if not a.execute else 'Sources prepared. Original upstream terms still apply.')
if __name__=='__main__': main()
