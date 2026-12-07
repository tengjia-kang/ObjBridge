"""CPU-only public-file audit; no model imports, downloads or GPU probing."""
import ast,json,re,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]

def main():
    names=subprocess.check_output(['git','-C',str(ROOT),'ls-files','--cached','--others','--exclude-standard','-z']).decode().split('\0')
    files=[ROOT/n for n in set(names) if n and (ROOT/n).is_file()]
    errors=[];python_count=shell_count=0
    for path in files:
        rel=path.relative_to(ROOT).as_posix()
        if path.is_symlink():errors.append('symlink: '+rel)
        if path.stat().st_size>2*1024*1024:errors.append('large file: '+rel)
        if path.suffix in ('.pt','.pth','.npy','.npz','.bin','.safetensors'):errors.append('payload: '+rel)
        if path.suffix=='.py':
            try:ast.parse(path.read_text());python_count+=1
            except SyntaxError as ex:errors.append(f'{rel}: {ex}')
        if path.suffix=='.sh':
            result=subprocess.run(['bash','-n',str(path)],capture_output=True,text=True);shell_count+=1
            if result.returncode:errors.append(f'{rel}: {result.stderr}')
        if path.suffix in ('.py','.sh','.json','.md'):
            text=path.read_text()
            if re.search(r'/home/[A-Za-z0-9_-]+/|/mnt/(disk_sda|newdisk|zhitai2T)/[A-Za-z0-9_-]+/',text):errors.append('machine path: '+rel)
            if re.search(r'-----BEGIN (RSA |OPENSSH )?PRIVATE KEY-----|gh[pousr]_[A-Za-z0-9]{30,}',text):errors.append('credential pattern: '+rel)
    cells=json.loads((ROOT/'configs/training_matrix.json').read_text())['cells']
    if len({(r['dataset'],r['method'],r['encoder']) for r in cells})!=56:errors.append('matrix is not 56 unique cells')
    print(json.dumps({'public_files':len(files),'python_syntax_checks':python_count,'shell_syntax_checks':shell_count,'matrix_cells':len(cells),'errors':errors},indent=2))
    if errors:raise SystemExit(1)
if __name__=='__main__':main()
