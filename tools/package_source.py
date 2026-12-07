"""Build a source zip from the default Git publication file set, excluding local dependencies/payloads."""
import argparse,subprocess,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=ROOT/'outputs/ObjBridge-source.zip');a=p.parse_args()
 subprocess.run([__import__('sys').executable,'-m','tools.audit_release'],cwd=ROOT,check=True)
 names=subprocess.check_output(['git','-C',str(ROOT),'ls-files','--cached','--others','--exclude-standard','-z']).decode().split('\0')
 files=sorted({n for n in names if n and (ROOT/n).is_file()})
 a.output.parent.mkdir(parents=True,exist_ok=True)
 with zipfile.ZipFile(a.output,'w',zipfile.ZIP_DEFLATED) as archive:
  for name in files:
   if (ROOT/name).resolve()==a.output.resolve():continue
   archive.write(ROOT/name,arcname='ObjBridge/'+name)
 print(f'{a.output}: {len(files)} source files (ignored baseline copies and resources excluded)')
if __name__=='__main__':main()
