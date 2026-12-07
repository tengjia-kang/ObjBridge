"""Fetch pinned inference dependencies; never launches inference or installs packages."""
import argparse,json,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args()
 for name,item in json.loads((ROOT/'configs/inference_sources.json').read_text()).items():
  dest=ROOT/'third_party/checkouts'/name
  print(json.dumps({'name':name,**item,'destination':str(dest)}))
  if not a.execute:continue
  if dest.exists():raise FileExistsError(f'{dest} already exists; refusing overwrite')
  dest.parent.mkdir(parents=True,exist_ok=True)
  subprocess.run(['git','clone','--no-checkout',item['url'],str(dest)],check=True)
  subprocess.run(['git','-C',str(dest),'checkout','--detach',item['revision']],check=True)
if __name__=='__main__':main()
