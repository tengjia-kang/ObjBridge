import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from types import SimpleNamespace
from tools.baseline import commands, ROOT


class LauncherTests(unittest.TestCase):
    def test_all_56_dry_run_without_assets_or_output(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'not-created'
            cmd=[sys.executable,'-m','tools.baseline','train','--all','--data-root',temp+'/missing-data','--vocab-root',temp+'/missing-vocab','--output',str(out),'--gpu','GPU-explicit-placeholder']
            r=subprocess.run(cmd,capture_output=True,text=True,check=True)
            rows=[json.loads(line) for line in r.stdout.splitlines()]
            self.assertEqual(len(rows),56);self.assertFalse(out.exists())
            self.assertEqual(len({tuple(r['cell']) for r in rows}),56)
            for row in rows:
                self.assertFalse(row['execute']);self.assertEqual(row['environment']['GPU_ID'],'GPU-explicit-placeholder')
    def test_native_shell_commands_are_portable(self):
        # Mock only the interpreter. Shell adapters actually execute and construct
        # their native command, without importing torch or accessing a GPU.
        cells=json.loads((ROOT/'configs/training_matrix.json').read_text())['cells']
        with tempfile.TemporaryDirectory() as temp:
            temp=Path(temp);capture=temp/'capture.json';fake=temp/'python'
            fake.write_text('#!'+sys.executable+'\nimport sys,json,os\nfrom pathlib import Path\nif sys.argv[1]=="-":\n print("40 15 0.0005 8 basic")\nelse:\n Path(os.environ["CAPTURE"]).write_text(json.dumps({"args":sys.argv[1:],"cwd":os.getcwd()}))\n')
            fake.chmod(0o755)
            for cell in cells:
                if cell['method']=='roma':continue
                a=SimpleNamespace(data_root=temp,vocab_root=temp,bert_path=temp,output=temp/'runs',gpu='GPU-explicit-placeholder',workers=0,resume=False,checkpoint=None,action='train')
                env,cmds=commands(a,cell)
                # Ignored external source copies may be absent in the public archive.
                if not Path(cmds[0][1]).is_file():continue
                env.update(PYTHON_BIN=str(fake),CAPTURE=str(capture),EARLY_STOP_PATIENCE='0')
                subprocess.run(cmds[0],env={**os.environ,**env},cwd=ROOT,check=True,capture_output=True,text=True)
                args=json.loads(capture.read_text())['args']
                self.assertNotIn('/path/to/data',args)
                self.assertIn(str(temp/'compat_views/sr3d_as_scenedepict') if cell['dataset']=='sr3d' else str(temp),args)
                self.assertEqual(args[args.index('--batch_size')+1],str(cell['training_options']['batch_size']))

if __name__=='__main__':unittest.main()
