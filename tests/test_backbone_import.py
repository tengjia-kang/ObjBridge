import importlib.util
import tempfile
import unittest
from pathlib import Path

class PointBERTImportTest(unittest.TestCase):
    def test_bypass_unrelated_factory(self):
        spec=importlib.util.spec_from_file_location('adapter',Path('preprocess/openshape_inference.py'))
        adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            (root/'__init__.py').write_text('raise RuntimeError("Unrelated sparse-conv factory loaded")')
            (root/'helper.py').write_text('value=42')
            (root/'ppat.py').write_text('from .helper import value\ndef make(config): return value\n')
            self.assertEqual(adapter._load_pointbert_module(root).make(None),42)
if __name__=='__main__':unittest.main()
