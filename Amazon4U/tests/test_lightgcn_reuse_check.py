import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LightGCNReuseCheck(unittest.TestCase):
    def test_loads_no_retired_v2_module(self):
        retired = json.loads((ROOT / 'configs/retire-v2-amendment.json').read_text())['retired_modules']
        out = subprocess.run([sys.executable, '-c', 'import json, sys, scripts.lightgcn_reuse_check; '
                              'print(json.dumps(sorted(sys.modules)))'], cwd=ROOT, capture_output=True, text=True,
                             check=True)
        self.assertEqual(sorted(set(json.loads(out.stdout)) & set(retired)), [])

    def test_a_checkpoint_that_differs_from_its_record_is_refused(self):
        from scripts.lightgcn_reuse_check import reload
        with tempfile.TemporaryDirectory() as root:
            run = Path(root)
            (run / 'final.a4ucp').write_bytes(b'not the checkpoint')
            (run / 'result.json').write_text(json.dumps({'spec': {'method': 'LightGCN'}}))
            (run / 'record.json').write_text(json.dumps({'files': {'final.a4ucp': {'sha256': '0' * 64}}}))
            with self.assertRaisesRegex(RuntimeError, 'differs from its recorded SHA-256'):
                reload(None, run)

    def test_code_drift_compares_each_file_with_the_training_commit(self):
        from scripts.lightgcn_reuse_check import code_drift
        drift = code_drift('2d969f4', ['scripts/checkpoint_storage.py', 'scripts/lightgcn_reuse_check.py'])
        self.assertEqual(drift, {'scripts/checkpoint_storage.py': 'same', 'scripts/lightgcn_reuse_check.py': 'new'})


    def test_reload_path_names_files_relative_to_the_project(self):
        import scripts.checkpoint_storage  # noqa: F401
        from scripts.lightgcn_reuse_check import reload_path
        files = reload_path()
        self.assertIn('scripts/checkpoint_storage.py', files)
        self.assertTrue(all(f.startswith('scripts/') for f in files), files)


if __name__ == '__main__':
    unittest.main()
