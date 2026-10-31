"""KG + GNN overfit check on Kaggle: 3 planned design runs, saved models and approval.

The kernel of run 4 (no matrices, no ReLU, layer mean) runs on CPU over the shared
synthetic dataset.
"""

import json
import os
import runpy
import tempfile
from pathlib import Path
from unittest.mock import patch

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_overfit_check as oc
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from scripts import graph_check_run
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared


class OverfitCheckTests(ProfileCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._t = tempfile.TemporaryDirectory()
        tmp = Path(cls._t.name)
        cls.bundle, cls.out = tmp / 'bundle', tmp / 'working'
        cls.manifest = oc.build_bundle(4, DATASET_REF, cls.sha, cls.bundle)
        cls.out.mkdir()
        kernel = runpy.run_path(str(cls.bundle / 'kernel.py'))
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            kernel['main']('cpu', 'none', cls.out, shared()['root'] / 'input')

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def approval(self, **changes):
        return {'schema_version': oc.SCHEMA_APPROVAL, 'plan_sha256': self.manifest['plan_sha256'],
                'source_bundle_sha256': self.manifest['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
                'dataset_manifest_sha256': self.sha, 'cap_gpu_seconds': oc.CAP_GPU_SECONDS,
                'approved_by': 'user', 'approved_on': '2026-10-31', 'statement': 'approve runs A, B and C',
                **changes}

    def test_plan_changes_only_the_design(self):
        runs = oc.plan(self.sha)['runs']
        self.assertEqual({r: s['design'] for r, s in runs.items()},
                         {'1': 'no_matrices', '2': 'no_matrices_no_relu', '4': 'lightgcn_like'})
        fixed = [{k: v for k, v in s.items() if k != 'design'} for s in runs.values()]
        self.assertTrue(all(f == fixed[0] for f in fixed))
        self.assertEqual((fixed[0]['graph'], fixed[0]['condition'], fixed[0]['learning_rate'], fixed[0]['seed']),
                         ('no_metadata', 'all_ratings', 0.0005, 42))
        for run in (0, 3, 5):
            with self.assertRaises(Amazon4UError):
                oc.build_bundle(run, DATASET_REF, self.sha, self.case / f'b{run}')

    def test_kernel_trains_the_design_and_its_saved_model_rescores_exactly(self):
        result = json.loads((self.out / gc.RESULT_NAME).read_text())
        self.assertEqual(sorted(os.listdir(self.out)), [gc.MODEL_NAME, gc.RESULT_NAME])
        self.assertEqual(result['spec'], self.manifest['spec'])
        self.assertEqual(result['status'], 'run_complete')
        metrics = graph_check_run.rescore(shared()['root'] / 'staged', self.sha, result, self.out / gc.MODEL_NAME)
        self.assertEqual(metrics, result['selected_validation'])

    def test_mismatched_approvals_are_refused(self):
        sha = load_bundle(self.bundle)[1]
        for change in ({'plan_sha256': '0' * 64}, {'source_bundle_sha256': '0' * 64},
                       {'cap_gpu_seconds': oc.CAP_GPU_SECONDS + 1}, {'approved_by': 'agent'}, {'statement': ' '},
                       {'schema_version': 'amazon4u-research-training-approval-v1'}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                oc.approve(self.approval(**change), self.manifest, sha)
        oc.approve(self.approval(), self.manifest, sha)
        with self.assertRaises(Amazon4UError):
            oc.approve(self.approval(), {**self.manifest, 'spec': {**self.manifest['spec'], 'design': 'frozen'}}, sha)
