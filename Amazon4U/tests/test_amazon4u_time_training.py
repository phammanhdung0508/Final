"""Time KG + GNN training on Kaggle: plan, booking, final rule and approval.

The kernel of run 1 (extended graph, tuning, time design) runs on CPU over the shared synthetic
dataset, and its saved model rescores exactly.
"""

import json
import os
import runpy
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_research_training as rt
from multiautoresearch.adapters import amazon4u_time_training as tt
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from multiautoresearch.adapters.amazon4u_training import SESSION_OVERHEAD_SECONDS
from scripts import graph_check_run
from test_amazon4u_graph_check import fixture_facts
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared
from test_amazon4u_research_training import collected


class TimeTrainingTests(ProfileCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._t = tempfile.TemporaryDirectory()
        tmp = Path(cls._t.name)
        cls.facts, cls.facts_sha = fixture_facts(shared()['root'])
        inputs = tmp / 'input'
        shutil.copytree(shared()['root'] / 'input', inputs)
        gc.build_facts_upload_dir(cls.facts, cls.facts_sha, inputs / 'amazon4u-mi-graph-facts')
        cls.bundle, cls.out = tmp / 'bundle', tmp / 'working'
        cls.manifest = tt.build_bundle(1, DATASET_REF, cls.sha, cls.facts, cls.facts_sha, cls.bundle,
                                       reports=tmp / 'no-reports')
        cls.out.mkdir()
        kernel = runpy.run_path(str(cls.bundle / 'kernel.py'))
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            kernel['main']('cpu', 'none', cls.out, inputs)

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def approval(self, **changes):
        m = self.manifest
        return {'schema_version': tt.SCHEMA_APPROVAL, 'plan_sha256': m['plan_sha256'],
                'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
                'dataset_manifest_sha256': self.sha, 'graph_facts_dataset_ref': gc.FACTS_DATASET,
                'graph_facts_manifest_sha256': self.facts_sha, 'cap_gpu_seconds': tt.CAP_GPU_SECONDS,
                'approved_by': 'user', 'approved_on': '2026-11-14', 'statement': 'All ratings only - 5 runs.',
                **changes}

    def test_plan_has_three_tuning_and_two_final_runs_with_all_ratings_only(self):
        p = tt.plan(self.sha, self.facts_sha)
        self.assertEqual(sorted(int(r) for r in p['tuning_runs']), [1, 2, 3])
        self.assertEqual(sorted(int(r) for r in p['final_runs']), [4, 5])
        self.assertEqual({(s['graph'], s['condition'], s['design'], s['seed']) for s in p['tuning_runs'].values()},
                         {('kg_v2_c', 'all_ratings', 'no_matrices_time', 42)})
        self.assertEqual({s['learning_rate'] for s in p['tuning_runs'].values()}, {0.0005, 0.001, 0.002})
        self.assertEqual({(s['condition'], s['seed']) for s in p['final_runs'].values()},
                         {('all_ratings', 2026), ('all_ratings', 3407)})
        self.assertEqual(p['documentation'], 'docs/time-gnn-plan.md')

    def test_kernel_trains_the_time_design_and_its_model_rescores_exactly(self):
        result = json.loads((self.out / gc.RESULT_NAME).read_text())
        self.assertEqual(result['spec'], self.manifest['spec'])
        self.assertEqual(result['spec']['design'], 'no_matrices_time')
        self.assertEqual(result['plan'], 'docs/time-gnn-plan.md')
        self.assertEqual(self.manifest['timeout_seconds'], tt.BOOKING)
        metrics = graph_check_run.rescore(shared()['root'] / 'staged', self.sha, result, self.out / gc.MODEL_NAME,
                                          self.facts)
        self.assertEqual(metrics, result['selected_validation'])

    def test_final_runs_wait_for_tuning_and_use_the_best_rate(self):
        reports = self.case / 'reports'
        with self.assertRaisesRegex(Amazon4UError, 'wait until'):
            tt.run_spec(4, self.sha, self.facts_sha, reports)
        for run, (c, lr) in tt.TUNING.items():
            collected(reports, run, 'kg_v2_c', c, lr, 0.03 if lr == 0.002 else 0.02)
        spec = tt.run_spec(5, self.sha, self.facts_sha, reports)
        self.assertEqual((spec['learning_rate'], spec['stage'], spec['seed'], spec['design']),
                         (0.002, 'final', 3407, tt.DESIGN))
        with self.assertRaises(Amazon4UError):
            tt.run_spec(6, self.sha, self.facts_sha, reports)

    def test_the_cap_admits_run_5_after_four_runs_as_slow_as_the_slowest_no_matrices_run(self):
        """The ledger charges collected runs their runner time plus session overhead; run 5 books BOOKING."""
        reports = self.case / 'cap'
        reports.mkdir()
        for run in range(1, 5):
            (reports / f'run-{run}').mkdir()
            (reports / f'run-{run}.reserved.json').write_text(json.dumps({'booked_gpu_seconds': tt.BOOKING}))
            (reports / f'run-{run}' / 'record.json').write_text(json.dumps(
                {'actual_gpu_seconds': 4362 + SESSION_OVERHEAD_SECONDS}))
        self.assertLessEqual(tt.training_ledger(reports) + tt.BOOKING, tt.CAP_GPU_SECONDS)

    def test_mismatched_approvals_and_bundles_are_refused(self):
        approve, sha = tt.approver(self.case), load_bundle(self.bundle)[1]
        for change in ({'plan_sha256': '0' * 64}, {'cap_gpu_seconds': 14400},
                       {'schema_version': rt.SCHEMA_APPROVAL}, {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(self.approval(**change), self.manifest, sha)
        approve(self.approval(), self.manifest, sha)
        for change in ({'timeout_seconds': 18000}, {'spec': {**self.manifest['spec'], 'design': 'no_matrices'}},
                       {'purpose': 'attention_training_v1'}, {'max_total_gpu_seconds': 10 ** 6}, {'max_runs': 50}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(self.approval(), {**self.manifest, **change}, sha)
