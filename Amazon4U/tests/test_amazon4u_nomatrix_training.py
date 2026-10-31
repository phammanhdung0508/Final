"""No-matrices KG + GNN training on Kaggle: plan, batches, bookings and approval.

The kernel of run 1 (extended graph, tuning) runs on CPU over the shared synthetic dataset.
"""

import json
import os
import runpy
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_nomatrix_training as nm
from multiautoresearch.adapters import amazon4u_research_training as rt
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from scripts import graph_check_run
from test_amazon4u_graph_check import fixture_facts
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared
from test_amazon4u_research_training import collected


class NoMatrixTrainingTests(ProfileCase):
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
        cls.manifest = nm.build_bundle(1, DATASET_REF, cls.sha, cls.facts, cls.facts_sha, cls.bundle,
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
        return {'schema_version': nm.SCHEMA_APPROVAL, 'batch': 1, 'plan_sha256': m['plan_sha256'],
                'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
                'dataset_manifest_sha256': self.sha, 'graph_facts_dataset_ref': gc.FACTS_DATASET,
                'graph_facts_manifest_sha256': self.facts_sha, 'cap_gpu_seconds': nm.BATCHES[1][1],
                'approved_by': 'user', 'approved_on': '2026-10-31', 'statement': 'ok, first run batch 1,', **changes}

    def test_plan_is_the_research_plan_with_no_matrices(self):
        p, research = nm.plan(self.sha, self.facts_sha), rt.plan(self.sha, self.facts_sha)
        self.assertEqual({r: {k: v for k, v in s.items() if k != 'design'} for r, s in p['tuning_runs'].items()},
                         research['tuning_runs'])
        self.assertEqual({s['design'] for s in p['tuning_runs'].values()}, {'no_matrices'})
        self.assertEqual(p['final_runs'], research['final_runs'])
        self.assertEqual(p['batches']['1']['runs'], list(range(1, 13)))

    def test_kernel_trains_without_matrices_and_its_model_rescores_exactly(self):
        result = json.loads((self.out / gc.RESULT_NAME).read_text())
        self.assertEqual(result['spec'], self.manifest['spec'])
        self.assertEqual(result['spec']['design'], 'no_matrices')
        self.assertEqual(self.manifest['timeout_seconds'], 10800)
        metrics = graph_check_run.rescore(shared()['root'] / 'staged', self.sha, result, self.out / gc.MODEL_NAME,
                                          self.facts)
        self.assertEqual(metrics, result['selected_validation'])

    def test_no_facts_runs_keep_the_shorter_booking(self):
        no_facts = next(r for r, (g, _, _) in rt.TUNING.items() if g == 'no_metadata')
        m = nm.build_bundle(no_facts, DATASET_REF, self.sha, self.facts, self.facts_sha, self.case / 'b',
                            reports=self.case)
        self.assertEqual(m['timeout_seconds'], gc.BOOKING)

    def test_final_runs_are_batch_2_and_held_to_its_own_ledger(self):
        reports = self.case / 'reports'
        for run, (g, c, lr) in rt.TUNING.items():
            if (g, c) == ('kg_v2_c', 'all_ratings'):
                collected(reports, run, g, c, lr, 0.03)
        final = next(r for r, (g, c, _) in rt.FINAL.items() if (g, c) == ('kg_v2_c', 'all_ratings'))
        m = nm.build_bundle(final, DATASET_REF, self.sha, self.facts, self.facts_sha, self.case / 'f', reports=reports)
        self.assertEqual((m['spec']['learning_rate'], m['spec']['stage'], m['max_total_gpu_seconds']),
                         (0.0005, 'final', nm.BATCHES[2][1]))
        sha = load_bundle(self.case / 'f')[1]
        with self.assertRaisesRegex(Amazon4UError, 'not in approved batch'):
            nm.approver(reports)(self.approval(), m, sha)
        self.assertEqual(nm.batch_ledger(2)(reports), 0)
        self.assertEqual(nm.batch_ledger(1)(reports), 3 * 600)
        (reports / f'run-{final}.reserved.json').write_text(json.dumps({'booked_gpu_seconds': 10800}))
        self.assertEqual(nm.batch_ledger(2)(reports), 10800)

    def test_mismatched_approvals_are_refused(self):
        approve, sha = nm.approver(self.case), load_bundle(self.bundle)[1]
        for change in ({'batch': 2}, {'plan_sha256': '0' * 64}, {'cap_gpu_seconds': 50400},
                       {'schema_version': rt.SCHEMA_APPROVAL}, {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(self.approval(**change), self.manifest, sha)
        approve(self.approval(), self.manifest, sha)
        for change in ({'timeout_seconds': gc.BOOKING}, {'spec': {**self.manifest['spec'], 'design': 'frozen'}}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(self.approval(), {**self.manifest, **change}, sha)
