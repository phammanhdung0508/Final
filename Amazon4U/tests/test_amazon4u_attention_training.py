"""Attention KG + GNN training on Kaggle: plan, booking, final rule and approval.

The kernel of run 1 (extended graph, tuning, attention) runs on CPU over the shared synthetic
dataset, records the learned attention weights, and its saved model rescores exactly.
"""

import json
import os
import runpy
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from multiautoresearch.adapters import amazon4u_attention_training as at
from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_research_training as rt
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_kaggle import CANCELED_PUSH, KaggleCliTransport
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from scripts import graph_check_run
from test_amazon4u_gpu import FakeCli
from test_amazon4u_graph_check import fixture_facts
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared
from test_amazon4u_research_training import as_gpu, collected


class AttentionTrainingTests(ProfileCase):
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
        cls.manifest = at.build_bundle(1, DATASET_REF, cls.sha, cls.facts, cls.facts_sha, cls.bundle,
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
        return {'schema_version': at.SCHEMA_APPROVAL, 'plan_sha256': m['plan_sha256'],
                'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
                'dataset_manifest_sha256': self.sha, 'graph_facts_dataset_ref': gc.FACTS_DATASET,
                'graph_facts_manifest_sha256': self.facts_sha, 'cap_gpu_seconds': at.CAP_GPU_SECONDS,
                'approved_by': 'user', 'approved_on': '2026-11-10', 'statement': 'Run all 10 on Kaggle.', **changes}

    def test_plan_has_six_tuning_and_four_final_runs_on_the_facts_graph(self):
        p = at.plan(self.sha, self.facts_sha)
        self.assertEqual(sorted(int(r) for r in p['tuning_runs']), [1, 2, 3, 4, 5, 6])
        self.assertEqual(sorted(int(r) for r in p['final_runs']), [7, 8, 9, 10])
        self.assertEqual({(s['graph'], s['design'], s['seed']) for s in p['tuning_runs'].values()},
                         {('kg_v2_c', 'no_matrices_attention', 42)})
        self.assertEqual({s['seed'] for s in p['final_runs'].values()}, {2026, 3407})

    def test_kernel_trains_with_attention_and_its_model_rescores_exactly(self):
        result = json.loads((self.out / gc.RESULT_NAME).read_text())
        self.assertEqual(result['spec'], self.manifest['spec'])
        self.assertEqual(result['plan'], 'docs/attention-variant-plan.md')
        self.assertEqual(result['attention']['epoch'], result['selected_epoch'])
        self.assertIn('Product', result['attention']['weights']['layer_0'])
        self.assertEqual(self.manifest['timeout_seconds'], at.BOOKING)
        metrics = graph_check_run.rescore(shared()['root'] / 'staged', self.sha, result, self.out / gc.MODEL_NAME,
                                          self.facts)
        self.assertEqual(metrics, result['selected_validation'])

    def test_final_runs_wait_for_tuning_and_use_the_best_rate(self):
        reports = self.case / 'reports'
        final = next(r for r, (c, _) in at.FINAL.items() if c == 'all_ratings')
        with self.assertRaisesRegex(Amazon4UError, 'wait until'):
            at.run_spec(final, self.sha, self.facts_sha, reports)
        for run, (c, lr) in at.TUNING.items():
            if c == 'all_ratings':
                collected(reports, run, 'kg_v2_c', c, lr, 0.03 if lr == 0.001 else 0.02)
        spec = at.run_spec(final, self.sha, self.facts_sha, reports)
        self.assertEqual((spec['learning_rate'], spec['stage'], spec['design']), (0.001, 'final', at.DESIGN))

    def test_run_11_repeats_run_1_under_a_new_kernel(self):
        m = at.build_bundle(11, DATASET_REF, self.sha, self.facts, self.facts_sha, self.case / 'bundle-11',
                            reports=self.case / 'no-reports')
        self.assertEqual(m['spec'], self.manifest['spec'])
        self.assertNotEqual(m['kernel_ref'], self.manifest['kernel_ref'])
        with self.assertRaises(Amazon4UError):
            at.run_spec(12, self.sha, self.facts_sha, self.case)

    def canceled_launch(self, reports):
        """Launch run 1 as CLI 2.2.5 reported it on 2026-11-09: a push error although Kaggle took it."""
        class CanceledPush(KaggleCliTransport):
            def require_cli_version(self):
                pass

            def push(self, bundle_dir, **kw):
                return {'returncode': 1, 'error': CANCELED_PUSH, 'acknowledged_version': None}

        approval = self.case / 'approval.json'
        approval.write_text(json.dumps(self.approval()))
        datasets, _ = self.datasets()
        with self.assertRaisesRegex(Amazon4UError, 'failed at receipt'):
            at.launch(self.bundle, approval, CanceledPush('unused'), datasets, reports=reports)
        return approval

    def held_by_kaggle(self):
        gpu = self.case / 'gpu'
        as_gpu(self.out, gpu)
        log = self.case / 'out.log'
        log.write_text('attention training\n')
        d = self.case / 'kcli'
        d.mkdir()
        fake = FakeCli(d, push_stdout='', statuses=['KernelWorkerStatus.COMPLETE'],
                       outputs={**{n: str(gpu / n) for n in os.listdir(gpu)},
                                f'{self.manifest["kernel_ref"].split("/")[1]}.log': str(log)})
        patcher = patch.dict(os.environ, {'FAKE_KAGGLE': str(fake.scenario_path)})
        patcher.start()
        self.addCleanup(patcher.stop)
        return fake

    def test_canceled_push_is_recovered_with_the_launch_checks_and_never_repushed(self):
        reports = self.case / 'reports'
        approval = self.canceled_launch(reports)
        failure = (reports / 'run-1.failure.json').read_bytes()
        fake = self.held_by_kaggle()
        record = at.recover(self.bundle, approval, fake.transport(), reports=reports, sleep=lambda s: None)
        self.assertEqual(record['result_status'], 'run_complete')
        self.assertEqual(record['recovered_from'], {'stage': 'receipt', 'reason': json.loads(failure)['reason']})
        self.assertEqual(record['receipt']['acknowledged_by'], 'status_on_recovery')
        self.assertEqual(json.loads((reports / 'run-1.recovery.json').read_text())['result'], 'collected')
        self.assertEqual((reports / 'run-1.failure.json').read_bytes(), failure)
        self.assertEqual(fake.calls('push'), [])
        self.assertEqual(rt.select_learning_rate(reports, 'kg_v2_c', 'all_ratings'), None)
        self.assertLess(at.training_ledger(reports), at.BOOKING)
        with self.assertRaisesRegex(Amazon4UError, 'already attempted'):
            at.recover(self.bundle, approval, fake.transport(), reports=reports, sleep=lambda s: None)

    def test_recovery_needs_a_canceled_push_of_this_bundle(self):
        reports = self.case / 'reports'
        approval = self.canceled_launch(reports)
        fake = self.held_by_kaggle()
        failure = json.loads((reports / 'run-1.failure.json').read_text())
        (reports / 'run-1.failure.json').write_text(json.dumps({**failure, 'reason': 'Notebook not found'}))
        with self.assertRaisesRegex(Amazon4UError, 'canceled push'):
            at.recover(self.bundle, approval, fake.transport(), reports=reports, sleep=lambda s: None)
        self.assertEqual(fake.calls(), [])
        self.assertFalse((reports / 'run-1').exists())

    def test_mismatched_approvals_and_bundles_are_refused(self):
        approve, sha = at.approver(self.case), load_bundle(self.bundle)[1]
        for change in ({'plan_sha256': '0' * 64}, {'cap_gpu_seconds': 36000},
                       {'schema_version': rt.SCHEMA_APPROVAL}, {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(self.approval(**change), self.manifest, sha)
        approve(self.approval(), self.manifest, sha)
        for change in ({'timeout_seconds': 10800}, {'spec': {**self.manifest['spec'], 'design': 'no_matrices'}},
                       {'purpose': 'nomatrix_training_v1'}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(self.approval(), {**self.manifest, **change}, sha)
