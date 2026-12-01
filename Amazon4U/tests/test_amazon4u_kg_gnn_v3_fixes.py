"""The two KG + GNN fixes on Kaggle (docs/kg-gnn-v3-negatives-plan.md): plan, bundle, approval, launch.

The kernels of run 1 (v3 graph, weighted negatives) and run 7 (v3 graph, fact penalty) run on CPU over the
shared synthetic dataset, with a synthetic v3 graph table pinned in place of the graph of record.
"""

import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_kg_gnn_v3 as v3
from multiautoresearch.adapters import amazon4u_kg_gnn_v3_fixes as fixes
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from multiautoresearch.adapters.amazon4u_training import training_ledger
from test_amazon4u_graph_check import as_gpu
from test_amazon4u_gpu import FakeCli, pushed
from test_amazon4u_kg_gnn_v3 import fixture_graph
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared

ROOT = Path(__file__).resolve().parents[1]


def run_args(bundle):
    return runpy.run_path(str(bundle / 'kernel.py'))['RUN_ARGS']


class KgGnnV3FixesTests(ProfileCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._t = tempfile.TemporaryDirectory()
        tmp = Path(cls._t.name)
        cls.graph, cls.graph_sha = fixture_graph(shared()['root'], tmp, cls.sha)
        cls._pin = patch.object(v3, 'GRAPH_MANIFEST_SHA256', cls.graph_sha)
        cls._pin.start()
        inputs = tmp / 'input'
        shutil.copytree(shared()['root'] / 'input', inputs)
        v3.build_graph_upload_dir(cls.graph, cls.sha, inputs / 'amazon4u-mi-kg-v3-graph')
        cls.bundles, cls.manifests, cls.outs, cls.results = {}, {}, {}, {}
        for run in (1, 7):
            cls.bundles[run], cls.outs[run] = tmp / f'bundle-{run}', tmp / f'working-{run}'
            cls.manifests[run] = fixes.build_bundle(run, DATASET_REF, cls.sha, cls.graph, cls.bundles[run])
            cls.outs[run].mkdir()
            kernel = runpy.run_path(str(cls.bundles[run] / 'kernel.py'))
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
                kernel['main']('cpu', 'none', cls.outs[run], inputs)
            cls.results[run] = json.loads((cls.outs[run] / gc.RESULT_NAME).read_text())

    @classmethod
    def tearDownClass(cls):
        cls._pin.stop()
        cls._t.cleanup()

    def approval(self, run=1, **changes):
        m = self.manifests[run]
        return {'schema_version': fixes.SCHEMA_APPROVAL, 'batch': 1, 'plan_sha256': m['plan_sha256'],
                'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
                'dataset_manifest_sha256': self.sha, 'graph_dataset_ref': v3.GRAPH_DATASET,
                'graph_manifest_sha256': self.graph_sha, 'cap_gpu_seconds': 43200,
                'approved_by': 'user', 'approved_on': '2026-11-29', 'statement': 'Approval.', **changes}

    def test_plan_is_nine_runs_of_one_fix_each_at_three_seeds_and_a_repeat_of_run_4_in_one_batch(self):
        p = fixes.plan(self.sha)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(runs.pop(10), runs[4])
        fix_of = {r: ('negatives' if 'negatives' in s else 'fact_penalty') for r, s in runs.items()}
        self.assertEqual([(s['graph'], fix_of[r], s['seed']) for r, s in sorted(runs.items())],
                         [(g, f, seed) for g, f in (('kg_v3', 'negatives'), ('no_metadata', 'negatives'),
                                                    ('kg_v3', 'fact_penalty')) for seed in (42, 2026, 3407)])
        for r, s in runs.items():
            self.assertEqual((s['condition'], s['learning_rate'], s['design']), ('all_ratings', 0.0005, 'no_matrices'))
            self.assertNotIn('stage', s)
            self.assertFalse('negatives' in s and 'fact_penalty' in s, r)
            self.assertEqual(s.get('negatives', 'popularity_0.75'), 'popularity_0.75')
            self.assertEqual(s.get('fact_penalty', 0.0015), 0.0015)
        self.assertEqual(p['batches'], {'1': {'runs': list(range(1, 11)), 'cap_gpu_seconds': 43200}})
        for run in (0, 11):
            with self.assertRaises(Amazon4UError):
                fixes.run_spec(run, self.sha)

    def test_bundles_pass_their_fix_to_the_runner(self):
        self.assertEqual(run_args(self.bundles[1])[-4:-2], ['--negatives', 'popularity_0.75'])
        self.assertNotIn('--fact-penalty', run_args(self.bundles[1]))
        self.assertIn('--fact-penalty', run_args(self.bundles[7]))
        self.assertNotIn('--negatives', run_args(self.bundles[7]))
        bare = fixes.build_bundle(4, DATASET_REF, self.sha, self.graph, self.case / 'b4')
        self.assertEqual((bare['spec']['graph'], bare['extra_dataset_refs'], bare['timeout_seconds']),
                         ('no_metadata', [], gc.BOOKING))
        self.assertIn('--negatives', run_args(self.case / 'b4'))
        self.assertTrue(bare['kernel_ref'].startswith(f'{v3.OWNER}/amazon4u-kg-gnn-v3-fix-run-4-'))

    def test_kernels_train_with_the_planned_fix_and_record_it(self):
        for run in (1, 7):
            r = self.results[run]
            self.assertEqual((r['status'], r['spec']), ('run_complete', self.manifests[run]['spec']), run)
            self.assertEqual(sorted(os.listdir(self.outs[run])), [gc.MODEL_NAME, gc.RESULT_NAME])
        self.assertEqual(self.results[1]['spec']['negatives'], 'popularity_0.75')
        self.assertEqual(self.results[7]['spec']['fact_penalty'], 0.0015)

    def test_bundled_sources_hold_every_module_the_runner_imports(self):
        code = ('import json, sys; import scripts.graph_check_run; '
                'print(json.dumps(sorted(m.__file__ for m in list(sys.modules.values()) '
                'if getattr(m, "__file__", None) and m.__file__.startswith(sys.argv[1]))))')
        out = subprocess.run([sys.executable, '-c', code, str(ROOT)], cwd=ROOT, capture_output=True, text=True,
                             check=True)
        local = {str(Path(f).relative_to(ROOT)) for f in json.loads(out.stdout)}
        # The main checkout keeps its virtual environment under ROOT; installed packages are not sources.
        local = {f for f in local if not f.endswith('__init__.py') and not f.startswith('.venv/')}
        self.assertTrue(local <= set(self.manifests[1]['files']), sorted(local - set(self.manifests[1]['files'])))

    def test_mismatched_approvals_are_refused(self):
        sha = load_bundle(self.bundles[1])[1]
        for change in ({'plan_sha256': '0' * 64}, {'plan_sha256': v3.plan_sha256(self.sha)}, {'batch': 2},
                       {'cap_gpu_seconds': 18270}, {'cap_gpu_seconds': v3.BATCHES[1][1]},
                       {'graph_manifest_sha256': '0' * 64}, {'graph_dataset_ref': gc.FACTS_DATASET},
                       {'schema_version': v3.SCHEMA_APPROVAL}, {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                fixes.approve(self.approval(**change), self.manifests[1], sha)
        fixes.approve(self.approval(), self.manifests[1], sha)
        spec = self.manifests[1]['spec']
        for change in ({'timeout_seconds': gc.BOOKING}, {'max_total_gpu_seconds': 18270},
                       {'spec': {**spec, 'seed': 7}},
                       {'spec': {k: v for k, v in spec.items() if k != 'negatives'}},
                       {'spec': {**spec, 'fact_penalty': 0.0015}},
                       {'extra_dataset_refs': []}, {'purpose': v3.PURPOSE}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                fixes.approve(self.approval(), {**self.manifests[1], **change}, sha)

    def gpu_outputs(self, run):
        gpu = self.case / 'gpu'
        as_gpu(self.outs[run], gpu)
        shutil.copyfile(self.outs[run] / gc.MODEL_NAME, gpu / gc.MODEL_NAME)
        (self.case / 'out.log').write_text('fix run\n')
        slug = self.manifests[run]['kernel_ref'].split('/')[1]
        return {**{n: str(gpu / n) for n in os.listdir(gpu)}, f'{slug}.log': str(self.case / 'out.log')}

    def test_launch_collects_the_run_and_its_model(self):
        d = self.case / 'kcli'
        d.mkdir()
        fake = FakeCli(d, push_stdout=pushed(1, self.manifests[7]['kernel_ref']),
                       statuses=['KernelWorkerStatus.RUNNING', 'KernelWorkerStatus.COMPLETE'],
                       outputs=self.gpu_outputs(7))
        approval = self.case / 'approval.json'
        approval.write_text(json.dumps(self.approval(7)))
        reports = self.case / 'reports'
        datasets, _ = self.datasets()
        with patch.dict(os.environ, {'FAKE_KAGGLE': str(fake.scenario_path)}):
            record = fixes.launch(self.bundles[7], approval, fake.transport(), datasets, reports=reports)
        self.assertEqual((record['result_status'], record['spec']['fact_penalty']), ('run_complete', 0.0015))
        self.assertEqual(sorted(os.listdir(reports / 'run-7')),
                         [gc.MODEL_NAME, 'kernel-log.txt', 'record.json', gc.RESULT_NAME])
        self.assertEqual(training_ledger(reports), record['actual_gpu_seconds'])

    def test_a_run_given_up_in_the_queue_that_later_completes_is_recovered_without_a_push(self):
        d = self.case / 'kcli'
        d.mkdir()
        fake = FakeCli(d, push_stdout=pushed(1, self.manifests[1]['kernel_ref']), statuses=['KernelWorkerStatus.QUEUED'],
                       outputs=self.gpu_outputs(1))
        approval = self.case / 'approval.json'
        approval.write_text(json.dumps(self.approval()))
        reports, now = self.case / 'reports', [0.0]
        clock, sleep = (lambda: now[0]), (lambda s: now.__setitem__(0, now[0] + s))
        datasets, _ = self.datasets()
        with patch.dict(os.environ, {'FAKE_KAGGLE': str(fake.scenario_path)}):
            with self.assertRaisesRegex(Amazon4UError, 'failed at queue'):
                fixes.launch(self.bundles[1], approval, fake.transport(), datasets, reports=reports, clock=clock,
                             sleep=sleep)
            self.assertLess(now[0], fixes.QUEUE_LIMIT_SECONDS + 120)
            scenario = json.loads(fake.scenario_path.read_text())
            fake.scenario_path.write_text(json.dumps(dict(scenario, statuses=['KernelWorkerStatus.COMPLETE'])))
            pushes = len(fake.calls('push'))
            record = fixes.recover(self.bundles[1], approval, fake.transport(), reports=reports, clock=clock,
                                   sleep=sleep)
        self.assertEqual((record['result_status'], record['recovered_from']['stage']), ('run_complete', 'queue'))
        self.assertEqual(len(fake.calls('push')), pushes)
        self.assertEqual(training_ledger(reports), record['actual_gpu_seconds'])

    def test_adapter_loads_no_retired_v2_module(self):
        retired = json.loads((ROOT / 'configs/retire-v2-amendment.json').read_text())['retired_modules']
        code = ('import json, sys; sys.path.insert(0, "tests"); '
                'import multiautoresearch.adapters.amazon4u_kg_gnn_v3_fixes; print(json.dumps(sorted(sys.modules)))')
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(sorted(set(json.loads(out.stdout)) & set(retired)), [])
