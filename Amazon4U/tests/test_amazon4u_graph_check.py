"""KG + GNN graph check on Kaggle: plan, bundles, approval and collection against fake CLIs.

The kernel of run 1 (kg_v2_c, with packed graph facts) and run 3 (no_metadata) runs on
CPU over the shared synthetic dataset. Launch tests relabel those outputs as a cuda:0 run.
"""

import copy
import csv
import json
import os
import runpy
import tempfile
from pathlib import Path
from unittest.mock import patch

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from scripts import graph_facts
from scripts.gpu_runtime import EXPECTED_DETERMINISM
from test_amazon4u_gpu import FakeCli, pushed
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared


def fixture_facts(root):
    with open(root / 'splits' / 'Musical_Instruments.train.csv', newline='') as f:
        products = sorted({r['parent_asin'] for r in csv.DictReader(f)})
    brands = {p: f'brand {i % 3}' for i, p in enumerate(products)}
    attributes = {p: [f'color=c{i % 2}'] for i, p in enumerate(products)}
    roles = {p: ({'guitar'}, set()) if i % 4 == 0 else (set(), {'guitar'}) for i, p in enumerate(products)}
    out = root / 'graph-facts'
    if not out.exists():
        graph_facts.write(graph_facts.fact_rows(brands, attributes, roles, products), out,
                          kg_v2_facts_sha256='0' * 64, training_products=len(products))
    return out, gc._sha256((out / graph_facts.MANIFEST).read_bytes())


def as_gpu(out, dest):
    dest.mkdir()
    result = json.loads((out / gc.RESULT_NAME).read_text())
    result['environment'].update(device='cuda:0', used_device_count=1, visible_device_count=1)
    result['determinism'] = copy.deepcopy(EXPECTED_DETERMINISM)
    (dest / gc.RESULT_NAME).write_text(json.dumps(result))
    return result


class GraphCheckTests(ProfileCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._t = tempfile.TemporaryDirectory()
        tmp = Path(cls._t.name)
        cls.facts, cls.facts_sha = fixture_facts(shared()['root'])
        cls.bundles, cls.outs, cls.manifests = {}, {}, {}
        for run in (1, 3):
            bundle, out = tmp / f'bundle-{run}', tmp / f'working-{run}'
            cls.manifests[run] = gc.build_bundle(run, DATASET_REF, cls.sha, cls.facts, cls.facts_sha, bundle)
            out.mkdir()
            kernel = runpy.run_path(str(bundle / 'kernel.py'))
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
                kernel['main']('cpu', 'none', out, shared()['root'] / 'input')
            cls.bundles[run], cls.outs[run] = bundle, out

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def approval(self, **changes):
        m = self.manifests[1]
        path = self.case / 'approval.json'
        path.write_text(json.dumps({
            'schema_version': gc.SCHEMA_APPROVAL, 'plan_sha256': m['plan_sha256'],
            'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
            'dataset_manifest_sha256': self.sha, 'graph_facts_manifest_sha256': self.facts_sha,
            'cap_gpu_seconds': gc.CAP_GPU_SECONDS, 'approved_by': 'user', 'approved_on': '2026-10-28',
            'statement': 'approve the 4 graph check runs', **changes}))
        return path

    def kernels(self, run, result_dir):
        slug = self.manifests[run]['kernel_ref'].split('/')[1]
        log = self.case / 'out.log'
        log.write_text('graph check\n')
        d = self.case / f'kcli-{run}'
        d.mkdir()
        outputs = {n: str(result_dir / n) for n in os.listdir(result_dir)}
        fake = FakeCli(d, push_stdout=pushed(run, self.manifests[run]['kernel_ref']),
                       statuses=['KernelWorkerStatus.RUNNING', 'KernelWorkerStatus.COMPLETE'],
                       outputs={**outputs, f'{slug}.log': str(log)})
        patcher = patch.dict(os.environ, {'FAKE_KAGGLE': str(fake.scenario_path)})
        patcher.start()
        self.addCleanup(patcher.stop)
        return fake

    def test_kernels_run_the_planned_graphs_and_keep_per_user_scores(self):
        for run, graph in ((1, 'kg_v2_c'), (3, 'no_metadata')):
            result = json.loads((self.outs[run] / gc.RESULT_NAME).read_text())
            self.assertEqual(sorted(os.listdir(self.outs[run])), [gc.RESULT_NAME])
            self.assertEqual(result['status'], 'run_complete')
            self.assertEqual(result['spec'], self.manifests[run]['spec'])
            self.assertEqual(result['spec']['graph'], graph)
            self.assertTrue(result['ndcg'])
        v2 = json.loads((self.outs[1] / gc.RESULT_NAME).read_text())['graph_counts']
        bare = json.loads((self.outs[3] / gc.RESULT_NAME).read_text())['graph_counts']
        self.assertGreater(v2['edges']['has_attribute'], 0)
        self.assertGreater(v2['edges']['serves_family'], 0)
        self.assertEqual(bare['edges']['has_brand'], 0)
        self.assertEqual(bare['edges']['belongs_to'], 0)

    def test_only_kg_v2_c_bundles_carry_facts(self):
        self.assertTrue(any(f.startswith('facts/') for f in self.manifests[1]['files']))
        self.assertFalse(any(f.startswith('facts/') for f in self.manifests[3]['files']))
        self.assertIsNone(self.manifests[3]['spec']['graph_facts_manifest_sha256'])

    def test_plan_holds_four_runs_and_refuses_anything_else(self):
        self.assertEqual(len(gc.plan(self.sha, self.facts_sha)['runs']), 4)
        for run in (0, 5):
            with self.assertRaises(Amazon4UError):
                gc.build_bundle(run, DATASET_REF, self.sha, self.facts, self.facts_sha, self.case / f'b{run}')
        with self.assertRaises(ValueError):
            gc.build_bundle(1, DATASET_REF, self.sha, self.facts, '1' * 64, self.case / 'wrong-facts')

    def test_launch_collects_and_records_actual_use(self):
        gpu = self.case / 'gpu'
        as_gpu(self.outs[1], gpu)
        reports = self.case / 'reports'
        fake = self.kernels(1, gpu)
        record = gc.launch(self.bundles[1], self.approval(), fake.transport(), self.datasets()[0], reports=reports)
        self.assertEqual(record['result_status'], 'run_complete')
        self.assertEqual(sorted(os.listdir(reports / 'run-1')), ['kernel-log.txt', 'record.json', 'result.json'])
        self.assertLess(gc.training_ledger(reports), gc.BOOKING)
        self.assertEqual(record['test_execution'], 'not_run')

    def test_mismatched_approvals_are_refused(self):
        m, sha = self.manifests[1], load_bundle(self.bundles[1])[1]
        for change in ({'plan_sha256': '0' * 64}, {'source_bundle_sha256': '0' * 64},
                       {'graph_facts_manifest_sha256': '0' * 64}, {'cap_gpu_seconds': 10 ** 6},
                       {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                gc.approve(json.loads(self.approval(**change).read_text()), m, sha)
        gc.approve(json.loads(self.approval().read_text()), m, sha)

    def test_cpu_or_tampered_results_are_not_collected(self):
        good = as_gpu(self.outs[1], self.case / 'g')
        gc.check_result(good, self.manifests[1])
        first = str(sorted(good['ndcg'])[0])
        for name, change in {
                'cpu': lambda r: r['environment'].update(device='cpu'),
                'determinism': lambda r: r.update(determinism=None),
                'other run': lambda r: r.update(spec=self.manifests[3]['spec']),
                'selected epoch': lambda r: r.update(selected_epoch=r['epochs_run']),
                'per-user scores': lambda r: r['ndcg'].update({first: r['ndcg'][first] + 0.5}),
                'not stopped': lambda r: r.update(stop_reason=None)}.items():
            bad = copy.deepcopy(good)
            change(bad)
            with self.subTest(name), self.assertRaises(Amazon4UError):
                gc.check_result(bad, self.manifests[1])
