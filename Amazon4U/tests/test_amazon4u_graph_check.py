"""KG + GNN graph check on Kaggle: plan, bundles, approval and collection against fake CLIs.

The kernel of run 5 (kg_v2_c, graph facts from their own mounted dataset) and run 3
(no_metadata) runs on CPU over the shared synthetic dataset. Launch tests relabel those
outputs as a cuda:0 run.
"""

import copy
import csv
import json
import os
import runpy
import shutil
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
        inputs = tmp / 'input'
        shutil.copytree(shared()['root'] / 'input', inputs)
        gc.build_facts_upload_dir(cls.facts, cls.facts_sha, inputs / 'amazon4u-mi-graph-facts')
        cls.bundles, cls.outs, cls.manifests = {}, {}, {}
        for run in (5, 3):
            bundle, out = tmp / f'bundle-{run}', tmp / f'working-{run}'
            cls.manifests[run] = gc.build_bundle(run, DATASET_REF, cls.sha, cls.facts, cls.facts_sha, bundle)
            out.mkdir()
            kernel = runpy.run_path(str(bundle / 'kernel.py'))
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
                kernel['main']('cpu', 'none', out, inputs)
            cls.bundles[run], cls.outs[run] = bundle, out

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def approval(self, **changes):
        m = self.manifests[5]
        path = self.case / 'approval.json'
        path.write_text(json.dumps({
            'schema_version': gc.SCHEMA_APPROVAL, 'plan_sha256': m['plan_sha256'],
            'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
            'dataset_manifest_sha256': self.sha, 'graph_facts_dataset_ref': gc.FACTS_DATASET,
            'graph_facts_manifest_sha256': self.facts_sha,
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
        fake = FakeCli(d, push_stdout=pushed(1, self.manifests[run]['kernel_ref']),
                       statuses=['KernelWorkerStatus.RUNNING', 'KernelWorkerStatus.COMPLETE'],
                       outputs={**outputs, f'{slug}.log': str(log)})
        patcher = patch.dict(os.environ, {'FAKE_KAGGLE': str(fake.scenario_path)})
        patcher.start()
        self.addCleanup(patcher.stop)
        return fake

    def test_kernels_run_the_planned_graphs_and_keep_per_user_scores(self):
        for run, graph in ((5, 'kg_v2_c'), (3, 'no_metadata')):
            result = json.loads((self.outs[run] / gc.RESULT_NAME).read_text())
            self.assertEqual(sorted(os.listdir(self.outs[run])), [gc.RESULT_NAME])
            self.assertEqual(result['status'], 'run_complete')
            self.assertEqual(result['spec'], self.manifests[run]['spec'])
            self.assertEqual(result['spec']['graph'], graph)
            self.assertTrue(result['ndcg'])
        v2 = json.loads((self.outs[5] / gc.RESULT_NAME).read_text())['graph_counts']
        bare = json.loads((self.outs[3] / gc.RESULT_NAME).read_text())['graph_counts']
        self.assertGreater(v2['edges']['has_attribute'], 0)
        self.assertGreater(v2['edges']['serves_family'], 0)
        self.assertEqual(bare['edges']['has_brand'], 0)
        self.assertEqual(bare['edges']['belongs_to'], 0)

    def test_only_kg_v2_c_bundles_mount_the_facts_dataset(self):
        sources = {run: json.loads((self.bundles[run] / 'kernel-metadata.json').read_text())['dataset_sources']
                   for run in (5, 3)}
        self.assertEqual(sources, {5: [DATASET_REF, gc.FACTS_DATASET], 3: [DATASET_REF]})
        self.assertIsNone(self.manifests[3]['spec']['graph_facts_manifest_sha256'])
        self.assertEqual(self.manifests[3]['extra_dataset_refs'], [])

    def test_kg_v2_c_kernel_is_no_larger_than_the_no_metadata_kernel(self):
        # Kaggle refused the 1.21 MB kernel that packed the graph facts.
        sizes = {run: (self.bundles[run] / 'kernel.py').stat().st_size for run in (5, 3)}
        self.assertLess(abs(sizes[5] - sizes[3]), 1024)

    def test_plan_holds_four_runs_and_refuses_anything_else(self):
        self.assertEqual(sorted(gc.plan(self.sha, self.facts_sha)['runs']), ['3', '4', '5', '6'])
        for run in (0, 1, 2, 7):
            with self.assertRaises(Amazon4UError):
                gc.build_bundle(run, DATASET_REF, self.sha, self.facts, self.facts_sha, self.case / f'b{run}')
        with self.assertRaises(ValueError):
            gc.build_bundle(5, DATASET_REF, self.sha, self.facts, '1' * 64, self.case / 'wrong-facts')

    def test_launch_collects_and_records_actual_use(self):
        gpu = self.case / 'gpu'
        as_gpu(self.outs[5], gpu)
        reports = self.case / 'reports'
        fake = self.kernels(5, gpu)
        datasets, calls = self.datasets()
        record = gc.launch(self.bundles[5], self.approval(), fake.transport(), datasets, reports=reports)
        self.assertEqual(record['result_status'], 'run_complete')
        self.assertEqual(sorted(os.listdir(reports / 'run-5')), ['kernel-log.txt', 'record.json', 'result.json'])
        checked = [json.loads(line)[2] for line in calls.read_text().splitlines() if json.loads(line)[1] == 'status']
        self.assertEqual(checked, [DATASET_REF, gc.FACTS_DATASET])
        self.assertEqual(record['extra_dataset_checks'], {gc.FACTS_DATASET: {'status': 'ready', 'isPrivate': True}})
        self.assertLess(gc.training_ledger(reports), gc.BOOKING)
        self.assertEqual(record['test_execution'], 'not_run')

    def test_public_facts_dataset_is_refused_before_any_push(self):
        class Datasets:
            def require_ready_and_private(self, ref):
                if ref == gc.FACTS_DATASET:
                    raise Amazon4UError(f'dataset {ref} is not verified private; launch refused')
                return {'status': 'ready', 'isPrivate': True}

        class Transport:
            def require_cli_version(self):
                pass

        reports = self.case / 'reports'
        with self.assertRaisesRegex(Amazon4UError, 'graph-facts is not verified private'):
            gc.launch(self.bundles[5], self.approval(), Transport(), Datasets(), reports=reports)
        self.assertEqual(list(reports.iterdir()), [])

    def test_mismatched_approvals_are_refused(self):
        m, sha = self.manifests[5], load_bundle(self.bundles[5])[1]
        for change in ({'plan_sha256': '0' * 64}, {'source_bundle_sha256': '0' * 64},
                       {'graph_facts_dataset_ref': DATASET_REF},
                       {'graph_facts_manifest_sha256': '0' * 64}, {'cap_gpu_seconds': 10 ** 6},
                       {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                gc.approve(json.loads(self.approval(**change).read_text()), m, sha)
        gc.approve(json.loads(self.approval().read_text()), m, sha)

    def test_cpu_or_tampered_results_are_not_collected(self):
        good = as_gpu(self.outs[5], self.case / 'g')
        gc.check_result(good, self.manifests[5])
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
                gc.check_result(bad, self.manifests[5])
