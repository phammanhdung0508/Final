"""Protocol v3 step 4 on Kaggle: plan, tuning rule, batches, graph dataset, approval and collection.

The kernel of run 1 (v3 graph, all ratings, learning rate 0.0005, seed 42) runs on CPU over the shared synthetic
dataset, with a synthetic v3 graph table pinned in place of the graph of record.
"""

import csv
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_kg_gnn_v3 as v3
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from scripts import graph_check_run, kg_v3_graph
from scripts import mlflow_import as loader
from test_amazon4u_graph_check import as_gpu
from test_amazon4u_gpu import FakeCli, pushed
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared

ROOT = Path(__file__).resolve().parents[1]


def collected(reports, run, score, seconds=600):
    """A ledger entry for a collected run, as `collect` leaves it."""
    graph, condition, lr = v3.TUNING[run]
    (reports / f'run-{run}').mkdir(parents=True)
    (reports / f'run-{run}.reserved.json').write_text(json.dumps({'booked_gpu_seconds': v3.BOOKINGS[graph]}))
    (reports / f'run-{run}' / 'record.json').write_text(json.dumps({
        'spec': {'graph': graph, 'condition': condition, 'learning_rate': lr, 'stage': 'tuning'},
        'best_validation_NDCG@10': score, 'actual_gpu_seconds': seconds}))


def fixture_graph(splits, root, dataset_sha):
    with open(splits / 'splits' / 'Musical_Instruments.train.csv', newline='') as f:
        products = sorted({r['parent_asin'] for r in csv.DictReader(f)})
    rows = []
    for i, p in enumerate(products):
        rows += [(p, 'category', 'c:["Musical Instruments"]'), (p, 'brand', f'brand {i % 3}'),
                 (p, 'attribute', f'color=c{i % 2}'), (p, 'is_family' if i % 4 == 0 else 'serves_family', 'guitar'),
                 (p, 'series', f'brand {i % 3}:s')]
    rows += [(products[1], 'accessory_for', products[0]), (products[0], 'has_accessory', products[1])]
    out = root / 'kg-v3-graph'
    out.mkdir()
    table = out / kg_v3_graph.TABLE
    pq.write_table(pa.table({k: [r[i] for r in rows] for i, k in enumerate(('subject', 'relation', 'value'))}), table)
    (out / kg_v3_graph.MANIFEST).write_text(json.dumps({
        'table_sha256': hashlib.sha256(table.read_bytes()).hexdigest(), 'dataset_manifest_sha256': dataset_sha}))
    return out, hashlib.sha256((out / kg_v3_graph.MANIFEST).read_bytes()).hexdigest()


class KgGnnV3Tests(ProfileCase):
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
        cls.bundle, cls.out = tmp / 'bundle', tmp / 'working'
        cls.manifest = v3.build_bundle(1, DATASET_REF, cls.sha, cls.graph, cls.bundle, reports=tmp / 'no-reports')
        cls.out.mkdir()
        kernel = runpy.run_path(str(cls.bundle / 'kernel.py'))
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            kernel['main']('cpu', 'none', cls.out, inputs)
        cls.result = json.loads((cls.out / gc.RESULT_NAME).read_text())

    @classmethod
    def tearDownClass(cls):
        cls._pin.stop()
        cls._t.cleanup()

    def approval(self, **changes):
        m = self.manifest
        return {'schema_version': v3.SCHEMA_APPROVAL, 'batch': 1, 'plan_sha256': m['plan_sha256'],
                'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
                'dataset_manifest_sha256': self.sha, 'graph_dataset_ref': v3.GRAPH_DATASET,
                'graph_manifest_sha256': self.graph_sha, 'cap_gpu_seconds': v3.BATCHES[1][1],
                'approved_by': 'user', 'approved_on': '2026-11-28', 'statement': 'approve step 4', **changes}

    def test_plan_tunes_three_rates_at_seed_42_then_trains_two_final_seeds(self):
        p = v3.plan(self.sha)
        tuning = sorted((s['graph'], s['condition'], s['learning_rate'], s['seed'], s['stage'])
                        for s in p['tuning_runs'].values())
        self.assertEqual(tuning, sorted((g, c, lr, 42, 'tuning') for g in ('kg_v3', 'no_metadata')
                                        for c in ('all_ratings', 'rating_ge_4') for lr in (0.0005, 0.001, 0.002)))
        self.assertEqual(sorted((f['graph'], f['condition'], f['seed']) for f in p['final_runs'].values()),
                         sorted((g, c, seed) for g in ('kg_v3', 'no_metadata')
                                for c in ('all_ratings', 'rating_ge_4') for seed in (2026, 3407)))
        self.assertEqual({s['design'] for s in p['tuning_runs'].values()}, {'no_matrices'})
        self.assertEqual((p['batches']['1']['runs'], p['batches']['2']['runs']),
                         (list(range(1, 13)), list(range(13, 21))))
        for run in (0, 21):
            with self.assertRaises(Amazon4UError):
                v3.run_spec(run, self.sha, self.case)

    def test_final_runs_wait_for_tuning_then_take_the_best_rate_of_their_group(self):
        reports = self.case / 'reports'
        final = next(r for r, (g, c, _) in v3.FINAL.items() if (g, c) == ('kg_v3', 'rating_ge_4'))
        with self.assertRaisesRegex(Amazon4UError, 'wait until all three tuning runs'):
            v3.run_spec(final, self.sha, reports)
        group = [r for r, (g, c, _) in v3.TUNING.items() if (g, c) == ('kg_v3', 'rating_ge_4')]
        for run, score in zip(group, (0.030, 0.032, 0.032)):
            collected(reports, run, score)
        spec = v3.run_spec(final, self.sha, reports)
        self.assertEqual((spec['learning_rate'], spec['stage'], spec['graph_facts_manifest_sha256']),
                         (0.001, 'final', self.graph_sha))
        other = next(r for r, (g, c, _) in v3.FINAL.items() if (g, c) == ('kg_v3', 'all_ratings'))
        with self.assertRaises(Amazon4UError):
            v3.run_spec(other, self.sha, reports)

    def test_final_runs_are_batch_2_with_its_own_cap_approval_and_ledger(self):
        reports = self.case / 'reports'
        for run, (g, c, lr) in v3.TUNING.items():
            if (g, c) == ('no_metadata', 'all_ratings'):
                collected(reports, run, 0.03 if lr == 0.0005 else 0.02)
        final = next(r for r, (g, c, _) in v3.FINAL.items() if (g, c) == ('no_metadata', 'all_ratings'))
        m = v3.build_bundle(final, DATASET_REF, self.sha, self.graph, self.case / 'f', reports=reports)
        self.assertEqual((m['spec']['learning_rate'], m['max_total_gpu_seconds']), (0.0005, v3.BATCHES[2][1]))
        sha = load_bundle(self.case / 'f')[1]
        with self.assertRaisesRegex(Amazon4UError, 'not in approved batch'):
            v3.approver(reports)(self.approval(), m, sha)
        v3.approver(reports)(self.approval(batch=2, cap_gpu_seconds=v3.BATCHES[2][1], plan_sha256=m['plan_sha256'],
                                           source_bundle_sha256=m['source_bundle_sha256']), m, sha)
        self.assertEqual((v3.batch_ledger(1)(reports), v3.batch_ledger(2)(reports)), (3 * 600, 0))
        (reports / f'run-{final}.reserved.json').write_text(json.dumps({'booked_gpu_seconds': gc.BOOKING}))
        self.assertEqual(v3.batch_ledger(2)(reports), gc.BOOKING)

    def test_kernel_trains_on_the_v3_graph_without_dropped_links_and_rescores_exactly(self):
        self.assertEqual(self.result['status'], 'run_complete')
        self.assertEqual(self.result['spec'], self.manifest['spec'])
        edges = self.result['graph_counts']['edges']
        self.assertGreater(edges['has_attribute'], 0)
        self.assertGreater(edges['has_brand'], 0)
        self.assertEqual([edges[r] for r in ('in_series', 'accessory_for', 'has_accessory')], [0, 0, 0])
        self.assertEqual(sorted(os.listdir(self.out)), [gc.MODEL_NAME, gc.RESULT_NAME])
        metrics = graph_check_run.rescore(shared()['root'] / 'staged', self.sha, self.result, self.out / gc.MODEL_NAME,
                                          self.graph)
        self.assertEqual(metrics, self.result['selected_validation'])

    def test_result_records_every_score_and_top_20_list_of_the_selected_epoch(self):
        r, selected = self.result, self.result['selected_validation']
        metrics = [f'{m}@{k}' for m in ('NDCG', 'HitRate') for k in (5, 10, 20)]
        self.assertEqual(sorted(r['per_user']), sorted(metrics))
        users = set(r['ndcg'])
        for m in metrics:
            self.assertEqual(set(r['per_user'][m]), users, m)
            self.assertAlmostEqual(sum(r['per_user'][m].values()) / len(users), selected[m], places=12, msg=m)
        self.assertEqual(r['per_user']['NDCG@10'], r['ndcg'])
        self.assertEqual(set(r['top_20']), users)
        self.assertTrue(all(len(top) <= 20 and len(set(top)) == len(top) for top in r['top_20'].values()))
        warm = r['audit']['warm_pool_size']
        for k in (5, 10, 20):
            covered = {p for top in r['top_20'].values() for p in top[:k]}
            self.assertEqual(r['selected_coverage'][f'CatalogCoverage@{k}'], len(covered) / warm)
        self.assertEqual(r['selected_coverage']['CatalogCoverage@10'], selected['CatalogCoverage@10'])

    def test_only_v3_graph_bundles_mount_the_graph_dataset_and_bookings_follow_the_graph(self):
        self.assertEqual(self.manifest['extra_dataset_refs'], [v3.GRAPH_DATASET])
        self.assertEqual(self.manifest['timeout_seconds'], 10800)
        bare = v3.build_bundle(7, DATASET_REF, self.sha, self.graph, self.case / 'b7', reports=self.case)
        self.assertEqual((bare['spec']['graph'], bare['extra_dataset_refs'], bare['timeout_seconds']),
                         ('no_metadata', [], gc.BOOKING))
        sources = json.loads((self.case / 'b7' / 'kernel-metadata.json').read_text())['dataset_sources']
        self.assertEqual(sources, [DATASET_REF])

    def test_a_graph_other_than_the_pinned_one_is_refused(self):
        with patch.object(v3, 'GRAPH_MANIFEST_SHA256', '1' * 64), self.assertRaisesRegex(ValueError, 'pinned'):
            v3.build_bundle(1, DATASET_REF, self.sha, self.graph, self.case / 'wrong', reports=self.case)
        self.assertFalse((self.case / 'wrong').exists())

    def test_mismatched_approvals_are_refused(self):
        sha, approve = load_bundle(self.bundle)[1], v3.approver(self.case)
        for change in ({'plan_sha256': '0' * 64}, {'batch': 2}, {'cap_gpu_seconds': v3.BATCHES[2][1]},
                       {'graph_manifest_sha256': '0' * 64},
                       {'graph_dataset_ref': gc.FACTS_DATASET}, {'schema_version': gc.SCHEMA_APPROVAL},
                       {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(self.approval(**change), self.manifest, sha)
        approve(self.approval(), self.manifest, sha)
        for change in ({'timeout_seconds': gc.BOOKING}, {'spec': {**self.manifest['spec'], 'stage': 'final'}},
                       {'extra_dataset_refs': [gc.FACTS_DATASET]}, {'purpose': 'research_training_v1'}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(self.approval(), {**self.manifest, **change}, sha)

    def test_launch_collects_the_run_and_its_model(self):
        gpu = self.case / 'gpu'
        as_gpu(self.out, gpu)
        shutil.copyfile(self.out / gc.MODEL_NAME, gpu / gc.MODEL_NAME)
        slug = self.manifest['kernel_ref'].split('/')[1]
        (self.case / 'out.log').write_text('step 4\n')
        d = self.case / 'kcli'
        d.mkdir()
        fake = FakeCli(d, push_stdout=pushed(1, self.manifest['kernel_ref']),
                       statuses=['KernelWorkerStatus.RUNNING', 'KernelWorkerStatus.COMPLETE'],
                       outputs={**{n: str(gpu / n) for n in os.listdir(gpu)}, f'{slug}.log': str(self.case / 'out.log')})
        approval = self.case / 'approval.json'
        approval.write_text(json.dumps(self.approval()))
        reports = self.case / 'reports'
        datasets, _ = self.datasets()
        with patch.dict(os.environ, {'FAKE_KAGGLE': str(fake.scenario_path)}):
            record = v3.launch(self.bundle, approval, fake.transport(), datasets, reports=reports)
        self.assertEqual(record['result_status'], 'run_complete')
        self.assertEqual(sorted(os.listdir(reports / 'run-1')),
                         [gc.MODEL_NAME, 'kernel-log.txt', 'record.json', gc.RESULT_NAME])
        self.assertEqual(record['extra_dataset_checks'], {v3.GRAPH_DATASET: {'status': 'ready', 'isPrivate': True}})

    def test_collected_result_loads_into_mlflow_under_the_v3_profile(self):
        profile = 'kg-gnn-v3-training-v1'
        record = loader.parse_result(json.dumps(self.result).encode(), profile, 'run-1', Path('/e/result.json'),
                                     profile=profile)
        self.assertEqual((dict(record.tags)['model'], dict(record.tags)['stage']), ('KG + GNN', 'tuning'))

    def test_adapter_loads_no_retired_v2_module(self):
        retired = json.loads((ROOT / 'configs/retire-v2-amendment.json').read_text())['retired_modules']
        code = ('import json, sys; sys.path.insert(0, "tests"); '
                'import multiautoresearch.adapters.amazon4u_kg_gnn_v3; print(json.dumps(sorted(sys.modules)))')
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(sorted(set(json.loads(out.stdout)) & set(retired)), [])
