"""The KG + GNN hill-climb on Kaggle (docs/kg-gnn-v3-hillclimb.md): plan, bundle, approval, launch.

Run 1's kernel (`no_product_ids`) and run 10's (`item_softmax` on `no_metadata`) run on CPU over
the shared synthetic dataset, with a synthetic v3 graph table pinned in place of the graph of record.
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

import torch

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_kg_gnn_v3 as v3
from multiautoresearch.adapters import amazon4u_kg_gnn_v3_fixes as fixes
from multiautoresearch.adapters import amazon4u_kg_gnn_v3_hillclimb as hc
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from multiautoresearch.adapters.amazon4u_training import training_ledger
from test_amazon4u_graph_check import as_gpu
from test_amazon4u_gpu import FakeCli, pushed
from test_amazon4u_kg_gnn_v3 import fixture_graph
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared

ROOT = Path(__file__).resolve().parents[1]
DESIGNS = ('no_product_ids', 'product_id_dropout', 'three_layers')
ROUND2 = {7: ('kg_v3', 'item_attention'), 8: ('no_metadata', 'item_attention'),
          9: ('kg_v3', 'item_softmax'), 10: ('no_metadata', 'item_softmax')}
# The round 1 plan digest the user's batch 1 approval holds, for the real dataset and graph.
REAL_DATASET_SHA = '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc'
REAL_GRAPH_SHA = 'c572f637ac83ada524b48bcae7127fa7893ce3ab4e386d0231b5cf7627266e7c'
ROUND1_PLAN_SHA = '4ac89d56dd38e899978d36475d23e35d2d9b094921acac31d0b55f6549ab8b8c'


def run_args(bundle):
    return runpy.run_path(str(bundle / 'kernel.py'))['RUN_ARGS']


class KgGnnV3HillclimbTests(ProfileCase):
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
        cls.bundle, cls.out = tmp / 'bundle-1', tmp / 'working-1'
        cls.manifest = hc.build_bundle(1, DATASET_REF, cls.sha, cls.graph, cls.bundle)
        cls.out.mkdir()
        kernel = runpy.run_path(str(cls.bundle / 'kernel.py'))
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            kernel['main']('cpu', 'none', cls.out, inputs)
        cls.result = json.loads((cls.out / gc.RESULT_NAME).read_text())
        cls.bundle10, cls.out10 = tmp / 'bundle-10', tmp / 'working-10'
        cls.manifest10 = hc.build_bundle(10, DATASET_REF, cls.sha, cls.graph, cls.bundle10)
        cls.out10.mkdir()
        kernel = runpy.run_path(str(cls.bundle10 / 'kernel.py'))
        with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
            kernel['main']('cpu', 'none', cls.out10, inputs)
        cls.result10 = json.loads((cls.out10 / gc.RESULT_NAME).read_text())

    @classmethod
    def tearDownClass(cls):
        cls._pin.stop()
        cls._t.cleanup()

    def approval(self, manifest=None, **changes):
        m = manifest or self.manifest
        return {'schema_version': hc.SCHEMA_APPROVAL, 'batch': hc.RUNS[m['run']].batch, 'plan_sha256': m['plan_sha256'],
                'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
                'dataset_manifest_sha256': self.sha, 'graph_dataset_ref': v3.GRAPH_DATASET,
                'graph_manifest_sha256': self.graph_sha, 'cap_gpu_seconds': 43200,
                'approved_by': 'user', 'approved_on': '2026-11-30', 'statement': 'Approval.', **changes}

    def test_plan_is_three_designs_at_seed_42_and_a_spare_of_each_in_one_batch(self):
        p = hc.plan(self.sha, 1)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual([runs[r]['design'] for r in (1, 2, 3)], list(DESIGNS))
        self.assertEqual(p['spares'], {'4': 1, '5': 2, '6': 3})
        for spare, original in ((4, 1), (5, 2), (6, 3)):
            self.assertEqual(runs[spare], runs[original])
        for s in runs.values():
            self.assertEqual((s['graph'], s['condition'], s['learning_rate'], s['seed']),
                             ('kg_v3', 'all_ratings', 0.0005, 42))
            self.assertEqual(s['graph_facts_manifest_sha256'], self.graph_sha)
            self.assertFalse({'stage', 'negatives', 'fact_penalty'} & set(s))
        self.assertEqual(p['batches'], {'1': {'runs': [1, 2, 3, 4, 5, 6], 'cap_gpu_seconds': 43200}})
        self.assertNotEqual(hc.plan_sha256(self.sha, 1), fixes.plan_sha256(self.sha))
        for run in (0, 81):
            with self.assertRaises(Amazon4UError):
                hc.run_spec(run, self.sha)
        for batch in (0, 16):
            with self.assertRaises(Amazon4UError):
                hc.plan(self.sha, batch)

    def test_round_2_plan_is_both_rules_on_both_graphs_and_a_spare_of_each(self):
        p = hc.plan(self.sha, 2)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), list(range(7, 15)))
        self.assertEqual({r: (runs[r]['graph'], runs[r]['design']) for r in ROUND2}, ROUND2)
        self.assertEqual(p['spares'], {'11': 7, '12': 8, '13': 9, '14': 10})
        for spare in range(11, 15):
            self.assertEqual(runs[spare], runs[spare - 4])
        for s in runs.values():
            self.assertEqual((s['condition'], s['learning_rate'], s['seed']), ('all_ratings', 0.0005, 42))
            self.assertEqual(s['graph_facts_manifest_sha256'], self.graph_sha if s['graph'] == 'kg_v3' else None)
        self.assertEqual(p['batches'], {'2': {'runs': list(range(7, 15)), 'cap_gpu_seconds': 43200}})
        self.assertEqual(p['booking_seconds'], v3.BOOKINGS)
        self.assertNotEqual(hc.plan_sha256(self.sha, 2), hc.plan_sha256(self.sha, 1))

    def test_round_3_plan_is_buyers_full_weight_on_kg_v3_at_two_seeds_and_a_spare_of_each(self):
        p = hc.plan(self.sha, 3)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual({r: (s['graph'], s['design'], s['seed']) for r, s in runs.items()},
                         {15: ('kg_v3', 'buyers_full_weight', 42), 16: ('kg_v3', 'buyers_full_weight', 2026),
                          17: ('kg_v3', 'buyers_full_weight', 42), 18: ('kg_v3', 'buyers_full_weight', 2026)})
        self.assertEqual(p['spares'], {'17': 15, '18': 16})
        for s in runs.values():
            self.assertEqual((s['condition'], s['learning_rate']), ('all_ratings', 0.0005))
            self.assertEqual(s['graph_facts_manifest_sha256'], self.graph_sha)
        self.assertEqual(p['batches'], {'3': {'runs': [15, 16, 17, 18], 'cap_gpu_seconds': 43200}})
        self.assertEqual(len({hc.plan_sha256(self.sha, b) for b in (1, 2, 3)}), 3)

    def test_round_4_plan_is_both_softmax_losses_for_kg_gnn_and_lightgcn_and_a_spare_of_each(self):
        p = hc.plan(self.sha, 4)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual({r: (s['graph'], s['design'], s['loss'], s['learning_rate'], s['batch_size'])
                          for r, s in runs.items() if r < 23},
                         {19: ('kg_v3', 'buyers_full_weight', 'softmax_dot', 0.0005, 1024),
                          20: ('kg_v3', 'buyers_full_weight', 'softmax_cos', 0.0005, 1024),
                          21: ('no_metadata', 'lightgcn', 'softmax_dot', 0.001, 2048),
                          22: ('no_metadata', 'lightgcn', 'softmax_cos', 0.001, 2048)})
        self.assertEqual(p['spares'], {'23': 19, '24': 20, '25': 21, '26': 22})
        for spare in range(23, 27):
            self.assertEqual(runs[spare], runs[spare - 4])
        for s in runs.values():
            self.assertEqual((s['condition'], s['seed']), ('all_ratings', 42))
            self.assertEqual(s['graph_facts_manifest_sha256'], self.graph_sha if s['graph'] == 'kg_v3' else None)
        self.assertEqual(len({hc.plan_sha256(self.sha, b) for b in (1, 2, 3, 4)}), 4)

    def test_round_4_confirmation_is_softmax_dot_at_the_other_seeds_and_the_no_facts_twin(self):
        p = hc.plan(self.sha, 5)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual({r: (s['graph'], s['design'], s['seed']) for r, s in runs.items() if r < 34},
                         {27: ('kg_v3', 'buyers_full_weight', 2026), 28: ('kg_v3', 'buyers_full_weight', 3407),
                          29: ('no_metadata', 'lightgcn', 2026), 30: ('no_metadata', 'lightgcn', 3407),
                          31: ('no_metadata', 'buyers_full_weight', 42),
                          32: ('no_metadata', 'buyers_full_weight', 2026),
                          33: ('no_metadata', 'buyers_full_weight', 3407)})
        self.assertEqual({s['loss'] for s in runs.values()}, {'softmax_dot'})
        self.assertEqual(p['spares'], {str(r + 7): r for r in range(27, 34)})
        for r, s in runs.items():
            self.assertEqual(s, runs[r - 7] if r >= 34 else s)
            self.assertEqual(s['learning_rate'], 0.001 if s['design'] == 'lightgcn' else 0.0005)
        self.assertEqual(len({hc.plan_sha256(self.sha, b) for b in (1, 2, 3, 4, 5)}), 5)

    def test_batch_6_repeats_the_refused_no_facts_runs_under_the_raised_cap(self):
        p = hc.plan(self.sha, 6)
        runs = {int(r): s for r, s in p['runs'].items()}
        five = {int(r): s for r, s in hc.plan(self.sha, 5)['runs'].items()}
        self.assertEqual(sorted(runs), list(range(41, 47)))
        for r in range(41, 44):
            self.assertEqual(runs[r], five[r - 10])
            self.assertEqual(runs[r + 3], runs[r])
        self.assertEqual(p['spares'], {'44': 41, '45': 42, '46': 43})
        self.assertEqual(p['batches'], {'6': {'runs': list(range(41, 47)), 'cap_gpu_seconds': 51000}})
        self.assertEqual(hc.plan(self.sha, 5)['batches']['5']['cap_gpu_seconds'], 43200)

    def test_batch_7_is_fact_shrinkage_on_kg_v3_at_seed_42_and_a_spare(self):
        p = hc.plan(self.sha, 7)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), [47, 48])
        self.assertEqual(runs[47], runs[48])
        self.assertEqual({k: runs[47][k] for k in ('graph', 'design', 'loss', 'seed', 'learning_rate')},
                         {'graph': 'kg_v3', 'design': 'fact_shrinkage', 'loss': 'softmax_dot', 'seed': 42,
                          'learning_rate': 0.0005})
        self.assertEqual(p['spares'], {'48': 47})
        self.assertEqual(p['batches'], {'7': {'runs': [47, 48], 'cap_gpu_seconds': 51000}})

    def test_batch_8_tunes_the_temperature_for_both_learned_models_under_the_raised_cap(self):
        p = hc.plan(self.sha, 8)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), list(range(49, 57)))
        self.assertEqual({r: (runs[r]['graph'], runs[r]['design'], runs[r]['loss'], runs[r]['seed'])
                          for r in range(49, 53)},
                         {49: ('kg_v3', 'buyers_full_weight', 'softmax_dot_t0.5', 42),
                          50: ('kg_v3', 'buyers_full_weight', 'softmax_dot_t0.2', 42),
                          51: ('no_metadata', 'lightgcn', 'softmax_dot_t0.5', 42),
                          52: ('no_metadata', 'lightgcn', 'softmax_dot_t0.2', 42)})
        for r in range(49, 53):
            self.assertEqual(runs[r + 4], runs[r])
        self.assertEqual(p['batches'], {'8': {'runs': list(range(49, 57)), 'cap_gpu_seconds': 66000}})

    def test_batch_9_is_fact_dropout_at_temperature_1_and_a_spare(self):
        p = hc.plan(self.sha, 9)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), [57, 58])
        self.assertEqual(runs[57], runs[58])
        self.assertEqual({k: runs[57][k] for k in ('graph', 'design', 'loss', 'seed')},
                         {'graph': 'kg_v3', 'design': 'fact_dropout', 'loss': 'softmax_dot', 'seed': 42})
        self.assertEqual(p['batches'], {'9': {'runs': [57, 58], 'cap_gpu_seconds': 66000}})

    def test_batch_10_confirms_fact_dropout_at_the_other_two_seeds(self):
        p = hc.plan(self.sha, 10)
        runs = {int(r): s for r, s in p['runs'].items()}
        nine = {int(r): s for r, s in hc.plan(self.sha, 9)['runs'].items()}
        self.assertEqual(sorted(runs), [59, 60, 61, 62])
        self.assertEqual({runs[r]['seed'] for r in (59, 60)}, {2026, 3407})
        for r in (59, 60):
            self.assertEqual({k: v for k, v in runs[r].items() if k != 'seed'},
                             {k: v for k, v in nine[57].items() if k != 'seed'})
            self.assertEqual(runs[r + 2], runs[r])

    def test_batch_11_is_restart_propagation_without_and_with_self_links_and_spares(self):
        p = hc.plan(self.sha, 11)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), [63, 64, 65, 66, 67, 68])
        self.assertEqual({r: runs[r]['design'] for r in (63, 64)}, {63: 'restart', 64: 'restart_self_links'})
        for r in (63, 64):
            self.assertEqual({k: runs[r][k] for k in ('graph', 'loss', 'seed', 'learning_rate')},
                             {'graph': 'kg_v3', 'loss': 'softmax_dot', 'seed': 42, 'learning_rate': 0.0005})
            self.assertEqual(runs[r + 2], runs[r])
            self.assertEqual(runs[r + 4], runs[r])
        self.assertEqual(p['batches'], {'11': {'runs': [63, 64, 65, 66, 67, 68], 'cap_gpu_seconds': 66000}})

    def test_batch_12_is_link_attention_and_two_spares(self):
        p = hc.plan(self.sha, 12)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), [69, 70, 71])
        self.assertEqual({k: runs[69][k] for k in ('graph', 'design', 'loss', 'seed', 'learning_rate')},
                         {'graph': 'kg_v3', 'design': 'link_attention', 'loss': 'softmax_dot', 'seed': 42,
                          'learning_rate': 0.0005})
        self.assertEqual(runs[70], runs[69])
        self.assertEqual(runs[71], runs[69])
        self.assertEqual(hc.plan(self.sha, 11)['batches'],
                         {'11': {'runs': [63, 64, 65, 66, 67, 68], 'cap_gpu_seconds': 66000}})

    def test_batch_13_is_user_facts_and_two_spares(self):
        p = hc.plan(self.sha, 13)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), [72, 73, 74])
        self.assertEqual((runs[72]['design'], runs[72]['loss'], runs[72]['seed']), ('user_facts', 'softmax_dot', 42))
        self.assertEqual(runs[73], runs[72])
        self.assertEqual(runs[74], runs[72])

    def test_batch_14_is_the_neighbour_cap_and_two_spares(self):
        p = hc.plan(self.sha, 14)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), [75, 76, 77])
        self.assertEqual((runs[75]['design'], runs[75]['loss'], runs[75]['seed']), ('neighbour_cap', 'softmax_dot', 42))
        self.assertEqual(runs[76], runs[75])
        self.assertEqual(runs[77], runs[75])

    def test_batch_15_is_the_combined_design_and_two_spares(self):
        p = hc.plan(self.sha, 15)
        runs = {int(r): s for r, s in p['runs'].items()}
        self.assertEqual(sorted(runs), [78, 79, 80])
        self.assertEqual((runs[78]['design'], runs[78]['loss'], runs[78]['seed']), ('combined', 'softmax_dot', 42))
        self.assertEqual(runs[79], runs[78])
        self.assertEqual(runs[80], runs[78])

    def test_earlier_batches_keep_the_bpr_recipe(self):
        for batch in (1, 2, 3):
            for s in hc.plan(self.sha, batch)['runs'].values():
                self.assertNotIn('loss', s)
                self.assertEqual((s['learning_rate'], s['batch_size']), (0.0005, 1024))

    def test_round_1_plan_digest_is_the_one_its_approval_holds(self):
        with patch.object(v3, 'GRAPH_MANIFEST_SHA256', REAL_GRAPH_SHA):
            self.assertEqual(hc.plan_sha256(REAL_DATASET_SHA, 1), ROUND1_PLAN_SHA)

    def test_bundles_pass_their_design_to_the_runner(self):
        for run, design in zip((1, 2, 3), DESIGNS):
            bundle = self.bundle if run == 1 else self.case / f'b{run}'
            manifest = self.manifest if run == 1 else hc.build_bundle(run, DATASET_REF, self.sha, self.graph, bundle)
            args = run_args(bundle)
            self.assertEqual(args[args.index('--design') + 1], design)
            self.assertNotIn('--negatives', args)
            self.assertNotIn('--fact-penalty', args)
            self.assertEqual((manifest['purpose'], manifest['extra_dataset_refs'], manifest['timeout_seconds']),
                             (hc.PURPOSE, [v3.GRAPH_DATASET], v3.BOOKINGS['kg_v3']))
            self.assertTrue(manifest['kernel_ref'].startswith(f'{v3.OWNER}/amazon4u-kg-gnn-v3-hc-run-{run}-'))

    def test_round_2_bundles_pass_their_design_and_book_their_graph(self):
        for run, (graph, design) in ROUND2.items():
            bundle = self.bundle10 if run == 10 else self.case / f'b{run}'
            manifest = self.manifest10 if run == 10 else hc.build_bundle(run, DATASET_REF, self.sha, self.graph, bundle)
            args = run_args(bundle)
            self.assertEqual(args[args.index('--design') + 1], design)
            self.assertEqual(args[args.index('--graph') + 1], graph)
            self.assertEqual(args[args.index('--runner-seconds') + 1], str(v3.BOOKINGS[graph] - 240))
            self.assertEqual((manifest['timeout_seconds'], manifest['max_runs'], manifest['max_total_gpu_seconds']),
                             (v3.BOOKINGS[graph], 14, 43200))
            self.assertEqual(manifest['extra_dataset_refs'], [v3.GRAPH_DATASET] if graph == 'kg_v3' else [])
            self.assertEqual(manifest['plan_sha256'], hc.plan_sha256(self.sha, 2))
            hc.approve(self.approval(manifest), manifest, load_bundle(bundle)[1])

    def test_round_2_kernel_trains_history_scoring_and_counts_empty_pairs(self):
        r = self.result10
        self.assertEqual((r['status'], r['spec'], r['plan']),
                         ('run_complete', self.manifest10['spec'], 'docs/kg-gnn-v3-hillclimb.md'))
        self.assertEqual(sorted(os.listdir(self.out10)), [gc.MODEL_NAME, gc.RESULT_NAME])
        self.assertTrue(all(type(e['empty_history_pairs']) is int for e in r['epochs']))
        saved = torch.load(self.out10 / gc.MODEL_NAME, map_location='cpu', weights_only=True)
        self.assertNotIn('history_attention', saved['parameters'])

    def test_batch_approvals_do_not_cross(self):
        sha10 = load_bundle(self.bundle10)[1]
        round1, round2 = self.approval(), self.approval(self.manifest10)
        hc.approve(round2, self.manifest10, sha10)
        for approval, manifest, sha in ((round1, self.manifest10, sha10),
                                        ({**round2, 'batch': 1}, self.manifest10, sha10),
                                        ({**round2, 'plan_sha256': hc.plan_sha256(self.sha, 1)},
                                         self.manifest10, sha10),
                                        (round2, self.manifest, load_bundle(self.bundle)[1])):
            with self.subTest(approval['batch']), self.assertRaises(Amazon4UError):
                hc.approve(approval, manifest, sha)
        spec = self.manifest10['spec']
        for change in ({'spec': {**spec, 'design': 'item_attention'}}, {'spec': {**spec, 'graph': 'kg_v3'}},
                       {'timeout_seconds': v3.BOOKINGS['kg_v3']}, {'extra_dataset_refs': [v3.GRAPH_DATASET]}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                hc.approve(round2, {**self.manifest10, **change}, sha10)

    def test_kernel_trains_the_planned_design_and_keeps_products_at_zero(self):
        r = self.result
        self.assertEqual((r['status'], r['spec'], r['plan']),
                         ('run_complete', self.manifest['spec'], 'docs/kg-gnn-v3-hillclimb.md'))
        self.assertEqual(sorted(os.listdir(self.out)), [gc.MODEL_NAME, gc.RESULT_NAME])
        saved = torch.load(self.out / gc.MODEL_NAME, map_location='cpu', weights_only=True)
        self.assertEqual(float(saved['parameters']['product_embeddings'].abs().sum()), 0.0)

    def test_mismatched_approvals_are_refused(self):
        sha = load_bundle(self.bundle)[1]
        for change in ({'plan_sha256': '0' * 64}, {'plan_sha256': fixes.plan_sha256(self.sha)}, {'batch': 2},
                       {'cap_gpu_seconds': 43199}, {'cap_gpu_seconds': v3.BATCHES[1][1]},
                       {'graph_manifest_sha256': '0' * 64}, {'graph_dataset_ref': gc.FACTS_DATASET},
                       {'schema_version': fixes.SCHEMA_APPROVAL}, {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                hc.approve(self.approval(**change), self.manifest, sha)
        hc.approve(self.approval(), self.manifest, sha)
        spec = self.manifest['spec']
        for change in ({'timeout_seconds': gc.BOOKING}, {'max_total_gpu_seconds': 18270},
                       {'spec': {**spec, 'seed': 7}}, {'spec': {**spec, 'design': 'three_layers'}},
                       {'spec': {**spec, 'design': 'no_matrices'}}, {'extra_dataset_refs': []},
                       {'purpose': fixes.PURPOSE}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                hc.approve(self.approval(), {**self.manifest, **change}, sha)

    def test_launch_collects_the_run_and_its_model(self):
        d = self.case / 'kcli'
        d.mkdir()
        gpu = self.case / 'gpu'
        as_gpu(self.out, gpu)
        shutil.copyfile(self.out / gc.MODEL_NAME, gpu / gc.MODEL_NAME)
        (self.case / 'out.log').write_text('hill-climb run\n')
        slug = self.manifest['kernel_ref'].split('/')[1]
        outputs = {**{n: str(gpu / n) for n in os.listdir(gpu)}, f'{slug}.log': str(self.case / 'out.log')}
        fake = FakeCli(d, push_stdout=pushed(1, self.manifest['kernel_ref']),
                       statuses=['KernelWorkerStatus.RUNNING', 'KernelWorkerStatus.COMPLETE'], outputs=outputs)
        approval = self.case / 'approval.json'
        approval.write_text(json.dumps(self.approval()))
        reports = self.case / 'reports'
        datasets, _ = self.datasets()
        with patch.dict(os.environ, {'FAKE_KAGGLE': str(fake.scenario_path)}):
            record = hc.launch(self.bundle, approval, fake.transport(), datasets, reports=reports)
        self.assertEqual((record['result_status'], record['spec']['design']), ('run_complete', 'no_product_ids'))
        self.assertEqual(sorted(os.listdir(reports / 'run-1')),
                         [gc.MODEL_NAME, 'kernel-log.txt', 'record.json', gc.RESULT_NAME])
        self.assertEqual(training_ledger(reports), record['actual_gpu_seconds'])

    def test_adapter_loads_no_retired_v2_module(self):
        retired = json.loads((ROOT / 'configs/retire-v2-amendment.json').read_text())['retired_modules']
        code = ('import json, sys; sys.path.insert(0, "tests"); '
                'import multiautoresearch.adapters.amazon4u_kg_gnn_v3_hillclimb; print(json.dumps(sorted(sys.modules)))')
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(sorted(set(json.loads(out.stdout)) & set(retired)), [])
