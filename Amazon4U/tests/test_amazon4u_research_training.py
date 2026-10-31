"""KG + GNN research training on Kaggle: plan, final-run rule, saved models and collection.

The kernel of run 1 (kg_v2_c tuning) and run 10 (no_metadata tuning) runs on CPU over the
shared synthetic dataset. Launch tests relabel those outputs as a cuda:0 run.
"""

import copy
import json
import os
import runpy
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_research_training as rt
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_profile import load_bundle
from scripts import graph_check_run
from scripts.gpu_runtime import EXPECTED_DETERMINISM
from test_amazon4u_gpu import FakeCli, pushed
from test_amazon4u_graph_check import fixture_facts
from test_amazon4u_profile import DATASET_REF, ProfileCase, shared


def as_gpu(out, dest):
    dest.mkdir()
    result = json.loads((out / gc.RESULT_NAME).read_text())
    result['environment'].update(device='cuda:0', used_device_count=1, visible_device_count=1)
    result['determinism'] = copy.deepcopy(EXPECTED_DETERMINISM)
    (dest / gc.RESULT_NAME).write_text(json.dumps(result))
    shutil.copyfile(out / gc.MODEL_NAME, dest / gc.MODEL_NAME)
    return result


def collected(reports, run, graph, condition, learning_rate, score, stage='tuning'):
    """A ledger entry for a collected run, as `collect` leaves it."""
    (reports / f'run-{run}').mkdir(parents=True)
    (reports / f'run-{run}.reserved.json').write_text(json.dumps({'booked_gpu_seconds': gc.BOOKING}))
    (reports / f'run-{run}' / 'record.json').write_text(json.dumps({
        'spec': {'graph': graph, 'condition': condition, 'learning_rate': learning_rate, 'stage': stage},
        'best_validation_NDCG@10': score, 'actual_gpu_seconds': 600}))


class ResearchTrainingTests(ProfileCase):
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
        for run in (1, 10):
            bundle, out = tmp / f'bundle-{run}', tmp / f'working-{run}'
            cls.manifests[run] = rt.build_bundle(run, DATASET_REF, cls.sha, cls.facts, cls.facts_sha, bundle,
                                                 reports=tmp / 'no-reports')
            out.mkdir()
            kernel = runpy.run_path(str(bundle / 'kernel.py'))
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
                kernel['main']('cpu', 'none', out, inputs)
            cls.bundles[run], cls.outs[run] = bundle, out

    @classmethod
    def tearDownClass(cls):
        cls._t.cleanup()

    def approval(self, **changes):
        m = self.manifests[1]
        path = self.case / 'approval.json'
        path.write_text(json.dumps({
            'schema_version': rt.SCHEMA_APPROVAL, 'plan_sha256': m['plan_sha256'],
            'source_bundle_sha256': m['source_bundle_sha256'], 'dataset_ref': DATASET_REF,
            'dataset_manifest_sha256': self.sha, 'graph_facts_dataset_ref': gc.FACTS_DATASET,
            'graph_facts_manifest_sha256': self.facts_sha, 'cap_gpu_seconds': rt.CAP_GPU_SECONDS,
            'approved_by': 'user', 'approved_on': '2026-10-30', 'statement': 'approval you can start training now',
            **changes}))
        return path

    def kernels(self, run, result_dir):
        slug = self.manifests[run]['kernel_ref'].split('/')[1]
        log = self.case / 'out.log'
        log.write_text('research training\n')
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

    def test_plan_has_12_tuning_and_8_final_runs(self):
        p = rt.plan(self.sha, self.facts_sha)
        tuning = [(s['graph'], s['condition'], s['learning_rate']) for s in p['tuning_runs'].values()]
        self.assertEqual(len(set(tuning)), 12)
        self.assertEqual({s['seed'] for s in p['tuning_runs'].values()}, {42})
        self.assertEqual(sorted(int(r) for r in p['final_runs']), list(range(13, 21)))
        self.assertEqual({(f['graph'], f['condition'], f['seed']) for f in p['final_runs'].values()},
                         {(g, c, s) for g in rt.GRAPHS for c in rt.CONDITIONS for s in (2026, 3407)})
        for run in (0, 21):
            with self.assertRaises(Amazon4UError):
                rt.run_spec(run, self.sha, self.facts_sha, self.case)

    def test_kernels_save_the_selected_model_and_it_rescores_exactly(self):
        for run, graph in ((1, 'kg_v2_c'), (10, 'no_metadata')):
            out = self.outs[run]
            result = json.loads((out / gc.RESULT_NAME).read_text())
            self.assertEqual(sorted(os.listdir(out)), [gc.MODEL_NAME, gc.RESULT_NAME])
            self.assertEqual(result['spec'], self.manifests[run]['spec'])
            self.assertEqual((result['spec']['graph'], result['spec']['stage']), (graph, 'tuning'))
            self.assertEqual(result['model']['epoch'], result['selected_epoch'])
            facts = self.facts if graph == 'kg_v2_c' else None
            metrics = graph_check_run.rescore(shared()['root'] / 'staged', self.sha, result, out / gc.MODEL_NAME,
                                              facts)
            self.assertEqual(metrics, result['selected_validation'])

    def test_rescore_refuses_a_model_that_is_not_the_recorded_one(self):
        result = json.loads((self.outs[1] / gc.RESULT_NAME).read_text())
        with self.assertRaisesRegex(ValueError, 'SHA-256'):
            graph_check_run.rescore(shared()['root'] / 'staged', self.sha, result, self.outs[10] / gc.MODEL_NAME,
                                    self.facts)

    def test_final_runs_wait_for_their_group_and_use_its_best_rate(self):
        reports = self.case / 'reports'
        reports.mkdir()
        final = next(r for r, (g, c, s) in rt.FINAL.items() if (g, c, s) == ('kg_v2_c', 'all_ratings', 2026))
        collected(reports, 1, 'kg_v2_c', 'all_ratings', 0.0005, 0.020)
        collected(reports, 2, 'kg_v2_c', 'all_ratings', 0.001, 0.021)
        with self.assertRaisesRegex(Amazon4UError, 'wait until'):
            rt.run_spec(final, self.sha, self.facts_sha, reports)
        collected(reports, 3, 'kg_v2_c', 'all_ratings', 0.002, 0.021)
        spec = rt.run_spec(final, self.sha, self.facts_sha, reports)
        self.assertEqual((spec['learning_rate'], spec['seed'], spec['stage']), (0.001, 2026, 'final'))
        other = next(r for r, (g, c, s) in rt.FINAL.items() if (g, c) == ('no_metadata', 'all_ratings'))
        with self.assertRaises(Amazon4UError):
            rt.run_spec(other, self.sha, self.facts_sha, reports)

    def test_launch_collects_the_model_and_records_actual_use(self):
        gpu = self.case / 'gpu'
        as_gpu(self.outs[1], gpu)
        reports = self.case / 'reports'
        fake = self.kernels(1, gpu)
        datasets, _ = self.datasets()
        record = rt.launch(self.bundles[1], self.approval(), fake.transport(), datasets, reports=reports)
        self.assertEqual(record['result_status'], 'run_complete')
        self.assertEqual(sorted(os.listdir(reports / 'run-1')),
                         [gc.MODEL_NAME, 'kernel-log.txt', 'record.json', 'result.json'])
        self.assertEqual(record['files'][gc.MODEL_NAME]['sha256'],
                         gc._sha256((reports / 'run-1' / gc.MODEL_NAME).read_bytes()))
        self.assertLess(rt.training_ledger(reports), gc.BOOKING)

    def test_missing_or_swapped_model_is_not_collected(self):
        for name, change in {'missing': lambda d: os.unlink(d / gc.MODEL_NAME),
                             'swapped': lambda d: shutil.copyfile(self.outs[10] / gc.MODEL_NAME,
                                                                  d / gc.MODEL_NAME)}.items():
            with self.subTest(name):
                gpu = self.case / f'gpu-{name}'
                as_gpu(self.outs[1], gpu)
                change(gpu)
                with self.assertRaises(Amazon4UError):
                    gc.collect(gpu, self.case / f'dest-{name}', manifest=self.manifests[1], record_fields={},
                               log={'logs': ''})
                self.assertFalse((self.case / f'dest-{name}').exists())

    def test_mismatched_approvals_are_refused(self):
        approve, m, sha = rt.approver(self.case), self.manifests[1], load_bundle(self.bundles[1])[1]
        for change in ({'schema_version': gc.SCHEMA_APPROVAL}, {'plan_sha256': '0' * 64},
                       {'source_bundle_sha256': '0' * 64}, {'graph_facts_manifest_sha256': '0' * 64},
                       {'cap_gpu_seconds': gc.CAP_GPU_SECONDS}, {'approved_by': 'agent'}, {'statement': ' '}):
            with self.subTest(change), self.assertRaises(Amazon4UError):
                approve(json.loads(self.approval(**change).read_text()), m, sha)
        approve(json.loads(self.approval().read_text()), m, sha)
        with self.assertRaisesRegex(Amazon4UError, 'not a research training bundle'):
            approve(json.loads(self.approval().read_text()), {**m, 'purpose': 'kg_gnn_graph_check_v1'}, sha)
