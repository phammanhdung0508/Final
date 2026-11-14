import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts import time_signal as ts
from scripts import time_signal_check as check
from scripts.recommendation_evaluation import TrainingContext
from scripts.vectorized_evaluation import evaluate_validation

from tests.test_time_signal import ITEMS, TRAIN

TARGETS = [('u1', 'd', 5.0), ('u2', 'b', 5.0), ('u3', 'a', 5.0)]
USERS = ('u1', 'u2', 'u3')


def fake_model():
    g = torch.Generator().manual_seed(7)
    tables = (torch.randn(3, 2, generator=g), torch.randn(4, 2, generator=g))
    graph = SimpleNamespace(users=list(USERS), products=list(ITEMS))
    return SimpleNamespace(graph=graph, representations=lambda: tables), tables


class PartBTests(unittest.TestCase):
    def setUp(self):
        self.ctx = TrainingContext([(u, p, r) for u, p, r, _ in TRAIN])
        self.p = ts.purchases(TRAIN, self.ctx.sorted_warm_items)
        self.recent = ts.counter_scorer(self.p, ts.cooccurrence(self.p), check.halving)
        self.model, (users, items) = fake_model()
        self.recorded = evaluate_validation(self.ctx, USERS, ITEMS, users, items, TARGETS)['overall_metrics']

    def test_control_is_scored_on_the_settings_path_and_reproduces_the_record(self):
        out = check.part_b(self.model, self.p, self.ctx, TARGETS, self.recent, self.recorded)
        self.assertEqual(out['unchanged'][0], self.recorded)
        self.assertEqual(set(out), {'unchanged', '1g recency-weighted profile', '1h model + 0.1 x 1a counter',
                                    '1h model + 0.3 x 1a counter', '1h model + 0.5 x 1a counter'})

    def test_a_control_that_differs_from_the_record_stops_the_run(self):
        wrong = dict(self.recorded, **{'NDCG@10': self.recorded['NDCG@10'] + 0.1})
        with self.assertRaisesRegex(RuntimeError, 'does not reproduce'):
            check.part_b(self.model, self.p, self.ctx, TARGETS, self.recent, wrong)


SHA = check.SHA


def run(stage, lr, seed, ndcg, sha=SHA):
    return {'spec': {'stage': stage, 'learning_rate': lr, 'seed': seed, 'dataset_manifest_sha256': sha},
            'ndcg': ndcg}


class PickedRunsTests(unittest.TestCase):
    def ndcg(self, result):
        return result['ndcg']

    def test_picks_the_best_tuning_rate_then_its_final_runs(self):
        results = {'run-1': run('tuning', 0.0005, 42, 0.030), 'run-2': run('tuning', 0.001, 42, 0.031),
                   'run-3': run('tuning', 0.002, 42, 0.029), 'run-14': run('final', 0.001, 3407, 0.03),
                   'run-13': run('final', 0.001, 2026, 0.03)}
        self.assertEqual(check.picked_runs(results, self.ndcg), ['run-2', 'run-13', 'run-14'])

    def test_finals_at_a_rate_that_did_not_win_tuning_are_refused(self):
        results = {'run-1': run('tuning', 0.0005, 42, 0.030), 'run-2': run('tuning', 0.001, 42, 0.031),
                   'run-13': run('final', 0.0005, 2026, 0.03), 'run-14': run('final', 0.0005, 3407, 0.03)}
        with self.assertRaisesRegex(ValueError, 'best tuning'):
            check.picked_runs(results, self.ndcg)

    def test_other_dataset_or_repeated_seed_is_refused(self):
        base = {'run-1': run('tuning', 0.001, 42, 0.031), 'run-13': run('final', 0.001, 2026, 0.03)}
        with self.assertRaisesRegex(ValueError, 'manifest'):
            check.picked_runs(dict(base, **{'run-14': run('final', 0.001, 3407, 0.03, sha='x')}), self.ndcg)
        with self.assertRaisesRegex(ValueError, 'seeds'):
            check.picked_runs(dict(base, **{'run-14': run('final', 0.001, 2026, 0.03)}), self.ndcg)


class ContrastTests(unittest.TestCase):
    def setUp(self):
        users = [f'u{i}' for i in range(40)]
        self.a1 = '1a recent by position, rate 0.5'
        self.ndcg = {self.a1: {u: 0.5 for u in users},
                     '1b recent by position, rate 0.7': {u: 0.3 for u in users},
                     '1c recent by days, half-life 30': {u: 0.4 for u in users},
                     'LightGCN: unchanged': {u: 0.1 for u in users},
                     'LightGCN: 1g recency-weighted profile': {u: 0.2 for u in users}}
        self.part_a = {n: {'NDCG@10': next(iter(v.values()))} for n, v in self.ndcg.items() if n.startswith('1')}
        self.part_b = {'LightGCN': {'settings': {'unchanged': None, '1g recency-weighted profile': None}}}

    def test_reference_is_compared_with_the_best_other_counter(self):
        out = check.contrasts(self.ndcg, self.part_a, self.part_b)
        self.assertIn(f'1c recent by days, half-life 30 - {self.a1}', out)
        self.assertIn(f'{self.a1} - LightGCN', out)
        self.assertNotIn(f'{self.a1} - {self.a1}', out)

    def test_each_model_setting_is_compared_with_the_unchanged_model_and_flagged(self):
        out = check.contrasts(self.ndcg, self.part_a, self.part_b)
        c = out['LightGCN: 1g recency-weighted profile - unchanged']
        self.assertAlmostEqual(c['mean_difference'], 0.1)
        self.assertTrue(c['clear'])
        self.assertFalse(out[f'1c recent by days, half-life 30 - {self.a1}']['clear'])


class SavedPartTests(unittest.TestCase):
    def test_a_finished_part_is_read_back_instead_of_recomputed(self):
        calls = []

        def compute():
            calls.append(1)
            return {'unchanged': [{'NDCG@10': 0.1}, {'u1': 0.25}]}
        with tempfile.TemporaryDirectory() as d:
            first = check.saved_part(Path(d), 'LightGCN: training-mi-v1/run-2', compute)
            second = check.saved_part(Path(d), 'LightGCN: training-mi-v1/run-2', compute)
        self.assertEqual(calls, [1])
        self.assertEqual(second, first)

    def test_different_parts_do_not_share_a_file(self):
        with tempfile.TemporaryDirectory() as d:
            check.saved_part(Path(d), 'LightGCN: training-mi-v1/run-2', lambda: 1)
            self.assertEqual(check.saved_part(Path(d), 'LightGCN: training-mi-v1/run-13', lambda: 2), 2)


if __name__ == '__main__':
    unittest.main()
