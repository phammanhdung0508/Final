"""Per-epoch learning diagnostics (scripts/epoch_diagnostics.py) and their place in the runner."""

import io
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from scripts import graph_check_run
from scripts.epoch_diagnostics import EpochDiagnostics
from scripts.gpu_ready_parity import synthetic
from scripts.vectorized_models import LOSSES
from tests.test_graph_variants import CPU, trainer
from tests.test_round4_softmax_loss import lightgcn

KEYS = {'auc_train', 'auc_validation', 'top10_mean_log_buyers', 'user_norm', 'product_norm',
        'product_effective_rank', 'product_length_buyers_spearman'}
RANKING_KEYS = {'CatalogCoverage@5', 'CatalogCoverage@20', 'MRR@20', 'NDCG@10_by_target_buyers',
                'NDCG@10_by_user_purchases'}


def run(seed=6, with_diagnostics=True):
    context, _, _, targets = synthetic(seed, condition='all_ratings')
    data = SimpleNamespace(validation_targets=lambda: targets, context=lambda condition: context)
    patches = [mock.patch.object(graph_check_run, 'ProfilingData', return_value=data),
               mock.patch.object(graph_check_run, 'campaign_rng',
                                 side_effect=lambda s, *_: trainer(lightgcn(seed, LOSSES['bpr'])[0], targets, s).rng),
               mock.patch.object(graph_check_run, 'BATCH_SIZE', {graph_check_run.HETERO: 8,
                                                                 graph_check_run.LIGHTGCN: 8})]
    if not with_diagnostics:
        patches.append(mock.patch.object(graph_check_run, 'EpochDiagnostics', return_value=None))
    for p in patches:
        p.start()
    try:
        return graph_check_run.run('unused', 'sha', CPU, graph='no_metadata', condition='all_ratings',
                                   learning_rate=0.001, seed=seed, runner_seconds=120,
                                   design=graph_check_run.LIGHTGCN_DESIGN, loss='softmax_dot', stream=io.StringIO())
    finally:
        for p in reversed(patches):
            p.stop()


class Runner(unittest.TestCase):
    def test_every_epoch_records_diagnostics_and_training_is_unchanged(self):
        with_d, without = run(), run(with_diagnostics=False)
        self.assertGreater(with_d['epochs_run'], 1)
        for a, b in zip(with_d['epochs'], without['epochs'], strict=True):
            self.assertEqual(set(a['diagnostics']), KEYS | RANKING_KEYS)
            self.assertIn('mean_ranking_loss', a)
            self.assertAlmostEqual(a['mean_ranking_loss'] + a['mean_reg_loss'], a['mean_total_loss'], places=5)
            for k in ('auc_train', 'auc_validation'):
                self.assertTrue(0.0 <= a['diagnostics'][k] <= 1.0)
            self.assertEqual({k: v for k, v in a.items() if k not in ('diagnostics', 'seconds')},
                             {k: v for k, v in b.items() if k != 'seconds'})
        self.assertNotIn('diagnostics', without['epochs'][0])
        checks = with_d['end_of_run_checks']
        self.assertEqual(checks['epoch'], with_d['selected_epoch'])
        self.assertEqual(set(checks) - {'epoch'}, {'product_length_off'})
        self.assertNotIn('end_of_run_checks', without)


class Measure(unittest.TestCase):
    def setUp(self):
        users, products = ['u0', 'u1', 'u2', 'u3'], [f'p{i}' for i in range(8)]
        history = {'u0': {'p0'}, 'u1': {'p1'}, 'u2': {'p2'}, 'u3': {'p3'}}
        self.context = SimpleNamespace(all_rated_history=history)
        self.targets = [('u0', 'p4', 5), ('u1', 'p5', 5), ('u2', 'p6', 5), ('u3', 'p7', 5)]
        self.users, self.products = users, products

    def test_vectors_that_point_each_user_at_their_products_score_auc_one(self):
        d = EpochDiagnostics(self.context, self.targets, self.users, self.products)
        u = torch.eye(4, 8) * 10
        p = torch.zeros(8, 8)
        for i in range(4):
            p[i, i] = p[i + 4, i] = 1.0
        out = d.measure(u, p)
        self.assertEqual((out['auc_train'], out['auc_validation']), (1.0, 1.0))
        self.assertEqual(set(out), KEYS)

    def test_probes_guess_labels_the_vectors_separate(self):
        products = [f'p{i}' for i in range(200)]
        brands = {p: 'a' if i % 2 else 'b' for i, p in enumerate(products)}
        d = EpochDiagnostics(SimpleNamespace(all_rated_history={'u0': {'p0'}}), [('u0', 'p1', 5)], ['u0'],
                             products, brands=brands)
        vectors = torch.tensor([[1.0, 0.0] if i % 2 else [0.0, 1.0] for i in range(200)])
        out = d.measure(torch.ones(1, 2), vectors)
        self.assertEqual(out['brand_probe']['accuracy'], 1.0)
        self.assertEqual(out['brand_probe']['macro_f1'], 1.0)
        self.assertNotIn('category_probe', out)


class Ranking(unittest.TestCase):
    def test_coverage_mrr_and_groups_from_a_report(self):
        products = [f'p{i}' for i in range(30)]
        history = {'u0': {'p0', 'p1', 'p2'}, 'u1': {'p0'}, 'u2': {'p0', 'p1'}}
        targets = [('u0', 'p0', 5), ('u1', 'p3', 5), ('u2', 'p9', 5)]
        d = EpochDiagnostics(SimpleNamespace(all_rated_history=history), targets, ['u0', 'u1', 'u2'], products)
        top = [f'p{i}' for i in range(20)]
        rows = [{'user_id': 'u0', 'top_20': top, 'metrics': {'NDCG@10': 1.0}},
                {'user_id': 'u1', 'top_20': top[1:] + ['p25'], 'metrics': {'NDCG@10': 0.5}},
                {'user_id': 'u2', 'top_20': [f'p{i}' for i in range(10, 30)], 'metrics': {'NDCG@10': 0.0}}]
        out = d.ranking({'per_user_results': rows, 'audit': {'warm_pool_size': 30}})
        self.assertEqual(out['CatalogCoverage@5'], 11 / 30)
        self.assertEqual(out['CatalogCoverage@20'], 1.0)
        self.assertAlmostEqual(out['MRR@20'], (1 + 1 / 3 + 0) / 3)
        # p0 has 3 buyers; p3 and p9 have none.
        self.assertEqual(out['NDCG@10_by_target_buyers'],
                         {'0': {'users': 2, 'NDCG@10': 0.25}, '1-4': {'users': 1, 'NDCG@10': 1.0}})
        self.assertEqual(out['NDCG@10_by_user_purchases'],
                         {'1-2': {'users': 2, 'NDCG@10': 0.25}, '3-5': {'users': 1, 'NDCG@10': 1.0}})

    def test_length_spearman_and_fact_lengths(self):
        products = [f'p{i}' for i in range(4)]
        history = {'u0': {'p3', 'p2', 'p1'}, 'u1': {'p3', 'p2'}, 'u2': {'p3'}}
        d = EpochDiagnostics(SimpleNamespace(all_rated_history=history), [('u0', 'p0', 5)], ['u0', 'u1', 'u2'],
                             products)
        vectors = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
        out = d.measure(torch.ones(3, 2), vectors, {'Brand': torch.tensor([[3.0, 4.0]]), 'Series': torch.zeros(0, 2)})
        self.assertAlmostEqual(out['product_length_buyers_spearman'], 1.0)
        self.assertEqual(out['fact_lengths'], {'Brand': 5.0})


class MacroF1(unittest.TestCase):
    def test_matches_the_hand_computed_value_and_weights_rare_classes_equally(self):
        from scripts.epoch_diagnostics import macro_f1
        truth = torch.tensor([0, 0, 0, 0, 1, 2])
        predicted = torch.tensor([0, 0, 0, 0, 0, 2])
        # class 0: P 4/5, R 1, F1 8/9; class 1: F1 0; class 2: F1 1.
        self.assertAlmostEqual(macro_f1(truth, predicted, 3), (8 / 9 + 0 + 1) / 3)
        self.assertAlmostEqual(macro_f1(truth, torch.zeros(6, dtype=torch.long), 3), (2 * 4 / 10) / 3)


if __name__ == '__main__':
    unittest.main()
