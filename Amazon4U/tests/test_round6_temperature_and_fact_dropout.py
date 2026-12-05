"""Round 6 of the KG + GNN hill-climb (docs/kg-gnn-v3-hillclimb.md): sharper softmax
temperatures, and `fact_dropout`, which hides a random share of fact links at each training step."""

import unittest
from dataclasses import replace
from unittest import mock

import torch

from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, NO_METADATA, PURCHASE_RELATIONS, ROUND3_DESIGNS, ROUND6_DESIGNS, \
    Design, SchemaHeteroGNN, build_variant_graph
from scripts.vectorized_models import LOSSES, RankingLoss
from tests.test_graph_variants import CPU
from tests.test_round3_buyers_weight import epochs
from tests.test_time_variant import facts_graph

BUYERS = ROUND3_DESIGNS['buyers_full_weight']
DROPOUT = ROUND6_DESIGNS['fact_dropout']


class Temperatures(unittest.TestCase):
    def test_two_sharper_dot_product_temperatures(self):
        self.assertEqual(LOSSES['softmax_dot_t0.5'], RankingLoss('softmax', temperature=0.5))
        self.assertEqual(LOSSES['softmax_dot_t0.2'], RankingLoss('softmax', temperature=0.2))


class Registry(unittest.TestCase):
    def test_one_switch_off_buyers_full_weight(self):
        self.assertEqual(ROUND6_DESIGNS, {'fact_dropout': replace(BUYERS, fact_dropout=0.3)})
        self.assertLessEqual(ROUND6_DESIGNS.items(), ALL_DESIGNS.items())

    def test_refused_off_the_base_or_with_a_bad_share(self):
        for kw in ({'matrices': False, 'fact_dropout': 0.3},
                   {'matrices': False, 'buyers_full_weight': True, 'fact_dropout': 1.0},
                   {'matrices': False, 'buyers_full_weight': True, 'fact_dropout': 0.3, 'fact_shrinkage': 50.0}):
            with self.subTest(kw), self.assertRaises(ValueError):
                Design(**kw)


class NoFactsGraph(unittest.TestCase):
    def test_equals_buyers_full_weight_in_training(self):
        seed = 5
        context, _, _, targets = synthetic(seed, condition='all_ratings')
        graph = build_variant_graph(NO_METADATA, context)
        la, pa = epochs(BUYERS, graph, targets, seed)
        lb, pb = epochs(DROPOUT, graph, targets, seed)
        self.assertEqual(la, lb)
        for name in pa:
            self.assertTrue(torch.equal(pa[name], pb[name]), name)


class FactsGraph(unittest.TestCase):
    def setUp(self):
        self.graph, _ = facts_graph(3)

    def test_evaluation_sees_every_link_and_matches_buyers_full_weight(self):
        with torch.no_grad():
            a = SchemaHeteroGNN(self.graph, 3, CPU, BUYERS).forward()
            b = SchemaHeteroGNN(self.graph, 3, CPU, DROPOUT).forward()
        for t in a:
            self.assertTrue(torch.equal(a[t], b[t]), t)

    def test_each_step_hides_about_the_share_of_fact_links_only_and_draws_anew(self):
        model = SchemaHeteroGNN(self.graph, 3, CPU, replace(DROPOUT, fact_dropout=0.5))
        seen = []
        original = model.forward

        def spy(*args, fact_keep=None, **kw):
            seen.append(fact_keep)
            return original(*args, fact_keep=fact_keep, **kw)
        users, positives = model.edges['rated'][0][:2], model.edges['rated'][1][:2]
        negatives = torch.tensor([0, 1])
        with mock.patch.object(model, 'forward', side_effect=spy):
            for _ in range(2):
                model.compute_batch_loss(users, positives, negatives)
        fact_rels = {r for r, (src, _) in model.edges.items() if r not in PURCHASE_RELATIONS}
        self.assertEqual(set(seen[0]), fact_rels)
        kept = torch.cat([seen[0][r] for r in sorted(fact_rels)]).float()
        self.assertGreater(len(kept), 20)
        self.assertTrue(0.2 < float(kept.mean()) < 0.8)
        self.assertFalse(all(torch.equal(seen[0][r], seen[1][r]) for r in fact_rels))

    def test_training_differs_from_buyers_full_weight(self):
        _, _, _, targets = synthetic(3, condition='all_ratings')
        la, _ = epochs(BUYERS, self.graph, targets, 3)
        lb, _ = epochs(DROPOUT, self.graph, targets, 3)
        self.assertNotEqual(la, lb)


if __name__ == '__main__':
    unittest.main()
