"""Round 10 (docs/kg-gnn-v3-redesign.md, idea C's borrowed part): a per-link-type neighbour cap in training."""

import unittest
from dataclasses import replace

import torch

from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, ROUND3_DESIGNS, ROUND10_DESIGNS, Design, SchemaHeteroGNN, \
    capped_links
from tests.test_graph_variants import CPU
from tests.test_round3_buyers_weight import epochs
from tests.test_time_variant import facts_graph

CAP = ROUND10_DESIGNS['neighbour_cap']
PLAIN = ROUND3_DESIGNS['buyers_full_weight']


class Registry(unittest.TestCase):
    def test_one_switch_off_buyers_full_weight(self):
        self.assertEqual(CAP, replace(PLAIN, neighbour_cap=20))
        self.assertLessEqual(ROUND10_DESIGNS.items(), ALL_DESIGNS.items())

    def test_refused_when_not_a_positive_integer_or_with_another_switch(self):
        for kw in ({'matrices': False, 'neighbour_cap': 5},
                   {'matrices': False, 'buyers_full_weight': True, 'neighbour_cap': 0},
                   {'matrices': False, 'buyers_full_weight': True, 'neighbour_cap': 2.0},
                   {'matrices': False, 'buyers_full_weight': True, 'neighbour_cap': 5, 'fact_dropout': 0.3}):
            with self.subTest(kw), self.assertRaises(ValueError):
                Design(**kw)


class Sampling(unittest.TestCase):
    def test_keeps_at_most_cap_per_destination_and_only_real_links(self):
        gen = torch.Generator().manual_seed(0)
        dst = torch.tensor([0] * 10 + [1] * 2 + [3] * 5)
        src = torch.arange(len(dst))
        s, d = capped_links(src, dst, 4, 3, gen)
        self.assertEqual(torch.bincount(d, minlength=4).tolist(), [3, 2, 0, 3])
        self.assertTrue(torch.equal(dst[s], d))
        self.assertEqual(len(set(s.tolist())), len(s))

    def test_draws_differ_between_steps(self):
        gen = torch.Generator().manual_seed(0)
        dst = torch.zeros(50, dtype=torch.long)
        src = torch.arange(50)
        a, _ = capped_links(src, dst, 1, 5, gen)
        b, _ = capped_links(src, dst, 1, 5, gen)
        self.assertNotEqual(a.tolist(), b.tolist())


class Model(unittest.TestCase):
    def test_evaluation_uses_every_neighbour(self):
        graph, _ = facts_graph(4)
        a, b = SchemaHeteroGNN(graph, 4, CPU, replace(CAP, neighbour_cap=1)), SchemaHeteroGNN(graph, 4, CPU, PLAIN)
        with torch.no_grad():
            x, y = a.representations(), b.representations()
        self.assertTrue(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]))

    def test_a_large_cap_trains_exactly_as_the_plain_design(self):
        _, _, _, targets = synthetic(4, condition='all_ratings')
        graph, _ = facts_graph(4)
        la, _ = epochs(replace(CAP, neighbour_cap=10 ** 6), graph, targets, 4)
        lb, _ = epochs(PLAIN, graph, targets, 4)
        self.assertEqual(la, lb)

    def test_a_small_cap_changes_training(self):
        _, _, _, targets = synthetic(4, condition='all_ratings')
        graph, _ = facts_graph(4)
        la, _ = epochs(replace(CAP, neighbour_cap=1), graph, targets, 4)
        lb, _ = epochs(PLAIN, graph, targets, 4)
        self.assertNotEqual(la, lb)


if __name__ == '__main__':
    unittest.main()
