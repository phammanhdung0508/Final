"""Round 11 (docs/kg-gnn-v3-redesign.md): ideas A2, B and C combined, at the user's request."""

import unittest
from dataclasses import replace

import torch

from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, PARAMETER_NAMES, ROUND8_DESIGNS, ROUND11_DESIGNS, SchemaHeteroGNN
from scripts.vectorized_models import LOSSES
from tests.test_graph_variants import CPU
from tests.test_round3_buyers_weight import epochs
from tests.test_time_variant import facts_graph

COMBINED = ROUND11_DESIGNS['combined']
ATTENTION = ROUND8_DESIGNS['link_attention']


class Registry(unittest.TestCase):
    def test_is_attention_plus_user_facts_plus_the_cap(self):
        self.assertEqual(COMBINED, replace(ATTENTION, user_facts=True, neighbour_cap=20))
        self.assertLessEqual(ROUND11_DESIGNS.items(), ALL_DESIGNS.items())


class Parts(unittest.TestCase):
    def setUp(self):
        self.graph, _ = facts_graph(4)

    def test_without_user_facts_scoring_equals_attention_alone(self):
        a = SchemaHeteroGNN(self.graph, 4, CPU, replace(COMBINED, user_facts=False))
        b = SchemaHeteroGNN(self.graph, 4, CPU, ATTENTION)
        with torch.no_grad():
            x, y = a.representations(), b.representations()
        self.assertTrue(torch.equal(x[0], y[0]) and torch.equal(x[1], y[1]))

    def test_user_facts_join_the_users_fact_mix(self):
        model = SchemaHeteroGNN(self.graph, 4, CPU, COMBINED)
        summary = model.attention_summary()
        names = set(summary['layer_0']['User']['all']['mean_weight'])
        self.assertTrue(names and all(n.startswith('user_') for n in names), names)
        with torch.no_grad():
            x = model.representations()[0]
            y = SchemaHeteroGNN(self.graph, 4, CPU, replace(COMBINED, user_facts=False)).representations()[0]
        self.assertFalse(torch.allclose(x, y))

    def test_a_user_with_every_purchase_masked_gets_no_fact_message(self):
        model = SchemaHeteroGNN(self.graph, 4, CPU, replace(COMBINED, layers=1))
        plain = SchemaHeteroGNN(self.graph, 4, CPU, replace(COMBINED, layers=1, user_facts=False))
        users, products = model.edges['rated']
        keys = torch.unique(users[users == 0] * model.n_products + products[users == 0])
        with torch.no_grad():
            a, b = model.forward(keys), plain.forward(keys)
        self.assertTrue(torch.equal(a['User'][0], b['User'][0]))
        h = getattr(model, PARAMETER_NAMES['User']).detach()
        self.assertTrue(torch.equal(a['User'][0], h[0]))


class Training(unittest.TestCase):
    def test_trains_finite_and_differs_from_attention_alone(self):
        _, _, _, targets = synthetic(4, condition='all_ratings')
        graph, _ = facts_graph(4)
        la, _ = epochs(COMBINED, graph, targets, 4)
        lb, _ = epochs(ATTENTION, graph, targets, 4)
        self.assertTrue(all(torch.isfinite(torch.tensor(x)).all() for x in la))
        self.assertNotEqual(la, lb)

    def test_softmax_loss_scores(self):
        graph, _ = facts_graph(4)
        model = SchemaHeteroGNN(graph, 4, CPU, COMBINED, loss=LOSSES['softmax_dot'])
        self.assertTrue(torch.isfinite(model.representations()[0]).all())


if __name__ == '__main__':
    unittest.main()
