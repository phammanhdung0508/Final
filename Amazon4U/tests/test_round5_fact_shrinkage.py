"""Round 5 of the KG + GNN hill-climb (docs/kg-gnn-v3-hillclimb.md): `fact_shrinkage`.

A product's fact messages are scaled by k / (k + buyers). Without facts the design is
`buyers_full_weight` exactly.
"""

import unittest
from dataclasses import replace

import torch

from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, NO_METADATA, PARAMETER_NAMES, PURCHASE_RELATIONS, ROUND3_DESIGNS, \
    ROUND5_DESIGNS, Design, SchemaHeteroGNN, build_variant_graph
from tests.test_graph_variants import CPU
from tests.test_round3_buyers_weight import epochs
from tests.test_time_variant import facts_graph

BUYERS = ROUND3_DESIGNS['buyers_full_weight']
SHRINK = ROUND5_DESIGNS['fact_shrinkage']


class Registry(unittest.TestCase):
    def test_one_switch_off_buyers_full_weight(self):
        self.assertEqual(ROUND5_DESIGNS, {'fact_shrinkage': replace(BUYERS, fact_shrinkage=50.0)})
        self.assertLessEqual(ROUND5_DESIGNS.items(), ALL_DESIGNS.items())

    def test_refused_without_buyers_full_weight_or_a_positive_k(self):
        for kw in ({'matrices': False, 'fact_shrinkage': 50.0},
                   {'matrices': False, 'buyers_full_weight': True, 'fact_shrinkage': 0.0}):
            with self.subTest(kw), self.assertRaises(ValueError):
                Design(**kw)


class NoFactsGraph(unittest.TestCase):
    def test_equals_buyers_full_weight_in_outputs_and_training(self):
        seed = 5
        context, _, _, targets = synthetic(seed, condition='all_ratings')
        graph = build_variant_graph(NO_METADATA, context)
        la, pa = epochs(BUYERS, graph, targets, seed)
        lb, pb = epochs(SHRINK, graph, targets, seed)
        self.assertEqual(la, lb)
        for name in pa:
            self.assertTrue(torch.equal(pa[name], pb[name]), name)


class FactsGraph(unittest.TestCase):
    def test_product_facts_scaled_by_k_over_k_plus_buyers(self):
        graph, _ = facts_graph(3)
        k = 2.0
        model = SchemaHeteroGNN(graph, 3, CPU, replace(SHRINK, layers=1, fact_shrinkage=k))
        with torch.no_grad():
            out = model.forward()['Product']
            h = {t: getattr(model, PARAMETER_NAMES[t]).detach() for t in model.node_types}
        n = model.counts['Product']
        buyers_mean = torch.zeros(n, h['Product'].shape[1])
        facts = torch.zeros_like(buyers_mean)
        n_facts = torch.zeros(n, 1)
        n_buyers = torch.zeros(n, 1)
        for rel in model.incoming['Product']:
            src, dst = model.edges[rel]
            count = torch.bincount(dst, minlength=n).unsqueeze(1).float()
            if len(dst) == 0:
                continue
            total = torch.zeros_like(buyers_mean).index_add(0, dst, h[model.relation_types[rel][0]].index_select(0, src))
            mean = total / count.clamp(min=1.0)
            if rel in PURCHASE_RELATIONS:
                buyers_mean += mean
                n_buyers += count
            else:
                facts += mean
                n_facts += (count > 0).float()
        self.assertGreater(int((n_buyers > 0).sum()), 0)
        expected = torch.relu(h['Product'] + buyers_mean + k / (k + n_buyers) * facts / n_facts.clamp(min=1.0)) \
            if model.design.relu and model.design.layers > 1 else \
            h['Product'] + buyers_mean + k / (k + n_buyers) * facts / n_facts.clamp(min=1.0)
        self.assertTrue(torch.allclose(out, expected, atol=1e-6))


if __name__ == '__main__':
    unittest.main()
