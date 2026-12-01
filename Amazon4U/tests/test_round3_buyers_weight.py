"""Round 3 of the KG + GNN hill-climb (docs/kg-gnn-v3-hillclimb.md): `buyers_full_weight`.

The buyers' message enters a product's update at weight 1, and the fact relations' messages
are averaged as one added group, so facts add to purchase evidence instead of sharing its
weight. On a graph with no facts the design is `no_matrices` exactly.
"""

import unittest
from dataclasses import replace

import torch

from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, DESIGNS, NO_METADATA, PARAMETER_NAMES, PURCHASE_RELATIONS, ROUND3_DESIGNS, Design, \
    SchemaHeteroGNN, build_variant_graph
from tests.test_graph_variants import CPU, trainer
from tests.test_time_variant import facts_graph

NO_MATRICES = DESIGNS['no_matrices']
BUYERS = ROUND3_DESIGNS['buyers_full_weight']


def epochs(design, graph, targets, seed, n=2):
    t = trainer(SchemaHeteroGNN(graph, seed, CPU, design), targets, seed)
    losses = [[s['total_loss'] for s in t.train_epoch()['losses']] for _ in range(n)]
    return losses, t._parameters()


class Registry(unittest.TestCase):
    def test_one_switch_off_no_matrices(self):
        self.assertEqual(ROUND3_DESIGNS, {'buyers_full_weight': replace(NO_MATRICES, buyers_full_weight=True)})
        self.assertLessEqual(ROUND3_DESIGNS.items(), ALL_DESIGNS.items())
        self.assertFalse(Design().buyers_full_weight)

    def test_refused_outside_the_plain_no_matrices_design(self):
        for kw in ({'matrices': True}, {'matrices': False, 'attention': True},
                   {'matrices': False, 'scoring': 'item_softmax'}):
            with self.subTest(kw), self.assertRaises(ValueError):
                Design(buyers_full_weight=True, **kw)


class NoFactsGraph(unittest.TestCase):
    def test_equals_no_matrices_in_outputs_training_and_parameters(self):
        seed = 5
        context, _, _, targets = synthetic(seed, condition='all_ratings')
        graph = build_variant_graph(NO_METADATA, context)
        with torch.no_grad():
            a = SchemaHeteroGNN(graph, seed, CPU, NO_MATRICES).forward()
            b = SchemaHeteroGNN(graph, seed, CPU, BUYERS).forward()
        for t in a:
            self.assertTrue(torch.equal(a[t], b[t]), t)
        la, pa = epochs(NO_MATRICES, graph, targets, seed)
        lb, pb = epochs(BUYERS, graph, targets, seed)
        self.assertEqual(la, lb)
        for name in pa:
            self.assertTrue(torch.equal(pa[name], pb[name]), name)


class FactsGraph(unittest.TestCase):
    def test_product_update_is_self_plus_buyers_plus_mean_of_fact_relations(self):
        graph, _ = facts_graph(3)
        model = SchemaHeteroGNN(graph, 3, CPU, replace(BUYERS, layers=1))
        with torch.no_grad():
            out = model.forward()['Product']
            h = {t: getattr(model, PARAMETER_NAMES[t]).detach() for t in model.node_types}
        n = model.counts['Product']
        buyers = torch.zeros(n, h['Product'].shape[1])
        facts = torch.zeros_like(buyers)
        n_facts = torch.zeros(n, 1)
        for rel in model.incoming['Product']:
            src, dst = model.edges[rel]
            if len(dst) == 0:
                continue
            total = torch.zeros_like(buyers).index_add(0, dst, h[model.relation_types[rel][0]].index_select(0, src))
            count = torch.bincount(dst, minlength=n).unsqueeze(1).float()
            mean = total / count.clamp(min=1.0)
            if rel in PURCHASE_RELATIONS:
                buyers += mean
            else:
                facts += mean
                n_facts += (count > 0).float()
        self.assertTrue((n_facts > 1).any(), 'fixture has products with several fact relations')
        want = h['Product'] + buyers + facts / n_facts.clamp(min=1.0)
        torch.testing.assert_close(out, want)

    def test_changes_the_model_on_a_graph_with_facts(self):
        graph, _ = facts_graph(3)
        with torch.no_grad():
            a = SchemaHeteroGNN(graph, 3, CPU, NO_MATRICES).forward()['Product']
            b = SchemaHeteroGNN(graph, 3, CPU, BUYERS).forward()['Product']
        self.assertFalse(torch.allclose(a, b))


if __name__ == '__main__':
    unittest.main()
