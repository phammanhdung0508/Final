"""Round 8 (docs/kg-gnn-v3-redesign.md, idea A2): parameter-free attention over neighbours and fact types."""

import math
import unittest
from dataclasses import replace

import torch

from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, PARAMETER_NAMES, PURCHASE_RELATIONS, ROUND3_DESIGNS, \
    ROUND8_DESIGNS, Design, SchemaHeteroGNN, segment_softmax
from scripts.vectorized_models import LOSSES
from tests.test_graph_variants import CPU
from tests.test_round3_buyers_weight import epochs
from tests.test_time_variant import facts_graph

ATTENTION = ROUND8_DESIGNS['link_attention']


def reference(model, edges):
    """The design, one node and one link at a time."""
    h = {t: getattr(model, PARAMETER_NAMES[t]).detach().clone() for t in model.node_types}
    for layer in range(model.design.layers):
        nxt = {}
        for t in model.node_types:
            new = h[t].clone()
            for v in range(model.counts[t]):
                facts = []
                for rel in model.incoming[t]:
                    src, dst = edges[rel]
                    nbrs = src[dst == v].tolist()
                    if not nbrs:
                        continue
                    vecs = [h[model.relation_types[rel][0]][u] for u in nbrs]
                    w = torch.softmax(torch.tensor([float(x @ h[t][v]) / 8 for x in vecs]), 0)
                    msg = sum(wi * x for wi, x in zip(w, vecs))
                    if rel in PURCHASE_RELATIONS:
                        new[v] = new[v] + msg
                    else:
                        facts.append(msg)
                if facts:
                    w = torch.softmax(torch.tensor([float(m @ h[t][v]) / 8 for m in facts]), 0)
                    new[v] = new[v] + sum(wi * m for wi, m in zip(w, facts))
            nxt[t] = torch.relu(new) if layer < model.design.layers - 1 else new
        h = nxt
    return h


class Registry(unittest.TestCase):
    def test_one_switch_off_buyers_full_weight(self):
        self.assertEqual(ATTENTION, replace(ROUND3_DESIGNS['buyers_full_weight'], link_attention=True))
        self.assertLessEqual(ROUND8_DESIGNS.items(), ALL_DESIGNS.items())

    def test_refused_without_buyers_full_weight_or_with_another_switch(self):
        for kw in ({'matrices': False, 'link_attention': True},
                   {'matrices': False, 'buyers_full_weight': True, 'link_attention': True, 'fact_dropout': 0.3},
                   {'matrices': False, 'buyers_full_weight': True, 'link_attention': True, 'fact_shrinkage': 50.0}):
            with self.subTest(kw), self.assertRaises(ValueError):
                Design(**kw)

    def test_adds_no_parameters(self):
        graph, _ = facts_graph(4)
        a = SchemaHeteroGNN(graph, 4, CPU, ATTENTION)
        b = SchemaHeteroGNN(graph, 4, CPU, ROUND3_DESIGNS['buyers_full_weight'])
        self.assertEqual([n for n, _ in a.named_parameters()], [n for n, _ in b.named_parameters()])
        for (_, x), (_, y) in zip(a.named_parameters(), b.named_parameters()):
            self.assertTrue(torch.equal(x, y))


class Propagation(unittest.TestCase):
    def setUp(self):
        self.graph, _ = facts_graph(4)

    def check(self, mask_keys=None):
        model = SchemaHeteroGNN(self.graph, 4, CPU, ATTENTION)
        with torch.no_grad():
            got = model.forward(mask_keys)
        want = reference(model, model._masked_edges(mask_keys))
        for t in got:
            self.assertTrue(torch.allclose(got[t], want[t], atol=1e-5), t)

    def test_matches_the_design(self):
        self.check()

    def test_follows_the_masking(self):
        model = SchemaHeteroGNN(self.graph, 4, CPU, ATTENTION)
        u, p = model.edges['rated'][0][:3], model.edges['rated'][1][:3]
        self.check(torch.unique(u * model.n_products + p))

    def test_segment_softmax(self):
        score = torch.tensor([1.0, 2.0, 3.0, 1000.0])
        seg = torch.tensor([0, 0, 2, 2])
        got = segment_softmax(score, seg, 3)
        self.assertTrue(torch.allclose(got[:2], torch.softmax(score[:2], 0)))
        self.assertTrue(torch.allclose(got[2:], torch.softmax(score[2:], 0)))
        self.assertTrue(torch.isfinite(got).all())

    def test_weights_are_recorded(self):
        model = SchemaHeteroGNN(self.graph, 4, CPU, ATTENTION)
        summary = model.attention_summary()
        self.assertIn('Product', summary['layer_0'])
        weights = summary['layer_0']['Product']['all']['mean_weight']
        self.assertAlmostEqual(sum(v for v in weights.values() if v is not None), 1.0, places=5)


class Training(unittest.TestCase):
    def test_trains_and_differs_from_the_plain_mean(self):
        _, _, _, targets = synthetic(4, condition='all_ratings')
        graph, _ = facts_graph(4)
        la, _ = epochs(ATTENTION, graph, targets, 4)
        lb, _ = epochs(ROUND3_DESIGNS['buyers_full_weight'], graph, targets, 4)
        self.assertTrue(all(math.isfinite(x) for x in torch.tensor(la).flatten().tolist()))
        self.assertNotEqual(la, lb)

    def test_softmax_loss_scores(self):
        graph, _ = facts_graph(4)
        model = SchemaHeteroGNN(graph, 4, CPU, ATTENTION, loss=LOSSES['softmax_dot'])
        user, product = model.representations()
        self.assertTrue(torch.isfinite(product).all())


if __name__ == '__main__':
    unittest.main()
