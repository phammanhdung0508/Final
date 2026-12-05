"""Round 7 (docs/kg-gnn-v3-redesign.md, idea A): restart propagation after APPNP, without and with self-links."""

import unittest
from dataclasses import replace

import torch

from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, NO_METADATA, PARAMETER_NAMES, PURCHASE_RELATIONS, ROUND7_DESIGNS, \
    Design, SchemaHeteroGNN, build_variant_graph
from scripts.vectorized_models import LOSSES
from tests.test_graph_variants import CPU
from tests.test_round3_buyers_weight import epochs
from tests.test_time_variant import facts_graph

RESTART = ROUND7_DESIGNS['restart']
SELF = ROUND7_DESIGNS['restart_self_links']


def reference(model, edges, self_links):
    """The agreed formula, one node and one link at a time."""
    h = {t: getattr(model, PARAMETER_NAMES[t]).detach().clone() for t in model.node_types}
    out_deg, in_deg = {}, {}
    for rel, (src, dst) in edges.items():
        out_deg[rel] = torch.bincount(src, minlength=model.counts[model.relation_types[rel][0]])
        in_deg[rel] = torch.bincount(dst, minlength=model.counts[model.relation_types[rel][1]])
    alpha = model.design.restart
    z = {t: v.clone() for t, v in h.items()}
    for _ in range(model.design.layers):
        nxt = {}
        for t in model.node_types:
            new = torch.zeros_like(z[t])
            for v in range(model.counts[t]):
                buyers = torch.zeros(z[t].shape[1])
                fact_sums, has_buyers = [], False
                for rel in model.incoming[t]:
                    src, dst = edges[rel]
                    if int(in_deg[rel][v]) == 0:
                        continue
                    total = torch.zeros(z[t].shape[1])
                    for u in src[dst == v].tolist():
                        total += z[model.relation_types[rel][0]][u] / (float(out_deg[rel][u]) * float(in_deg[rel][v])) ** 0.5
                    if rel in PURCHASE_RELATIONS:
                        buyers, has_buyers = total, True
                    else:
                        fact_sums.append(total)
                parts = ([z[t][v]] if self_links else []) + ([buyers] if has_buyers else []) \
                    + ([sum(fact_sums) / len(fact_sums)] if fact_sums else [])
                mixed = sum(parts) / len(parts) if parts else torch.zeros(z[t].shape[1])
                new[v] = (1 - alpha) * mixed + alpha * h[t][v]
            nxt[t] = new
        z = nxt
    return z


class Registry(unittest.TestCase):
    def test_two_designs_differ_only_in_self_links(self):
        self.assertEqual(RESTART, Design(matrices=False, relu=False, layers=10, restart=0.3))
        self.assertEqual(SELF, replace(RESTART, self_links=True))
        self.assertLessEqual(ROUND7_DESIGNS.items(), ALL_DESIGNS.items())
        self.assertIsNone(Design().restart)
        self.assertFalse(Design().self_links)

    def test_refused_with_any_other_switch_or_a_bad_share(self):
        base = {'matrices': False, 'relu': False, 'layers': 10, 'restart': 0.3}
        for kw in ({**base, 'restart': 0.0}, {**base, 'restart': 1.0}, {**base, 'relu': True},
                   {**base, 'matrices': True, 'layers': 2}, {**base, 'buyers_full_weight': True},
                   {**base, 'layer_mean': True}, {**base, 'fact_dropout': 0.3},
                   {'matrices': False, 'self_links': True}):
            with self.subTest(kw), self.assertRaises(ValueError):
                Design(**kw)


class Propagation(unittest.TestCase):
    def setUp(self):
        self.graph, _ = facts_graph(4)

    def check(self, design, mask_keys=None):
        model = SchemaHeteroGNN(self.graph, 4, CPU, replace(design, layers=3))
        with torch.no_grad():
            got = model.forward(mask_keys)
        want = reference(model, model._masked_edges(mask_keys), design.self_links)
        for t in got:
            self.assertTrue(torch.allclose(got[t], want[t], atol=1e-5), t)

    def test_matches_the_agreed_formula_without_self_links(self):
        self.check(RESTART)

    def test_matches_the_agreed_formula_with_self_links(self):
        self.check(SELF)

    def test_counts_follow_the_masking(self):
        model = SchemaHeteroGNN(self.graph, 4, CPU, RESTART)
        u, p = model.edges['rated'][0][:3], model.edges['rated'][1][:3]
        self.check(RESTART, torch.unique(u * model.n_products + p))

    def test_stays_bounded_over_many_steps(self):
        model = SchemaHeteroGNN(self.graph, 4, CPU, replace(RESTART, layers=60))
        with torch.no_grad():
            z = model.forward()
        start = max(float(getattr(model, n).detach().abs().max()) for n in
                    ('user_embeddings', 'product_embeddings'))
        for t in z:
            self.assertLess(float(z[t].abs().max()), 10 * start, t)


class Training(unittest.TestCase):
    def test_trains_and_self_links_change_training(self):
        _, _, _, targets = synthetic(4, condition='all_ratings')
        graph, _ = facts_graph(4)
        la, pa = epochs(replace(RESTART, layers=3), graph, targets, 4)
        lb, _ = epochs(replace(SELF, layers=3), graph, targets, 4)
        self.assertTrue(all(torch.isfinite(torch.tensor(x)).all() for x in la))
        self.assertNotEqual(la, lb)

    def test_no_facts_graph_runs(self):
        context, _, _, targets = synthetic(5, condition='all_ratings')
        graph = build_variant_graph(NO_METADATA, context)
        model = SchemaHeteroGNN(graph, 5, CPU, RESTART, loss=LOSSES['softmax_dot'])
        user, product = model.representations()
        self.assertEqual(user.shape[1], product.shape[1])


if __name__ == '__main__':
    unittest.main()
