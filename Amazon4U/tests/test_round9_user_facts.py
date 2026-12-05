"""Round 9 (docs/kg-gnn-v3-redesign.md, idea B): users read the facts of their purchases directly."""

import unittest
from dataclasses import replace

import torch

from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, PARAMETER_NAMES, ROUND3_DESIGNS, ROUND9_DESIGNS, Design, \
    SchemaHeteroGNN
from scripts.vectorized_models import LOSSES
from tests.test_graph_variants import CPU
from tests.test_round3_buyers_weight import epochs
from tests.test_time_variant import facts_graph

USER_FACTS = ROUND9_DESIGNS['user_facts']
PLAIN = ROUND3_DESIGNS['buyers_full_weight']


def user_fact_mean(model, h, mask_keys):
    """Per user, the sum over fact types of the mean fact vector over (visible purchase, fact) pairs."""
    users, products = model.edges['rated']
    hidden = set() if mask_keys is None else set(mask_keys.tolist())
    out = torch.zeros_like(h['User'])
    types = torch.zeros(model.counts['User'])
    for rel, (src_t, dst_t) in model.relation_types.items():
        if src_t != 'Product' or dst_t in ('User', 'Product'):
            continue
        src, dst = model.edges[rel]
        for u in range(model.counts['User']):
            vecs = [h[dst_t][f] for uu, p in zip(users.tolist(), products.tolist())
                    if uu == u and u * model.n_products + p not in hidden
                    for s, f in zip(src.tolist(), dst.tolist()) if s == p]
            if vecs:
                out[u] += sum(vecs) / len(vecs)
                types[u] += 1
    return out, types


class Registry(unittest.TestCase):
    def test_one_switch_off_buyers_full_weight(self):
        self.assertEqual(USER_FACTS, replace(PLAIN, user_facts=True))
        self.assertLessEqual(ROUND9_DESIGNS.items(), ALL_DESIGNS.items())

    def test_refused_without_buyers_full_weight_or_with_another_switch(self):
        for kw in ({'matrices': False, 'user_facts': True},
                   {'matrices': False, 'buyers_full_weight': True, 'user_facts': True, 'fact_dropout': 0.3}):
            with self.subTest(kw), self.assertRaises(ValueError):
                Design(**kw)


class Messages(unittest.TestCase):
    def setUp(self):
        self.graph, _ = facts_graph(4)
        self.model = SchemaHeteroGNN(self.graph, 4, CPU, USER_FACTS)
        self.h = {t: getattr(self.model, PARAMETER_NAMES[t]).detach() for t in self.model.node_types}

    def check(self, mask_keys):
        got, types = self.model._user_fact_messages(self.h, mask_keys)
        want, want_types = user_fact_mean(self.model, self.h, mask_keys)
        self.assertTrue(torch.allclose(got, want, atol=1e-6))
        self.assertTrue(torch.equal(types.squeeze(1), want_types))
        self.assertGreater(int(want_types.sum()), 0)

    def test_matches_the_definition(self):
        self.check(None)

    def test_a_masked_purchase_hides_its_facts(self):
        u, p = self.model.edges['rated'][0][:3], self.model.edges['rated'][1][:3]
        self.check(torch.unique(u * self.model.n_products + p))

    def test_target_facts_never_reach_its_user(self):
        """Masking every purchase of user 0 leaves user 0 with no fact message."""
        users, products = self.model.edges['rated']
        mine = users == 0
        keys = torch.unique(users[mine] * self.model.n_products + products[mine])
        got, types = self.model._user_fact_messages(self.h, keys)
        self.assertEqual(float(types[0]), 0.0)
        self.assertTrue(torch.equal(got[0], torch.zeros_like(got[0])))

    def test_products_and_facts_are_unchanged(self):
        plain = SchemaHeteroGNN(self.graph, 4, CPU, PLAIN)
        with torch.no_grad():
            a, b = self.model.forward(), plain.forward()
        self.assertFalse(torch.allclose(a['User'], b['User']))
        with torch.no_grad():
            one_layer_a = replace(USER_FACTS, layers=1)
            one_layer_b = replace(PLAIN, layers=1)
            self.model.design, plain.design = one_layer_a, one_layer_b
            a, b = self.model.forward(), plain.forward()
        for t in self.model.node_types:
            if t != 'User':
                self.assertTrue(torch.equal(a[t], b[t]), t)


class Training(unittest.TestCase):
    def test_trains_and_differs_from_the_plain_design(self):
        _, _, _, targets = synthetic(4, condition='all_ratings')
        graph, _ = facts_graph(4)
        la, _ = epochs(USER_FACTS, graph, targets, 4)
        lb, _ = epochs(PLAIN, graph, targets, 4)
        self.assertNotEqual(la, lb)

    def test_softmax_loss_scores(self):
        graph, _ = facts_graph(4)
        model = SchemaHeteroGNN(graph, 4, CPU, USER_FACTS, loss=LOSSES['softmax_dot'])
        user, product = model.representations()
        self.assertTrue(torch.isfinite(user).all())


if __name__ == '__main__':
    unittest.main()
