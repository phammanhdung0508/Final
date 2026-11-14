"""Time KG + GNN, labelled variant (docs/time-gnn-plan.md).

- Users take a recency-weighted mean of the products they bought: weight 0.5 to the power of
  the number of the user's distinct later purchase times among the visible links.
- With rate 1 the model is the no-matrices model.
- Hiding a batch's target links gives exactly the model of a graph without those purchases.
"""

import random
import unittest

import torch

from scripts.graph_variants import ALL_DESIGNS, DESIGNS, KG_V2_C, NO_METADATA, Design, SchemaHeteroGNN, \
    build_variant_graph, recency_weights
from scripts.gpu_ready_parity import synthetic
from scripts.recommendation_evaluation import TrainingContext
from tests.test_graph_variants import CPU, kg_v2_inputs, trainer

TIME = ALL_DESIGNS['no_matrices_time']


def purchase_times(context, seed):
    rng = random.Random(seed)
    return {(u, p): rng.randint(0, 5) * 86_400_000
            for u in sorted(context.users) for p in sorted(context.all_rated_history[u])}


def facts_graph(seed):
    context, cats, _, targets = synthetic(seed, condition='all_ratings')
    brands, attributes, roles = kg_v2_inputs(context.sorted_warm_items)
    graph = build_variant_graph(KG_V2_C, context, cats, kg_v2_brands=brands, attributes=attributes, roles=roles,
                                purchase_times=purchase_times(context, seed))
    return graph, targets


def same_parameters(model, source):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(source[name])
    return model


class RecencyWeightTests(unittest.TestCase):
    def test_each_later_purchase_time_halves_the_weight(self):
        users = torch.tensor([0, 0, 0, 1])
        times = torch.tensor([3, 1, 2, 1])
        self.assertEqual(recency_weights(users, times, 0.5).tolist(), [1.0, 0.25, 0.5, 1.0])

    def test_items_bought_at_the_same_time_share_a_weight_in_any_order(self):
        users = torch.tensor([0, 0, 0, 0])
        for times in ([5, 2, 5, 9], [9, 5, 2, 5]):
            w = recency_weights(users, torch.tensor(times), 0.5).tolist()
            self.assertEqual(sorted(zip(times, w)), [(2, 0.25), (5, 0.5), (5, 0.5), (9, 1.0)])

    def test_rate_one_weighs_every_purchase_equally(self):
        w = recency_weights(torch.tensor([0, 0, 1]), torch.tensor([4, 1, 7]), 1.0)
        self.assertEqual(w.tolist(), [1.0, 1.0, 1.0])


class TimeDesignTests(unittest.TestCase):
    def test_time_is_defined_only_for_the_no_matrices_design_without_attention(self):
        with self.assertRaises(ValueError):
            Design(time_rate=0.5)
        with self.assertRaises(ValueError):
            Design(matrices=False, attention=True, time_rate=0.5)
        self.assertEqual(TIME, Design(matrices=False, time_rate=0.5))
        self.assertNotIn('no_matrices_time', DESIGNS)

    def test_a_graph_without_purchase_times_is_refused(self):
        context, cats, _, _ = synthetic(3, condition='all_ratings')
        brands, attributes, roles = kg_v2_inputs(context.sorted_warm_items)
        graph = build_variant_graph(KG_V2_C, context, cats, kg_v2_brands=brands, attributes=attributes, roles=roles)
        with self.assertRaisesRegex(ValueError, 'purchase times'):
            SchemaHeteroGNN(graph, 3, CPU, TIME)

    def test_purchase_times_must_cover_exactly_the_training_pairs(self):
        context, _, _, _ = synthetic(4, condition='all_ratings')
        times = purchase_times(context, 4)
        for bad in (dict(list(times.items())[1:]), {**times, ('u00', 'not-bought'): 0}):
            with self.subTest(size=len(bad)), self.assertRaisesRegex(ValueError, 'purchase times'):
                build_variant_graph(NO_METADATA, context, purchase_times=bad)

    def test_rate_one_is_the_no_matrices_model_with_and_without_masking(self):
        graph, _ = facts_graph(11)
        base = SchemaHeteroGNN(graph, 11, CPU, DESIGNS['no_matrices'])
        flat = SchemaHeteroGNN(graph, 11, CPU, Design(matrices=False, time_rate=1.0))
        mask = torch.unique(base.edges['rated'][0][:5] * base.n_products + base.edges['rated'][1][:5])
        with torch.no_grad():
            for keys in (None, mask):
                b, f = base.forward(keys), flat.forward(keys)
                for t in b:
                    torch.testing.assert_close(f[t], b[t], rtol=0, atol=1e-6)

    def test_recency_changes_the_model(self):
        graph, _ = facts_graph(12)
        base = SchemaHeteroGNN(graph, 12, CPU, DESIGNS['no_matrices'])
        timed = SchemaHeteroGNN(graph, 12, CPU, TIME)
        with torch.no_grad():
            self.assertFalse(torch.allclose(timed.forward()['User'], base.forward()['User']))


class TimeMaskingTests(unittest.TestCase):
    """A hidden purchase must leave the model exactly as if the purchase never happened."""

    RECORDS = [('u1', 'guitar', 5.0, 1), ('u1', 'strings', 4.0, 2), ('u1', 'picks', 5.0, 3),
               ('u2', 'picks', 3.0, 1), ('u2', 'strings', 5.0, 4), ('u3', 'guitar', 2.0, 2),
               ('u3', 'picks', 5.0, 2)]

    @staticmethod
    def graph(_, records):
        context = TrainingContext([r[:3] for r in records])
        return build_variant_graph(NO_METADATA, context, purchase_times={(u, p): t for u, p, _, t in records})

    def test_hiding_purchases_equals_a_graph_without_them(self):
        cases = {'newest': [('u1', 'picks')], 'middle': [('u1', 'strings')], 'tied in time': [('u3', 'guitar')],
                 'several users': [('u1', 'picks'), ('u2', 'strings'), ('u3', 'picks')]}
        for name, hidden in cases.items():
            with self.subTest(name):
                full = SchemaHeteroGNN(self.graph(None, self.RECORDS), 5, CPU, TIME)
                without = self.graph(None, [r for r in self.RECORDS if r[:2] not in hidden])
                without = same_parameters(SchemaHeteroGNN(without, 5, CPU, TIME), dict(full.named_parameters()))
                users, products = full.graph.node_to_idx['User'], full.graph.node_to_idx['Product']
                keys = torch.tensor([users[u] * full.n_products + products[p] for u, p in hidden])
                with torch.no_grad():
                    masked, expected = full.forward(keys), without.forward()
                for t in expected:
                    torch.testing.assert_close(masked[t], expected[t], rtol=0, atol=1e-6)

    def test_the_newest_visible_purchase_gets_full_weight_after_hiding(self):
        model = SchemaHeteroGNN(self.graph(None, self.RECORDS), 5, CPU, TIME)
        u = model.graph.node_to_idx['User']['u1']
        p = model.graph.node_to_idx['Product']['picks']
        weights = model.user_link_weights(torch.tensor([u * model.n_products + p]))
        products, users = model._masked_edges(torch.tensor([u * model.n_products + p]))['rated_by']
        names = model.graph.node_ids['Product']
        got = {names[i]: w for i, j, w in zip(products.tolist(), users.tolist(), weights.tolist()) if j == u}
        self.assertEqual(got, {'guitar': 0.5, 'strings': 1.0})


class TimeForwardTests(unittest.TestCase):
    def test_users_take_the_weighted_mean_and_products_the_plain_mean(self):
        records = TimeMaskingTests.RECORDS
        model = SchemaHeteroGNN(TimeMaskingTests.graph(None, records), 5, CPU, TIME)
        users, products = model.graph.node_ids['User'], model.graph.node_ids['Product']
        bought = {}
        for u, p, _, t in records:
            bought.setdefault(u, []).append((p, t))
        h = {'User': model.user_embeddings.detach(), 'Product': model.product_embeddings.detach()}
        for relu in (True, False):
            nxt_u = []
            for u in users:
                later = {p: len({t2 for _, t2 in bought[u] if t2 > t}) for p, t in bought[u]}
                w = {p: 0.5 ** k for p, k in later.items()}
                mean = sum(w[p] * h['Product'][products.index(p)] for p in w) / sum(w.values())
                nxt_u.append(h['User'][users.index(u)] + mean)
            nxt_p = []
            for p in products:
                buyers = [u for u in users if p in dict(bought[u])]
                mean = sum(h['User'][users.index(u)] for u in buyers) / len(buyers)
                nxt_p.append(h['Product'][products.index(p)] + mean)
            h = {'User': torch.stack(nxt_u), 'Product': torch.stack(nxt_p)}
            if relu:
                h = {t: torch.relu(v) for t, v in h.items()}
        with torch.no_grad():
            out = model.forward()
        for t in h:
            torch.testing.assert_close(out[t], h[t], rtol=0, atol=1e-6)


class TimeTrainingTests(unittest.TestCase):
    def test_trains_with_finite_losses_and_masks_the_supervised_links(self):
        graph, targets = facts_graph(13)
        model = SchemaHeteroGNN(graph, 13, CPU, TIME)
        calls = []
        original = model._masked_edges

        def spy(keys):
            calls.append(keys)
            return original(keys)
        model._masked_edges = spy
        log = trainer(model, targets, 13).train_epoch()
        self.assertTrue(all(torch.isfinite(torch.tensor(s['total_loss'])) for s in log['losses']))
        self.assertTrue(any(k is not None and len(k) > 0 for k in calls))


if __name__ == '__main__':
    unittest.main()
