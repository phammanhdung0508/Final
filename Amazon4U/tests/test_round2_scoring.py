"""Round 2 of the KG + GNN hill-climb: score by each past purchase (docs/kg-gnn-v3-hillclimb.md).

- Both rules equal a slow per-user reference, in training (history minus the positive) and in
  scoring (full history), and sub-chunked scoring equals one pass.
- Leakage: a user's scores never depend on their validation item, and training removes the
  positive from the history, which a kept positive would otherwise raise.
- Pairs left without history are dropped from the loss and counted.
- `item_attention` adds one matrix from its own generator; every other table starts as in
  `no_matrices`. A saved model is re-scored by the runner.
"""

import math
import unittest
from dataclasses import replace
from unittest import mock

import torch

from scripts import graph_variants
from scripts.graph_variants import DESIGNS, ROUND2_DESIGNS, Design, SchemaHeteroGNN
from scripts.vectorized_evaluation import evaluate_model
from tests.test_graph_variants import CPU, trainer
from tests.test_hillclimb_designs import run_and_rescore
from tests.test_time_variant import facts_graph

NO_MATRICES = DESIGNS['no_matrices']
RULES = tuple(ROUND2_DESIGNS)


def model_of(rule, seed=9):
    graph, targets = facts_graph(seed)
    return SchemaHeteroGNN(graph, seed, CPU, ROUND2_DESIGNS[rule]), targets


def history_of(model, user):
    """The user's positive product indices, read from the context rather than the model's CSR."""
    graph = model.graph
    return sorted(graph.node_to_idx['Product'][p] for p in graph.context.positive_history.get(graph.users[user], ()))


def reference_score(model, products, history, candidate):
    """The plan's formula, one history item at a time, in double precision."""
    products = products.double()
    j = products[candidate]
    closeness = [float(products[i] @ j) for i in history]
    if model.design.scoring == 'item_softmax':
        return math.log(sum(math.exp(c) for c in closeness) / len(closeness))
    m = model.history_attention.detach().double()
    keys = [float(products[i] @ m @ j) for i in history]
    top = max(keys)
    weights = [math.exp(k - top) for k in keys]
    return sum(w * c for w, c in zip(weights, closeness)) / sum(weights)


def unobserved(model, user):
    graph = model.graph
    seen = graph.context.all_rated_history[graph.users[user]]
    return next(i for i, p in enumerate(graph.products) if p not in seen)


def all_pairs(model, users):
    """Every positive of `users` as a training triple, with an unobserved negative."""
    triples = [(u, p, unobserved(model, u)) for u in users for p in history_of(model, u)]
    return tuple(torch.tensor(c) for c in zip(*triples))


def captured_loss(model, users, positives, negatives):
    """The batch loss and the (s_pos, s_neg) the model handed to BPR."""
    seen = {}
    original = graph_variants.bpr_with_endpoint_penalty

    def capture(s_pos, s_neg, *rest):
        seen['scores'] = (s_pos.detach(), s_neg.detach())
        seen['users'] = rest[2]
        return original(s_pos, s_neg, *rest)
    with mock.patch.object(graph_variants, 'bpr_with_endpoint_penalty', capture):
        loss = model.compute_batch_loss(users, positives, negatives)
    return loss, seen


def lengths(model):
    return [len(history_of(model, u)) for u in range(len(model.graph.users))]


class Registry(unittest.TestCase):
    def test_round_2_designs_are_no_matrices_with_a_scoring_rule(self):
        self.assertEqual(ROUND2_DESIGNS, {r: replace(NO_MATRICES, scoring=r) for r in RULES})
        self.assertLessEqual(ROUND2_DESIGNS.items(), graph_variants.ALL_DESIGNS.items())

    def test_history_scoring_refuses_every_other_switch(self):
        for rule in RULES:
            for kw in ({'matrices': True}, {'attention': True}, {'time_rate': 0.5}, {'product_id_dropout': 0.5},
                       {'product_ids': False}, {'layers': 3}, {'layers': 1}):
                with self.subTest(rule=rule, **kw), self.assertRaises(ValueError):
                    Design(**{'matrices': False, 'scoring': rule, **kw})
        with self.assertRaises(ValueError):
            Design(matrices=False, scoring='user_mean')

    def test_a_history_model_has_no_user_table_to_score_with(self):
        model, _ = model_of('item_softmax')
        with self.assertRaisesRegex(ValueError, 'score_users'):
            model.representations()


class Initialization(unittest.TestCase):
    def test_attention_adds_one_matrix_and_leaves_every_other_table_as_no_matrices(self):
        graph, _ = facts_graph(9)
        base = dict(SchemaHeteroGNN(graph, 9, CPU, NO_MATRICES).named_parameters())
        for rule in RULES:
            with self.subTest(rule):
                params = dict(SchemaHeteroGNN(graph, 9, CPU, ROUND2_DESIGNS[rule]).named_parameters())
                extra = ['history_attention'] if rule == 'item_attention' else []
                self.assertEqual(list(params), list(base) + extra)
                for name in base:
                    self.assertTrue(torch.equal(params[name], base[name]), name)
        m = dict(SchemaHeteroGNN(graph, 9, CPU, ROUND2_DESIGNS['item_attention']).named_parameters())
        self.assertEqual(m['history_attention'].shape, (64, 64))
        self.assertTrue(m['history_attention'].requires_grad)
        other = dict(SchemaHeteroGNN(graph, 10, CPU, ROUND2_DESIGNS['item_attention']).named_parameters())
        self.assertFalse(torch.equal(m['history_attention'], other['history_attention']))


class Scoring(unittest.TestCase):
    def test_each_rule_equals_the_per_user_reference_on_the_full_history(self):
        for rule in RULES:
            model, _ = model_of(rule)
            users = torch.arange(len(model.graph.users))
            with torch.no_grad():
                products = model.forward(None)['Product']
                scores = model.score_users(users, products)
            self.assertEqual(scores.shape, (len(users), model.n_products))
            for u in users.tolist():
                for j in range(model.n_products):
                    with self.subTest(rule=rule, user=u, product=j):
                        self.assertAlmostEqual(float(scores[u, j]),
                                               reference_score(model, products, history_of(model, u), j), places=5)

    def test_the_two_rules_rank_differently(self):
        (a, _), (b, _) = model_of('item_attention'), model_of('item_softmax')
        users = torch.arange(len(a.graph.users))
        with torch.no_grad():
            self.assertFalse(torch.allclose(a.score_users(users), b.score_users(users)))

    def test_small_sub_chunks_score_as_one_pass(self):
        # Matrix products of other shapes may round the last bit differently.
        for rule in RULES:
            model, _ = model_of(rule)
            users = torch.tensor([3, 0, 7, 1, 0, 11])
            with torch.no_grad():
                whole = model.score_users(users, max_entries=10 ** 9)
                for entries in (1, model.n_products * 2, model.n_products * 9):
                    with self.subTest(rule=rule, entries=entries):
                        torch.testing.assert_close(model.score_users(users, max_entries=entries), whole,
                                                   rtol=0, atol=1e-6)

    def test_scoring_runs_under_deterministic_algorithms(self):
        model, _ = model_of('item_attention')
        before = torch.are_deterministic_algorithms_enabled()
        torch.use_deterministic_algorithms(True)
        try:
            with torch.no_grad():
                model.score_users(torch.arange(4))
            model.compute_batch_loss(*all_pairs(model, [0, 2]))['total_loss'].backward()
        finally:
            torch.use_deterministic_algorithms(before)

    def test_validation_scores_never_depend_on_the_validation_item(self):
        for rule in RULES:
            model, targets = model_of(rule)
            user = evaluate_model(model, targets)['per_user_results'][0]['user_id']
            k = next(i for i, t in enumerate(targets) if t[0] == user)
            other = next(p for p in model.graph.products
                         if p != targets[k][1] and p not in model.graph.context.all_rated_history[user])
            changed = targets[:k] + [(user, other, *targets[k][2:])] + targets[k + 1:]
            row = model.graph.users.index(user)
            rows = {}
            for name, ts in (('original', targets), ('changed', changed)):
                seen = []
                score = model.score_users

                def record(r, p, **kw):
                    seen.append(score(r, p, **kw)[(r == row).nonzero().squeeze(1)])
                    return score(r, p, **kw)
                with mock.patch.object(model, 'score_users', side_effect=record):
                    report = evaluate_model(model, ts)
                self.assertIn(user, [r['user_id'] for r in report['per_user_results']])
                rows[name] = torch.cat(seen)
            with self.subTest(rule):
                self.assertEqual(len(rows['original']), 1)
                self.assertTrue(torch.equal(rows['original'], rows['changed']))


class Training(unittest.TestCase):
    def test_each_rule_scores_a_pair_against_the_history_without_its_positive(self):
        for rule in RULES:
            model, _ = model_of(rule)
            multi = [u for u, n in enumerate(lengths(model)) if n > 1][:4]
            users, positives, negatives = all_pairs(model, multi)
            loss, seen = captured_loss(model, users, positives, negatives)
            mask = torch.unique(users * model.n_products + positives)
            with torch.no_grad():
                products = model.forward(mask)['Product']
            s_pos, s_neg = seen['scores']
            for k, (u, p, n) in enumerate(zip(users.tolist(), positives.tolist(), negatives.tolist())):
                history = [i for i in history_of(model, u) if i != p]
                with self.subTest(rule=rule, pair=k):
                    self.assertAlmostEqual(float(s_pos[k]), reference_score(model, products, history, p), places=5)
                    self.assertAlmostEqual(float(s_neg[k]), reference_score(model, products, history, n), places=5)
            self.assertEqual(float(loss['empty_history_pairs']), 0.0)

    def test_keeping_the_positive_in_the_history_would_raise_its_score(self):
        for rule in RULES:
            model, _ = model_of(rule)
            user = max(range(len(model.graph.users)), key=lambda u: lengths(model)[u])
            users, positives, negatives = all_pairs(model, [user])
            _, seen = captured_loss(model, users, positives, negatives)
            with torch.no_grad():
                products = model.forward(torch.unique(users * model.n_products + positives))['Product']
            full = history_of(model, user)
            for k, p in enumerate(positives.tolist()):
                with self.subTest(rule=rule, positive=p):
                    leaked = reference_score(model, products, full, p)
                    self.assertGreater(leaked, float(seen['scores'][0][k]) + 1e-4)

    def test_pairs_left_without_history_are_dropped_and_counted(self):
        for rule in RULES:
            model, _ = model_of(rule)
            single = [u for u, n in enumerate(lengths(model)) if n == 1]
            multi = [u for u, n in enumerate(lengths(model)) if n > 1][:2]
            self.assertTrue(single)
            users, positives, negatives = all_pairs(model, multi + single)
            loss, seen = captured_loss(model, users, positives, negatives)
            kept_users, kept_pos, kept_neg = all_pairs(model, multi)
            alone, alone_seen = captured_loss(model, kept_users, kept_pos, kept_neg)
            with self.subTest(rule):
                self.assertEqual(float(loss['empty_history_pairs']), float(len(single)))
                self.assertEqual(seen['users'].tolist(), kept_users.tolist())
                self.assertEqual(len(seen['scores'][0]), len(kept_users))
                self.assertGreater(float(loss['ranking_loss']), 0.0)
                self.assertFalse(set(single) & set(seen['users'].tolist()))

    def test_a_batch_with_no_history_left_has_zero_loss(self):
        model, _ = model_of('item_softmax')
        single = [u for u, n in enumerate(lengths(model)) if n == 1]
        loss = model.compute_batch_loss(*all_pairs(model, single))
        self.assertEqual((float(loss['total_loss'].detach()), float(loss['empty_history_pairs'])),
                         (0.0, float(len(single))))
        loss['total_loss'].backward()
        self.assertEqual(float(model.product_embeddings.grad.abs().sum()), 0.0)

    def test_training_reaches_the_attention_matrix_and_records_empty_pairs(self):
        model, targets = model_of('item_attention')
        start = model.history_attention.detach().clone()
        t = trainer(model, targets, 9)
        log = t.train_epoch()
        self.assertFalse(torch.equal(model.history_attention.detach(), start))
        self.assertTrue(all('empty_history_pairs' in s for s in log['losses']))
        self.assertGreater(sum(s['empty_history_pairs'] for s in log['losses']), 0)
        self.assertTrue(math.isfinite(log['score']))


class SavedModels(unittest.TestCase):
    def test_a_saved_model_reproduces_its_scores_and_records_empty_pairs(self):
        for rule in RULES:
            with self.subTest(rule):
                result, saved, metrics = run_and_rescore(rule)
                self.assertEqual(metrics, result['selected_validation'])
                self.assertEqual('history_attention' in saved['parameters'], rule == 'item_attention')
                self.assertTrue(all(type(e['empty_history_pairs']) is int for e in result['epochs']))
                self.assertEqual(result['plan'], 'docs/kg-gnn-v3-hillclimb.md')


if __name__ == '__main__':
    unittest.main()
