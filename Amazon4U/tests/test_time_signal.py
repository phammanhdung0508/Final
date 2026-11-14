import math
import unittest

import torch

from scripts import time_signal as ts

DAY = ts.DAY_MS
ITEMS = ('a', 'b', 'c', 'd')
# u1 buys a and b on day 0, then c on day 10. u2 buys a on day 0 and c on day 5. u3 buys b, d.
TRAIN = [('u1', 'c', 5.0, 10 * DAY), ('u1', 'a', 4.0, 0), ('u1', 'b', 1.0, 0),
         ('u2', 'a', 5.0, 0), ('u2', 'c', 5.0, 5 * DAY),
         ('u3', 'b', 3.0, 2 * DAY), ('u3', 'd', 5.0, 3 * DAY)]


def dense(m):
    return m.to_dense().tolist()


class PurchasesTests(unittest.TestCase):
    def test_history_is_oldest_first_with_every_rating(self):
        p = ts.purchases(TRAIN, ITEMS)
        self.assertEqual(p.history['u1'], ((0, 0), (0, 1), (10 * DAY, 2)))
        self.assertEqual(p.users, ('u1', 'u2', 'u3'))

    def test_duplicate_pair_and_unknown_item_are_refused(self):
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            ts.purchases(TRAIN + [('u1', 'a', 5.0, 1)], ITEMS)
        with self.assertRaisesRegex(ValueError, 'not in the item order'):
            ts.purchases([('u1', 'z', 5.0, 1)], ITEMS)


class WeightTests(unittest.TestCase):
    def test_position_weights_halve_per_distinct_time_and_share_ties(self):
        h = ts.purchases(TRAIN, ITEMS).history['u1']
        self.assertEqual(ts.position_weights(h, 0.5), [0.5, 0.5, 1.0])
        self.assertEqual(ts.position_weights(h, 0.3), [0.3, 0.3, 1.0])

    def test_day_weights_halve_every_half_life_before_the_latest_purchase(self):
        h = ts.purchases(TRAIN, ITEMS).history['u1']
        self.assertEqual(ts.day_weights(h, 10), [0.5, 0.5, 1.0])
        self.assertEqual(ts.day_weights(h, 5), [0.25, 0.25, 1.0])


class CooccurrenceTests(unittest.TestCase):
    def test_counts_users_who_bought_both_without_the_diagonal(self):
        c = dense(ts.cooccurrence(ts.purchases(TRAIN, ITEMS)))
        self.assertEqual(c, [[0, 1, 2, 0], [1, 0, 1, 1], [2, 1, 0, 0], [0, 1, 0, 0]])

    def test_same_day_pairs_count_the_bonus(self):
        c = dense(ts.cooccurrence(ts.purchases(TRAIN, ITEMS), same_day_bonus=5.0))
        self.assertEqual(c[0][1], 5.0)
        self.assertEqual(c[0][2], 2.0)
        self.assertEqual(c[1][3], 1.0)


class ScorerTests(unittest.TestCase):
    def setUp(self):
        self.p = ts.purchases(TRAIN, ITEMS)
        self.c = ts.cooccurrence(self.p)

    def test_counter_sums_weighted_rows_of_the_matrix(self):
        whole = ts.counter_scorer(self.p, self.c, lambda h: [1.0] * len(h))
        recent = ts.counter_scorer(self.p, self.c, lambda h: ts.position_weights(h, 0.5))
        self.assertEqual(whole(['u2']).tolist(), [[2.0, 2.0, 2.0, 0.0]])
        self.assertEqual(recent(['u2']).tolist(), [[2.0, 1.5, 1.0, 0.0]])

    def test_category_boost_adds_a_share_of_the_top_candidate_score(self):
        base = ts.counter_scorer(self.p, self.c, lambda h: [1.0] * len(h))
        boost = ts.category_boost_scorer(self.p, base, {2: frozenset({'x'}), 3: frozenset({'x'})}, 0.1)
        # u2's latest purchase is c (category x). Top candidate score is b's 2.0, so d gains 0.2.
        self.assertEqual(boost(['u2']).tolist(), [[2.0, 2.0, 2.2, 0.2]])

    def test_category_boost_uses_every_item_bought_at_the_latest_time(self):
        base = lambda users: torch.zeros(len(users), 4, dtype=torch.float64) + torch.tensor([0.0, 0.0, 1.0, 0.0])
        boost = ts.category_boost_scorer(self.p, base, {0: frozenset({'x'}), 2: frozenset({'x'}),
                                                         1: frozenset({'y'}), 3: frozenset({'y'})}, 0.5)
        # u3's latest purchase is d alone (category y), so only b and d gain.
        self.assertEqual(boost(['u3']).tolist(), [[0.0, 0.5, 1.0, 0.5]])

    def test_recent_popularity_counts_only_the_window(self):
        score = ts.recent_popularity_scorer(self.p, window_ms=9 * DAY)
        self.assertEqual(score(['u1', 'u3']).tolist(), [[0.0, 1.0, 2.0, 1.0]] * 2)

    def test_profile_is_the_weighted_mean_of_bought_item_vectors(self):
        items = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
        score = ts.profile_scorer(self.p, items, lambda h: ts.position_weights(h, 0.5))
        # u2: a weighs 0.5, c weighs 1, so the profile is (1, 2/3).
        expected = torch.tensor([[1.0, 2 / 3]], dtype=torch.float64) @ items.double().T
        self.assertTrue(torch.allclose(score(['u2']), expected))

    def test_scaling_uses_only_candidates_and_flat_rows_become_zero(self):
        scores = torch.tensor([[100.0, 1.0, 3.0, 2.0], [5.0, 5.0, 5.0, 5.0]], dtype=torch.float64)
        mask = torch.tensor([[False, True, True, True], [True, True, True, True]])
        self.assertEqual(ts.scale_candidates(scores, mask).tolist(), [[0.0, 0.0, 1.0, 0.5], [0.0] * 4])

    def test_blend_adds_the_weighted_scaled_counter(self):
        model = lambda users: torch.tensor([[9.0, 0.0, 1.0, 3.0]], dtype=torch.float64)
        counter = lambda users: torch.tensor([[0.0, 4.0, 0.0, 2.0]], dtype=torch.float64)
        # u2 bought a and c, so b and d are the candidates.
        score = ts.blend_scorer(self.p, model, counter, 0.5)
        self.assertEqual(score(['u2']).tolist(), [[0.0, 0.5, 0.0, 1.0]])


class ReviewFindingTests(unittest.TestCase):
    def setUp(self):
        self.p = ts.purchases(TRAIN, ITEMS)
        self.c = ts.cooccurrence(self.p)
        self.recent = ts.counter_scorer(self.p, self.c, lambda h: ts.position_weights(h, 0.5))

    def test_category_boost_ignores_history_items_when_finding_the_top_score(self):
        base = lambda users: torch.tensor([[50.0, 2.0, 9.0, 0.0]], dtype=torch.float64)
        boost = ts.category_boost_scorer(self.p, base, {3: frozenset({'x'}), 2: frozenset({'x'})}, 0.1)
        # u2 bought a and c. a scores 50 but is history; the top candidate is b at 2.0.
        self.assertEqual(boost(['u2']).tolist(), [[50.0, 2.0, 9.2, 0.2]])

    def test_latest_purchase_without_a_category_boosts_nothing(self):
        base = lambda users: torch.ones(len(users), 4, dtype=torch.float64)
        boost = ts.category_boost_scorer(self.p, base, {0: frozenset({'x'}), 1: frozenset({'x'})}, 0.5)
        self.assertEqual(boost(['u3']).tolist(), [[1.0] * 4])

    def test_every_scorer_keeps_rows_in_the_order_users_are_asked_for(self):
        items = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 0.0]])
        users = torch.tensor([[1.0, 0.0], [0.0, 1.0], [3.0, 1.0]])
        model = ts.model_scorer(('u1', 'u2', 'u3'), users, items)
        scorers = {
            'counter': self.recent,
            'boost': ts.category_boost_scorer(self.p, self.recent, {2: frozenset({'x'}), 3: frozenset({'x'})}, 0.1),
            'profile': ts.profile_scorer(self.p, items, lambda h: ts.position_weights(h, 0.5)),
            'model': model,
            'blend': ts.blend_scorer(self.p, model, self.recent, 0.3),
        }
        for name, score in scorers.items():
            together = score(['u3', 'u1', 'u2'])
            alone = torch.cat([score([u]) for u in ('u3', 'u1', 'u2')])
            with self.subTest(scorer=name):
                self.assertTrue(torch.equal(together, alone))

    def test_model_scorer_maps_each_user_to_their_own_row(self):
        users = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        items = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        score = ts.model_scorer(('u2', 'u1'), users, items)
        self.assertEqual(score(['u1', 'u2']).tolist(), [[2.0, 4.0], [1.0, 3.0]])

    def test_counter_ranks_through_the_project_evaluator(self):
        from scripts.recommendation_evaluation import TrainingContext
        from scripts.vectorized_evaluation import evaluate_scores
        ctx = TrainingContext([(u, p, r) for u, p, r, _ in TRAIN])
        whole = ts.counter_scorer(self.p, self.c, lambda h: [1.0] * len(h))
        report = evaluate_scores(ctx, ctx.sorted_warm_items, whole, [('u2', 'd', 5.0), ('u3', 'c', 5.0)])
        ranked = {r['user_id']: r for r in report['per_user_results']}
        # u2 bought a and c: b scores 2, d scores 0. u3 bought b and d: a and c both score 1, a first by parent_asin.
        self.assertAlmostEqual(ranked['u2']['metrics']['NDCG@10'], 1 / math.log2(3))
        self.assertAlmostEqual(ranked['u3']['metrics']['NDCG@10'], 1 / math.log2(3))


class EdgeCaseTests(unittest.TestCase):
    def test_one_purchase_time_gives_every_item_full_weight(self):
        h = ((5, 0), (5, 2))
        self.assertEqual(ts.position_weights(h, 0.5), [1.0, 1.0])
        self.assertEqual(ts.day_weights(h, 30), [1.0, 1.0])

    def test_same_day_means_the_same_utc_day(self):
        train = [('u', 'a', 5.0, DAY - 60_000), ('u', 'b', 5.0, DAY + 60_000), ('u', 'c', 5.0, DAY + 120_000)]
        c = dense(ts.cooccurrence(ts.purchases(train, ITEMS), same_day_bonus=5.0))
        self.assertEqual((c[0][1], c[1][2]), (1.0, 5.0))

    def test_scaling_handles_negative_scores(self):
        scores = torch.tensor([[-3.0, -1.0, -2.0]], dtype=torch.float64)
        mask = torch.tensor([[True, True, True]])
        self.assertEqual(ts.scale_candidates(scores, mask).tolist(), [[0.0, 1.0, 0.5]])


class LevelTwoTests(unittest.TestCase):
    def test_keeps_only_level_two_paths(self):
        cats = {'a': ['c:["Musical Instruments"]', 'c:["Musical Instruments","Guitars"]',
                      'c:["Musical Instruments","Guitars","Electric"]'], 'b': ['c:["Musical Instruments"]']}
        self.assertEqual(ts.level2_categories(cats, ITEMS), {0: frozenset({'c:["Musical Instruments","Guitars"]'})})


if __name__ == '__main__':
    unittest.main()
