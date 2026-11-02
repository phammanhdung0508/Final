"""RQ1 and RQ3 counts: type levels, shares, the actual next purchase and loyalty groups."""

import json
import unittest

from scripts.rq_behaviour import behaviour, product_types, seed_mean, summarize


def chain(*path):
    return [f'c:{json.dumps(list(path[:i]))}' for i in range(1, len(path) + 1)]


CATS = {
    'fender_strat': chain('MI', 'Guitars', 'Electric Guitars', 'Solid Body'),
    'yamaha_strat': chain('MI', 'Guitars', 'Electric Guitars', 'Solid Body'),
    'gibson_335': chain('MI', 'Guitars', 'Electric Guitars', 'Hollow Body'),
    'classical': chain('MI', 'Guitars', 'Classical Guitars'),
    'strings': chain('MI', 'Accessories', 'Strings', 'Electric Guitar Strings'),
    'drum_set': chain('MI', 'Drums'),
}
BRANDS = {'fender_strat': 'Fender', 'yamaha_strat': 'Yamaha', 'gibson_335': 'Gibson', 'strings': 'Fender',
          'classical': 'Yamaha'}


def report(*rows):
    return {'per_user_results': [{'user_id': u, 'top_10': top, 'target_item': t} for u, top, t in rows]}


class TypeTests(unittest.TestCase):
    def test_second_check_goes_one_level_up_but_never_above_level_two(self):
        types = product_types(CATS)
        self.assertEqual(types['fender_strat'], (('MI', 'Guitars', 'Electric Guitars', 'Solid Body'),
                                                 ('MI', 'Guitars', 'Electric Guitars')))
        self.assertEqual(types['classical'][1], ('MI', 'Guitars'))
        self.assertEqual(types['drum_set'], (('MI', 'Drums'), ('MI', 'Drums')))


class BehaviourTests(unittest.TestCase):
    def setUp(self):
        self.types = product_types(CATS)

    def run_one(self, history, top, target):
        return behaviour(report(('u', top, target)), {'u': history}, self.types, BRANDS)['u']

    def test_a_different_brand_of_the_same_type_counts_as_same_type(self):
        row = self.run_one(['fender_strat'], ['yamaha_strat', 'strings'], 'yamaha_strat')
        self.assertEqual(row['same_type_main'], 0.5)
        self.assertEqual(row['actual_same_type_main'], 1.0)
        self.assertEqual(row['past_brand'], 0.5)
        self.assertEqual(row['actual_past_brand'], 0.0)

    def test_hollow_body_matches_solid_body_only_at_the_second_level(self):
        row = self.run_one(['fender_strat'], ['gibson_335', 'classical'], 'gibson_335')
        self.assertEqual((row['same_type_main'], row['same_type_second']), (0.0, 0.5))
        self.assertEqual((row['actual_same_type_main'], row['actual_same_type_second']), (0.0, 1.0))

    def test_items_without_a_type_or_brand_are_left_out_of_the_share(self):
        row = self.run_one(['fender_strat'], ['fender_strat_copy', 'yamaha_strat'], 'unknown')
        self.assertEqual(row['same_type_main'], 1.0)
        self.assertIsNone(row['actual_same_type_main'])
        self.assertIsNone(row['actual_past_brand'])

    def test_a_user_with_no_typed_or_branded_history_has_no_share(self):
        row = self.run_one(['unknown', 'drum_set'], ['strings'], 'strings')
        self.assertEqual(row['same_type_main'], 0.0)
        self.assertIsNone(row['past_brand'])
        self.assertEqual(row['loyalty'], 0)

    def test_loyalty_is_the_most_bought_brand_count(self):
        self.assertEqual(self.run_one(['fender_strat', 'strings', 'yamaha_strat'], ['strings'], 'x')['loyalty'], 2)


class SummaryTests(unittest.TestCase):
    def test_seed_mean_averages_defined_shares_only(self):
        a = {'u': {'loyalty': 2, 'same_type_main': 0.2, 'same_type_second': None, 'past_brand': 0.4}}
        b = {'u': {'loyalty': 2, 'same_type_main': 0.4, 'same_type_second': 0.5, 'past_brand': None}}
        row = seed_mean([a, b])['u']
        self.assertAlmostEqual(row['same_type_main'], 0.3)
        self.assertEqual((row['same_type_second'], row['past_brand']), (0.5, 0.4))
        with self.assertRaises(ValueError):
            seed_mean([a, {}])

    def test_loyal_and_other_groups_split_at_each_threshold(self):
        def row(loyalty, brand):
            return {'loyalty': loyalty, 'same_type_main': 0.1, 'same_type_second': 0.2, 'past_brand': brand,
                    'actual_same_type_main': 1.0, 'actual_same_type_second': 1.0, 'actual_past_brand': 0.0}
        out = summarize({'a': row(3, 0.6), 'b': row(2, 0.4), 'c': row(1, 0.1), 'd': row(0, None)})
        self.assertEqual(out['RQ3']['loyal_2+']['users'], 2)
        self.assertAlmostEqual(out['RQ3']['loyal_2+']['model_past_brand']['mean'], 0.5)
        self.assertEqual(out['RQ3']['other_2']['model_past_brand'], {'mean': 0.1, 'users': 1})
        self.assertEqual(out['RQ3']['loyal_3+']['users'], 1)
        self.assertEqual(out['RQ1']['main']['model'], {'mean': 0.1, 'users': 4})


if __name__ == '__main__':
    unittest.main()
