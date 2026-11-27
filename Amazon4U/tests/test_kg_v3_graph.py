import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from scripts import kg_v3_graph
from scripts.kg_v3_graph import (accessory_rows, accessory_values, brand_key, check_coherency, fact_rows, fact_sharing,
                                 group_lift, hand_check_tables, measures, owner_groups, resolve_brands, rough_variants,
                                 series_of, thresholds)

GUITAR = 'c:["Musical Instruments","Guitars"]'
LEAF = 'c:["Musical Instruments","Guitars","Electric Guitars"]'
STANDS = 'c:["Musical Instruments","Stands"]'


class BrandResolution(unittest.TestCase):
    def test_suffix_case_and_punctuation_variants_join_the_largest_name(self):
        brands = {'p1': 'Fender', 'p2': 'Fender', 'p3': 'Fender Musical Instruments Corp.', 'p4': 'Pro-Tec',
                  'p5': 'Pro Tec', 'p6': 'Pro Tec'}
        canonical, merges = resolve_brands(brands, {})
        self.assertEqual(canonical['Fender Musical Instruments Corp.'], 'Fender')
        self.assertEqual(canonical['Pro-Tec'], 'Pro Tec')
        self.assertEqual({m['rule'] for m in merges}, {'suffix'})

    def test_prefix_needs_descriptor_words_and_a_shared_leaf(self):
        brands = {'a': 'Gator', 'b': 'Gator', 'c': 'Gator Frameworks', 'd': 'Boss', 'e': 'Boss Audio Systems',
                  'f': 'Hercules', 'g': 'Hercules Stands'}
        leaves = {'a': STANDS, 'c': STANDS, 'd': LEAF, 'e': LEAF, 'f': LEAF, 'g': STANDS}
        canonical, merges = resolve_brands(brands, leaves)
        self.assertEqual(canonical['Gator Frameworks'], 'Gator')
        self.assertEqual(canonical['Boss Audio Systems'], 'Boss Audio Systems')
        self.assertEqual(canonical['Hercules Stands'], 'Hercules Stands')
        self.assertEqual(merges, [{'name': 'Gator Frameworks', 'into': 'Gator', 'products': 1, 'rule': 'prefix'}])

    def test_prefix_merge_keeps_shorter_base_name_even_if_longer_has_more_products(self):
        brands = {
            'h1': 'Hohner',
            'h2': 'Hohner Accordions', 'h3': 'Hohner Accordions', 'h4': 'Hohner Accordions',
            'g1': 'Gretsch',
            'g2': 'Gretsch Guitars', 'g3': 'Gretsch Guitars',
            'm1': 'Meinl',
            'm2': 'Meinl Percussion', 'm3': 'Meinl Percussion',
        }
        leaves = {
            'h1': LEAF, 'h2': LEAF, 'h3': LEAF, 'h4': LEAF,
            'g1': LEAF, 'g2': LEAF, 'g3': LEAF,
            'm1': LEAF, 'm2': LEAF, 'm3': LEAF,
        }
        canonical, merges = resolve_brands(brands, leaves)
        self.assertEqual(canonical['Hohner Accordions'], 'Hohner')
        self.assertEqual(canonical['Hohner'], 'Hohner')
        self.assertEqual(canonical['Gretsch Guitars'], 'Gretsch')
        self.assertEqual(canonical['Gretsch'], 'Gretsch')
        self.assertEqual(canonical['Meinl Percussion'], 'Meinl')
        self.assertEqual(canonical['Meinl'], 'Meinl')

    def test_role_notes_stripped_from_brand_names(self):
        brands = {'p1': 'Hal Leonard', 'p2': 'Hal Leonard', 'p3': 'Hal Leonard Corp. (Author)',
                  'p4': 'Pink Floyd (Artist)'}
        canonical, merges = resolve_brands(brands, {})
        self.assertEqual(canonical['Hal Leonard Corp. (Author)'], 'Hal Leonard')
        self.assertEqual(canonical['Pink Floyd (Artist)'], 'Pink Floyd')

    def test_role_stripped_merge_is_labeled_role_note(self):
        brands = {'p1': 'Pink Floyd', 'p2': 'Pink Floyd (Artist)'}
        canonical, merges = resolve_brands(brands, {})
        self.assertEqual(canonical['Pink Floyd (Artist)'], 'Pink Floyd')
        self.assertEqual(merges, [{'name': 'Pink Floyd (Artist)', 'into': 'Pink Floyd', 'products': 1, 'rule': 'role_note'}])

    def test_compound_role_note_and_company_suffix_merge_is_labeled_role_note(self):
        brands = {'p1': 'Hal Leonard', 'p2': 'Hal Leonard', 'p3': 'Hal Leonard Corp. (Author)'}
        canonical, merges = resolve_brands(brands, {})
        self.assertEqual(canonical['Hal Leonard Corp. (Author)'], 'Hal Leonard')
        self.assertEqual(merges, [{'name': 'Hal Leonard Corp. (Author)', 'into': 'Hal Leonard', 'products': 1, 'rule': 'role_note'}])

    def test_role_stripped_prefix_merge_keeps_prefix_rule_label(self):
        brands = {'p1': 'Meinl', 'p2': 'Meinl Percussion (Artist)'}
        leaves = {'p1': LEAF, 'p2': LEAF}
        canonical, merges = resolve_brands(brands, leaves)
        self.assertEqual(canonical['Meinl Percussion (Artist)'], 'Meinl')
        self.assertEqual(merges, [{'name': 'Meinl Percussion (Artist)', 'into': 'Meinl', 'products': 1, 'rule': 'prefix'}])

    def test_alias_joins_a_missed_variant(self):
        canonical, merges = resolve_brands({'a': 'JIM DUNLOP', 'b': 'JIM DUNLOP', 'c': 'Dunlop'}, {})
        self.assertEqual(canonical['Dunlop'], 'JIM DUNLOP')
        self.assertEqual(merges[0]['rule'], 'alias')

    def test_company_words_only_drop_at_the_end(self):
        self.assertEqual(brand_key('Ernie Ball Music Man'), 'ernieballmusicman')
        self.assertEqual(brand_key("D'Addario"), 'daddario')
        self.assertEqual(brand_key('Music'), 'music')

    def test_a_hyphen_joined_company_word_still_drops(self):
        canonical, _ = resolve_brands({'a': 'Vio Music', 'b': 'Vio Music', 'c': 'Vio-Music'}, {})
        self.assertEqual(canonical['Vio-Music'], 'Vio Music')
        self.assertEqual(rough_variants(['Vio Music', 'Vio-Music', 'Other']), [['Vio Music', 'Vio-Music']])

    def test_prefix_merge_does_not_depend_on_the_hash_seed(self):
        code = ("import json; from scripts.kg_v3_graph import resolve_brands; L='c:'+json.dumps(['Musical Instruments','Mics']);"
                "b={'a':'Mosky','b':'Moskyaudio','c':'Mosky Audio'}; print(sorted(resolve_brands(b,dict.fromkeys(b,L))[0].items()))")
        outputs = {subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                                  env={**os.environ, 'PYTHONHASHSEED': seed}).stdout for seed in map(str, range(8))}
        self.assertEqual(len(outputs), 1)
        self.assertIn("('Moskyaudio', 'Mosky')", outputs.pop())

    def test_rough_rule_counts_groups_of_names(self):
        self.assertEqual(rough_variants(['Casio', 'Casio Inc.', 'Yamaha']), [['Casio', 'Casio Inc.']])


class Series(unittest.TestCase):
    def test_first_model_code_letters_within_the_brand(self):
        self.assertEqual(series_of("D'Addario EXL110 Electric Guitar Strings", "D'Addario"), 'daddario:exl')
        self.assertEqual(series_of('Yamaha PSR-E243 61-Key Keyboard', 'Yamaha'), 'yamaha:psre')
        self.assertEqual(series_of('Shure SM58 Microphone', 'Shure'), 'shure:sm')

    def test_codes_after_for_or_with_lowercase_words_and_company_prefixes_are_skipped(self):
        self.assertIsNone(series_of('Shure A2WS Windscreen Compatible with SM58', 'Shure'))
        self.assertIsNone(series_of('Windscreen for Shure SM58', 'Generic Co'))
        self.assertIsNone(series_of('Dunlop Primetone Guitar Pick-3 Pack', 'JIM DUNLOP'))
        self.assertIsNone(series_of('Latin Percussion LP016 Shaker', 'Latin Percussion'))
        self.assertIsNone(series_of('SE Electronics SE2200 Microphone', 'SE Electronics'))
        self.assertEqual(series_of('Samson LS50P Speaker Stands', 'Samson'), 'samson:ls')

    def test_units_short_codes_and_unbranded_products_have_no_series(self):
        self.assertIsNone(series_of('Cable 10ft XLR3 USB2 connector', 'Hosa'))
        self.assertIsNone(series_of('Yamaha P-45 Piano', 'Yamaha'))
        self.assertIsNone(series_of('Shure SM58', None))

    def test_standards_part_numbers_and_catalogue_prefixes_have_no_series(self):
        self.assertIsNone(series_of('Donner DMX512 Wireless Receiver', 'Donner'))
        self.assertIsNone(series_of('OPPSK 36LEDs IP65 Waterproof Light Bar', 'OPPSK'))
        self.assertIsNone(series_of('HQRP TA4F Mini Connector Cable', 'HQRP'))
        self.assertIsNone(series_of('JLD Bridge Pins (#AN3695)', 'JLD'))
        self.assertIsNone(series_of('Vandoren CR1025 Bb Clarinet Reeds', 'Vandoren'))
        self.assertEqual(series_of('IYV IP-350 Electric Guitar', 'IYV'), 'iyv:ip')
        self.assertEqual(series_of('Remo TA-5210-00 Tambourine', 'Remo'), 'remo:ta')


class FactRows(unittest.TestCase):
    def build(self):
        products = ['a', 'b', 'c', 'd']
        brands = {'a': 'Shure', 'b': 'Shure Inc.', 'c': 'Epiphone', 'd': 'Gibson'}
        categories = {'a': [GUITAR, LEAF], 'b': [GUITAR, LEAF], 'c': [GUITAR, LEAF], 'd': [GUITAR]}
        titles = {'a': 'Shure SM58', 'b': 'Shure SM57', 'c': 'Epiphone LP100', 'd': 'Gibson LP200'}
        roles = {'c': ({'electric guitar'}, set())}
        return products, fact_rows(products, brands, {'a': ['color=black']}, roles, categories, titles)

    def test_rows_hold_leaf_category_merged_brand_series_and_owner(self):
        _, (rows, merges) = self.build()
        self.assertIn(('a', 'category', LEAF), rows)
        self.assertNotIn(('a', 'category', GUITAR), rows)
        self.assertIn(('d', 'category', GUITAR), rows)
        self.assertIn(('b', 'brand', 'Shure'), rows)
        self.assertIn(('a', 'series', 'shure:sm / Guitars > Electric Guitars'), rows)
        self.assertIn(('b', 'series', 'shure:sm / Guitars > Electric Guitars'), rows)
        self.assertNotIn('series', {r for s, r, _ in rows if s in ('c', 'd')})
        self.assertIn(('Epiphone', 'brand_parent', 'Gibson'), rows)
        self.assertIn(('c', 'is_family', 'electric guitar'), rows)
        self.assertEqual(len(merges), 1)

    def test_a_code_used_across_three_leaf_categories_is_a_catalogue_prefix(self):
        leaves = [f'c:["Musical Instruments","L{i}"]' for i in range(3)]
        products = ['a', 'b', 'c', 'd']
        categories = {'a': [leaves[0]], 'b': [leaves[0]], 'c': [leaves[1]], 'd': [leaves[2]]}
        titles = {p: f'Kmise MI0{i}' for i, p in enumerate(products, 1)}
        rows, _ = fact_rows(products, {p: 'Kmise' for p in products}, {}, {}, categories, titles)
        self.assertNotIn('series', {r for _, r, _ in rows})
        rows, _ = fact_rows(products[:3], {p: 'Kmise' for p in products}, {}, {}, categories, titles)
        self.assertEqual({s for s, r, _ in rows if r == 'series'}, {'a', 'b'})

    def test_equal_leaf_names_under_different_parents_are_different_series(self):
        bass = 'c:["Musical Instruments","Bass Guitars","Combo Amps"]'
        guitar = 'c:["Musical Instruments","Guitars","Combo Amps"]'
        categories = {'a': [bass], 'b': [bass], 'c': [guitar], 'd': [guitar]}
        titles = {p: f'Behringer LX{i} Amp' for i, p in enumerate('abcd')}
        rows, _ = fact_rows(list('abcd'), dict.fromkeys('abcd', 'Behringer'), {}, {}, categories, titles)
        series = {s: v for s, r, v in rows if r == 'series'}
        self.assertEqual(series['a'], 'behringer:lx / Bass Guitars > Combo Amps')
        self.assertNotEqual(series['a'], series['c'])

    def test_series_hand_check_takes_one_pair_per_series(self):
        rows = [(f'p{i}', 'series', 'big') for i in range(30)] + [('q1', 'series', 'small'), ('q2', 'series', 'small')]
        table = hand_check_tables(rows, [], {})
        self.assertEqual(len(table['series'].splitlines()), 4)
        self.assertNotIn('brand_parent', table)

    def test_coherent_rows_pass_and_broken_rows_are_counted(self):
        products, (rows, _) = self.build()
        self.assertEqual(check_coherency(rows, products), {})
        broken = rows + [('zz', 'brand', 'Shure'), ('a', 'category', 'Guitars'), ('NoSuch', 'brand_parent', 'Gibson')]
        self.assertEqual(check_coherency(broken, products), {
            'bad_category_id': 1, 'parent_link_from_unknown_brand': 1, 'unknown_product': 1,
            'products_with_several_categories': 1})

    def test_measures_compare_category_links_and_brand_linkability(self):
        m = measures(['a', 'b', 'c'], {'a': [GUITAR, LEAF], 'b': [GUITAR]}, {'a': 'X', 'b': 'X', 'c': 'Y'},
                     {'a'}, set())
        self.assertEqual(m['category_links_per_categorised_product'], 1.5)
        self.assertEqual(m['largest_category_node'], GUITAR)
        self.assertAlmostEqual(m['largest_category_node_product_share'], 2 / 3)
        self.assertEqual(m['brand_nodes_with_two_or_more_products_share'], 0.5)


class Thresholds(unittest.TestCase):
    def measure(self, **change):
        m = {'rough_rule_brand_variant_groups': 1, 'max_category_links_per_product': 1,
             'largest_category_node_product_share': 0.03, 'brand_nodes_with_two_or_more_products_share': 0.5,
             'share_with_category': 0.9, 'share_with_brand': 0.9, 'share_with_attribute': 0.7, 'share_with_family': 0.4}
        return {**m, **change}

    def test_every_threshold_can_fail(self):
        before = self.measure(brand_nodes_with_two_or_more_products_share=0.48)
        self.assertTrue(all(thresholds(before, self.measure(), {}).values()))
        failing = {'brand_name_variants_at_most_10': {'rough_rule_brand_variant_groups': 11},
                   'one_category_link_per_categorised_product': {'max_category_links_per_product': 2},
                   'largest_category_node_at_most_half': {'largest_category_node_product_share': 0.6},
                   'brands_with_two_or_more_products_share_higher': {'brand_nodes_with_two_or_more_products_share': 0.48},
                   'attribute_completeness_not_lower': {'share_with_attribute': 0.6}}
        for name, change in failing.items():
            checks = thresholds(before, self.measure(**change), {})
            self.assertEqual([k for k, ok in checks.items() if not ok], [name])
        self.assertFalse(thresholds(before, self.measure(), {'unknown_product': 1})['coherency'])


class Build(unittest.TestCase):
    def args(self, root, **extra):
        return SimpleNamespace(data='d', manifest_sha256='x', meta='m', facts='f', accessory=None,
                               out=str(Path(root) / 'graph'), report=str(Path(root) / 'report'), **extra)

    def test_an_existing_output_or_report_directory_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            args = self.args(root)
            Path(args.report).mkdir()
            with mock.patch.object(kg_v3_graph, 'load_inputs') as load:
                with self.assertRaises(SystemExit):
                    kg_v3_graph.run(args)
                load.assert_not_called()

    def test_only_the_training_split_is_parsed(self):
        read = []
        rows = [('u', 'p1', 5.0, 1)]
        with mock.patch('scripts.profiling_data.verify_dataset', return_value={'category': 'MI'}), \
                mock.patch('scripts.profiling_data._read_split', side_effect=lambda p: read.append(p.name) or rows), \
                mock.patch('pyarrow.parquet.read_table') as table:
            table.return_value.to_pylist.side_effect = [[{'node_id': 'p:p1'}], [{'source': 'p:p1', 'target': 'c:x'}]]
            data = kg_v3_graph.load_training('d', 'x')
        self.assertEqual(read, ['MI.train.csv'])
        self.assertEqual(data.product_categories, {'p1': ['c:x']})

    def test_accessory_links_outside_the_training_catalogue_are_refused(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'accepted.jsonl'
            path.write_text(json.dumps({'source': 'a', 'target': 'zz'}) + '\n')
            with self.assertRaises(SystemExit):
                accessory_rows(path, {'a', 'b'})
            path.write_text(json.dumps({'source': 'a', 'target': 'b'}) + '\n')
            self.assertEqual(accessory_rows(path, {'a', 'b'}), [('a', 'accessory_for', 'b'), ('b', 'has_accessory', 'a')])


class Linkability(unittest.TestCase):
    def test_a_product_counts_when_some_fact_node_holds_another_product(self):
        facts = {'brand': {'a': ['X'], 'b': ['X'], 'c': ['Y']},
                 'series': {'c': ['s1'], 'd': ['s1']}}
        self.assertEqual(fact_sharing(['a', 'b', 'c', 'd', 'e'], facts),
                         {'all_relations': 0.8, 'brand': 0.4, 'series': 0.4})

    def test_equal_values_in_different_relations_are_different_nodes(self):
        facts = {'brand': {'a': ['X']}, 'series': {'b': ['X']}}
        self.assertEqual(fact_sharing(['a', 'b'], facts)['all_relations'], 0.0)


class Accessory(unittest.TestCase):
    def test_accessory_rows_emits_both_forward_and_backward_links(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'accepted.jsonl'
            path.write_text(json.dumps({'source': 'a', 'target': 'b', 'status': 'accepted'}) + '\n')
            rows = accessory_rows(path, {'a', 'b'})
            self.assertEqual(rows, [('a', 'accessory_for', 'b'), ('b', 'has_accessory', 'a')])

    def test_coherency_fails_when_accessory_for_lacks_has_accessory_inverse(self):
        rows = [('a', 'accessory_for', 'b')]
        problems = check_coherency(rows, ['a', 'b'])
        self.assertEqual(problems.get('unmatched_accessory_bijection'), 1)

    def test_coherency_passes_when_accessory_for_and_has_accessory_match_exactly(self):
        rows = [('a', 'accessory_for', 'b'), ('b', 'has_accessory', 'a')]
        self.assertEqual(check_coherency(rows, ['a', 'b']), {})

    def test_linked_products_share_one_value_per_link(self):
        rows = [('a', 'accessory_for', 'b'), ('a', 'accessory_for', 'c'), ('d', 'brand', 'X')]
        values = accessory_values(rows)
        self.assertEqual(values, {'a': {'a>b', 'a>c'}, 'b': {'a>b'}, 'c': {'a>c'}})
        self.assertFalse(values['b'] & values['c'])

    def test_a_target_outside_the_catalogue_or_the_source_itself_is_incoherent(self):
        rows = [('a', 'accessory_for', 'zz'), ('b', 'accessory_for', 'b'), ('a', 'accessory_for', 'b')]
        self.assertEqual(check_coherency(rows, ['a', 'b']),
                         {'bad_accessory_target': 2, 'unmatched_accessory_bijection': 3})


class OwnerLift(unittest.TestCase):
    def test_only_another_brand_of_the_same_owner_counts(self):
        rows = [('a', 'brand', 'Epiphone'), ('b', 'brand', 'Gibson'), ('c', 'brand', 'Epiphone'),
                ('d', 'brand', 'Other'), ('Epiphone', 'brand_parent', 'Gibson')]
        groups, brand = owner_groups(rows)
        self.assertEqual(groups, {'a': 'Gibson', 'b': 'Gibson', 'c': 'Gibson'})
        weights = {'b': 1, 'c': 1, 'd': 2}
        stats = group_lift([(['a'], 'b'), (['a'], 'c'), (['d'], 'b')], groups, brand, weights, draws=200)
        self.assertEqual(stats['events_with_history_value'], 2)
        self.assertEqual(stats['linked_rate'], 0.5)


class LoadGraphInputs(unittest.TestCase):
    def test_graph_table_becomes_variant_graph_inputs(self):
        import hashlib

        import pyarrow as pa
        import pyarrow.parquet as pq

        rows = [('a', 'category', 'c:["M"]'), ('a', 'brand', 'Shure'), ('a', 'attribute', 'color=black'),
                ('a', 'is_family', 'guitar'), ('b', 'serves_family', 'guitar'), ('a', 'series', 'shure:sm / M'),
                ('b', 'accessory_for', 'a'), ('a', 'has_accessory', 'b')]
        with tempfile.TemporaryDirectory() as root:
            table = Path(root) / kg_v3_graph.TABLE
            pq.write_table(pa.table({k: [r[i] for r in rows] for i, k in enumerate(('subject', 'relation', 'value'))}),
                           table)
            manifest = Path(root) / kg_v3_graph.MANIFEST
            manifest.write_text(json.dumps({'table_sha256': hashlib.sha256(table.read_bytes()).hexdigest()}))
            inputs, _ = kg_v3_graph.load_graph_inputs(root)
            manifest.write_text(json.dumps({'table_sha256': '0' * 64}))
            with self.assertRaises(SystemExit):
                kg_v3_graph.load_graph_inputs(root)
        self.assertEqual(inputs['product_categories'], {'a': ['c:["M"]']})
        self.assertEqual(inputs['kg_v2_brands'], {'a': 'Shure'})
        self.assertEqual(inputs['attributes'], {'a': ['color=black']})
        self.assertEqual(inputs['roles'], {'a': (('guitar',), ()), 'b': ((), ('guitar',))})
        self.assertEqual(inputs['series'], {'a': 'shure:sm / M'})
        self.assertEqual(inputs['accessory_for'], {('b', 'a')})
        self.assertEqual(inputs['has_accessory'], {('a', 'b')})


if __name__ == '__main__':
    unittest.main()
