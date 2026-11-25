import json
import tempfile
import unittest
from pathlib import Path

from scripts import accessory_links as al


def row(asin, title, brand=None, features='', description=''):
    return al.catalog_row(asin, title, features, description, brand, 'Leaf')


PIANO = row('B1', 'Yamaha P-45 88-Key Digital Piano', 'Yamaha')
PIANO2 = row('B2', 'Yamaha P-125 Digital Piano', 'Yamaha')
CASIO = row('B3', 'Casio PX-S1000 Digital Piano', 'Casio')
PEDAL = row('A1', 'Sustain Pedal for Yamaha P-45 and P125 Keyboards', 'Generic')
STRAP = row('A2', 'Black Leather Strap', 'Levy', features=['Soft leather for all guitars'])


def line(source, status, targets=()):
    return json.dumps({'source': source, 'status': status,
                       'targets': [{'target': t, 'evidence': e, 'confidence': 'high'} for t, e in targets]})


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.catalog = al.Catalog([PIANO, PIANO2, CASIO, PEDAL, STRAP])

    def test_model_names_match_with_or_without_joiners(self):
        self.assertEqual(al.tokens('P-45'), al.tokens('p45'))
        self.assertEqual([r['parent_asin'] for r in self.catalog.search('P125')], ['B2', 'A1'])
        self.assertEqual([r['parent_asin'] for r in self.catalog.search('px s1000')], [])
        self.assertEqual([r['parent_asin'] for r in self.catalog.search('PX-S1000')], ['B3'])

    def test_search_filters_brand_and_hides_purchase_data(self):
        hits = self.catalog.search('digital piano', brand='yamaha')
        self.assertEqual([r['parent_asin'] for r in hits], ['B2', 'B1'])
        self.assertEqual(set(hits[0]), {'parent_asin', 'title', 'brand', 'category'})

    def test_only_products_that_say_what_they_are_for_become_sources(self):
        self.assertTrue(al.is_source(PEDAL))
        self.assertFalse(al.is_source(STRAP))

    def test_export_refuses_existing_directory_and_writes_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'x'
            meta = {'A1': (PEDAL['title'], [], []), 'B1': (PIANO['title'], [], [])}
            counts = al.export(['B1', 'A1'], meta, {'A1': 'Generic'}, {}, out)
            self.assertEqual(counts, {'products': 2, 'sources': 1})
            self.assertEqual((out / 'sources.jsonl').read_text().strip(), '{"source": "A1"}')
            with self.assertRaises(FileExistsError):
                al.export(['B1'], meta, {}, {}, out)


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.catalog = al.Catalog([PIANO, PIANO2, CASIO, PEDAL, STRAP])
        self.sources = ['A1', 'A2']

    def run_review(self, lines):
        return al.review(self.catalog, self.sources, lines)

    def test_good_links_are_accepted(self):
        accepted, report, missing = self.run_review([
            line('A1', 'linked', [('B1', 'for Yamaha P-45'), ('B2', 'P125')]),
            line('A2', 'not_accessory')])
        self.assertEqual([a['target'] for a in accepted], ['B1', 'B2'])
        self.assertEqual(report['problems'], {})
        self.assertEqual(missing, [])

    def test_each_problem_is_counted_not_accepted(self):
        cases = {
            'evidence_not_in_source': [('B1', 'for Yamaha P-46')],
            'evidence_does_not_name_target': [('B3', 'for Yamaha P-45')],
            'unknown_target': [('ZZ', 'P-45')],
            'self_link': [('A1', 'Sustain Pedal')],
        }
        for problem, targets in cases.items():
            with self.subTest(problem):
                accepted, report, _ = self.run_review([line('A1', 'linked', targets)])
                self.assertEqual(accepted, [])
                self.assertEqual(report['problems'], {problem: 1})

    def test_sources_must_be_answered_once_with_a_consistent_status(self):
        _, report, missing = self.run_review([
            line('A1', 'no_target', [('B1', 'P-45')]), line('A1', 'no_target'), 'not json',
            line('B1', 'not_accessory')])
        self.assertEqual(report['problems'], {'status_target_mismatch': 1, 'duplicate_source': 1,
                                              'bad_json': 1, 'unknown_source': 1})
        self.assertEqual(missing, ['A2'])

    def test_hand_check_sample_is_fixed_by_seed(self):
        accepted, _, _ = self.run_review([line('A1', 'linked', [('B1', 'P-45'), ('B2', 'P125')])])
        first = al.hand_check_sample(accepted, self.catalog, size=1)
        self.assertEqual(first, al.hand_check_sample(accepted, self.catalog, size=1))
        self.assertEqual(len(first.strip().splitlines()), 3)


if __name__ == '__main__':
    unittest.main()
