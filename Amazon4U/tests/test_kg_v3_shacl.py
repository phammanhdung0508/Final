import json
import unittest
from pathlib import Path

from scripts.kg_v3_shacl import A4U, ID, SCHEMA, triples

CAT = 'c:["Musical Instruments","Guitars"]'
ROOT = 'c:["Musical Instruments"]'


def build(rows, training=('a', 'b')):
    return triples(rows, set(training), [ROOT, CAT], [(CAT, ROOT)], ['guitar'])


class Export(unittest.TestCase):
    def test_facts_map_to_schema_org_where_it_fits(self):
        lines = build([('a', 'brand', 'Shure'), ('a', 'category', CAT), ('a', 'accessory_for', 'b')])
        self.assertIn(f'<{ID}product/a> <{SCHEMA}brand> <{ID}brand/Shure> .', lines)
        self.assertIn(f'<{ID}product/a> <{SCHEMA}isAccessoryOrSparePartFor> <{ID}product/b> .', lines)
        self.assertTrue(any(f'<{SCHEMA}category>' in line and line.startswith(f'<{ID}product/a>') for line in lines))

    def test_training_tree_and_families_come_from_their_own_sources(self):
        lines = build([('a', 'is_family', 'guitar'), ('z', 'is_family', 'kazoo')], training=['a'])
        self.assertIn(f'<{ID}product/a> <{A4U}inTraining> "true"^^<http://www.w3.org/2001/XMLSchema#boolean> .', lines)
        self.assertFalse(any(line.startswith(f'<{ID}product/z> <{A4U}inTraining>') for line in lines))
        self.assertIn(f'<{ID}family/guitar> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{A4U}InstrumentFamily> .',
                      lines)
        self.assertFalse(any(line.startswith(f'<{ID}family/kazoo> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type>')
                             for line in lines))

    def test_accessory_targets_are_products_and_sources_link_to_themselves(self):
        lines = build([('a', 'accessory_for', 'b')])
        self.assertIn(f'<{ID}product/b> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{A4U}Product> .', lines)
        self.assertIn(f'<{ID}product/a> <{A4U}self> <{ID}product/a> .', lines)

    def test_has_accessory_maps_to_a4u_has_accessory_and_target_is_product(self):
        lines = build([('b', 'has_accessory', 'a')])
        self.assertIn(f'<{ID}product/b> <{A4U}hasAccessory> <{ID}product/a> .', lines)
        self.assertIn(f'<{ID}product/a> <http://www.w3.org/1999/02/22-rdf-syntax-ns#type> <{A4U}Product> .', lines)
        self.assertIn(f'<{ID}product/b> <{A4U}self> <{ID}product/b> .', lines)

    def test_shacl_shapes_declare_has_accessory_property(self):
        shapes = Path('configs/kg-v3-shacl-shapes.ttl').read_text()
        self.assertIn('a4u:hasAccessory', shapes)

    def test_attributes_are_escaped_literals_and_unknown_relations_keep_their_name(self):
        lines = build([('a', 'attribute', 'size="4/4"'), ('a', 'colour', 'blue')])
        self.assertIn(f'<{ID}product/a> <{A4U}attribute> "size=\\"4/4\\""^^<http://www.w3.org/2001/XMLSchema#string> .',
                      lines)
        self.assertIn(f'<{ID}product/a> <{A4U}colour> <{ID}value/blue> .', lines)

    def test_shacl_shapes_declare_accessory_reciprocity_shape(self):
        shapes = Path('configs/kg-v3-shacl-shapes.ttl').read_text()
        self.assertIn('a4u:AccessoryReciprocityShape', shapes)

    def test_planted_fixture_names_one_expected_violation_per_planted_row_group(self):
        fixture = json.loads(Path('tests/fixtures/kg_v3_shacl_planted.json').read_text())
        self.assertEqual(len(fixture['expected']), 11)
        self.assertNotIn('ZZP08', fixture['training'])
        self.assertIn('ZZP11', [r[0] for r in fixture['expected']])


if __name__ == '__main__':
    unittest.main()
