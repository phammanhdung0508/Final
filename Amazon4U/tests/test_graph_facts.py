"""Graph facts table for KG + GNN on KG-v2 + C (docs/kg-gnn-graph-check-plan.md).

- Rows cover the given training products only and round-trip through the staged table.
- The loader refuses a wrong manifest SHA, a changed table, extra files and test files.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts import graph_facts

BRANDS = {'p1': 'Fender', 'p2': 'Kyser', 'cold': 'Other'}
ATTRS = {'p1': ['color=black', 'strings=6'], 'cold': ['color=red']}
ROLES = {'p1': ({'electric guitar'}, set()), 'p2': (set(), {'acoustic guitar', 'banjo'}),
         'cold': ({'drums'}, set())}


def stage(root, rows):
    root.mkdir()
    cols = list(zip(*rows))
    pq.write_table(pa.table({'parent_asin': list(cols[0]), 'relation': list(cols[1]), 'value': list(cols[2])}),
                   root / graph_facts.TABLE)
    manifest = {'schema_version': graph_facts.SCHEMA,
                'table_sha256': hashlib.sha256((root / graph_facts.TABLE).read_bytes()).hexdigest()}
    (root / graph_facts.MANIFEST).write_text(json.dumps(manifest))
    return hashlib.sha256((root / graph_facts.MANIFEST).read_bytes()).hexdigest()


class GraphFactsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.rows = graph_facts.fact_rows(BRANDS, ATTRS, ROLES, ['p1', 'p2'])
        self.root = self.tmp / 'facts'
        self.sha = stage(self.root, self.rows)

    def test_training_products_only(self):
        self.assertEqual({p for p, _, _ in self.rows}, {'p1', 'p2'})

    def test_round_trip(self):
        brands, attributes, roles = graph_facts.load(self.root, self.sha)
        self.assertEqual(brands, {'p1': 'Fender', 'p2': 'Kyser'})
        self.assertEqual({p: sorted(v) for p, v in attributes.items()}, {'p1': ['color=black', 'strings=6']})
        self.assertEqual(roles, {'p1': ({'electric guitar'}, set()), 'p2': (set(), {'acoustic guitar', 'banjo'})})

    def test_refuses_wrong_manifest_sha(self):
        with self.assertRaises(ValueError):
            graph_facts.load(self.root, '0' * 64)

    def test_refuses_changed_table(self):
        pq.write_table(pa.table({'parent_asin': ['p1'], 'relation': ['brand'], 'value': ['X']}),
                       self.root / graph_facts.TABLE)
        with self.assertRaises(ValueError):
            graph_facts.load(self.root, self.sha)

    def test_refuses_extra_and_test_files(self):
        for name in ('extra.csv', 'Musical_Instruments.test.csv'):
            (self.root / name).write_text('x')
            with self.assertRaises(ValueError):
                graph_facts.load(self.root, self.sha)
            (self.root / name).unlink()

    def test_build_refuses_test_split(self):
        with self.assertRaises(ValueError):
            graph_facts.build(self.root, '*.parquet', self.tmp / 'Musical_Instruments.test.csv', self.tmp / 'out')


if __name__ == '__main__':
    unittest.main()
