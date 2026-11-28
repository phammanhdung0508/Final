"""Step 4 KG + GNN runner on the v3 graph (docs/protocol-v3-amendment-proposal.md, Draft 6 step 4).

`graph_check_run --graph kg_v3` must train on the v3 graph table of record without the link
types Draft 5 dropped (series, accessory), and must load no retired v2 module.
"""

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts import graph_check_run, kg_v3_graph
from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import KG_V3

ROOT = Path(__file__).resolve().parents[1]
DATA_SHA = 'd' * 64


def write_table(root, rows, dataset_sha=DATA_SHA):
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = Path(root) / kg_v3_graph.TABLE
    pq.write_table(pa.table({k: [r[i] for r in rows] for i, k in enumerate(('subject', 'relation', 'value'))}), table)
    manifest = Path(root) / kg_v3_graph.MANIFEST
    manifest.write_text(json.dumps({'table_sha256': hashlib.sha256(table.read_bytes()).hexdigest(),
                                    'dataset_manifest_sha256': dataset_sha}))
    return hashlib.sha256(manifest.read_bytes()).hexdigest()


class V3Graph(unittest.TestCase):
    def setUp(self):
        context, _, _, _ = synthetic(5)
        a, b = context.sorted_warm_items[:2]
        self.data = SimpleNamespace(context=lambda condition: context, train=[])
        self.rows = [(a, 'category', 'c:["Music"]'), (a, 'brand', 'Shure'), (a, 'attribute', 'color=black'),
                     (a, 'is_family', 'guitar'), (b, 'serves_family', 'guitar'), (a, 'series', 'shure:sm'),
                     (b, 'series', 'shure:sm'), (b, 'accessory_for', a), (a, 'has_accessory', b)]
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.sha = write_table(self.tmp.name, self.rows)

    def build(self, sha=None, dataset_sha=DATA_SHA):
        return graph_check_run.variant_graph(self.data, 'kg_v3', 'all_ratings', self.tmp.name, sha or self.sha,
                                             manifest_sha256=dataset_sha)

    def test_kg_v3_builds_the_v3_schema_without_the_dropped_link_types(self):
        vg = self.build()
        self.assertIs(vg.schema, KG_V3)
        kept = {r: len(e) for r, e in vg.edges.items()
                if r in ('has_attribute', 'is_family', 'serves_family', 'has_brand', 'belongs_to')}
        self.assertEqual(kept, {'has_attribute': 1, 'is_family': 1, 'serves_family': 1, 'has_brand': 1,
                                'belongs_to': 1})
        for rel in ('in_series', 'series_contains', 'accessory_for', 'has_accessory'):
            self.assertEqual(vg.edges[rel], set(), rel)
        self.assertEqual(vg.node_ids['Series'], [])

    def test_kg_v3_refuses_a_graph_manifest_other_than_the_pinned_one(self):
        with self.assertRaisesRegex(ValueError, 'pinned SHA-256'):
            self.build(sha='0' * 64)

    def test_kg_v3_refuses_a_graph_built_from_another_dataset(self):
        with self.assertRaisesRegex(ValueError, 'another dataset'):
            self.build(dataset_sha='e' * 64)

    def test_unknown_graph_names_are_refused_not_built_as_kg_v1(self):
        with self.assertRaises(ValueError):
            graph_check_run.variant_graph(self.data, 'kg_v4', 'all_ratings')

    def test_no_matrices_model_trains_on_the_v3_graph_with_no_series_nodes(self):
        from scripts.graph_variants import DESIGNS, SchemaHeteroGNN
        from tests.test_graph_variants import CPU, trainer
        targets = synthetic(5)[3]
        t = trainer(SchemaHeteroGNN(self.build(), 3, CPU, DESIGNS['no_matrices']), targets, 3)
        before = t.model.family_embeddings.detach().clone()
        t.train_epoch()
        self.assertTrue(math.isfinite(t.validation_report['overall_metrics']['NDCG@10']))
        self.assertFalse(torch.equal(before, t.model.family_embeddings.detach()))

    def test_runner_accepts_kg_v3(self):
        self.assertIn('kg_v3', graph_check_run.GRAPHS)


class RetiredV2(unittest.TestCase):
    def test_runner_loads_no_retired_v2_module(self):
        retired = json.loads((ROOT / 'configs/retire-v2-amendment.json').read_text())['retired_modules']
        code = 'import json, sys, scripts.graph_check_run; print(json.dumps(sorted(sys.modules)))'
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
        self.assertEqual(sorted(set(json.loads(out.stdout)) & set(retired)), [])


if __name__ == '__main__':
    unittest.main()
