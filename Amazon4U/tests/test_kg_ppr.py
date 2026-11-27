import json
import unittest

import torch

from scripts.kg_ppr import LINK_TYPES, PURCHASE, Walk, relation_weights, step_count

TYPES = {'rated': ('User', 'Product'), 'rated_by': ('Product', 'User'),
         'has_brand': ('Product', 'Brand'), 'brand_of': ('Brand', 'Product')}


def tiny(brand_weight=1.0):
    """u bought a; a and b share brand B."""
    nodes = {'User': ['u'], 'Product': ['a', 'b'], 'Brand': ['b:B']}
    edges = {'rated': {('u', 'a')}, 'rated_by': {('a', 'u')},
             'has_brand': {('a', 'b:B'), ('b', 'b:B')}, 'brand_of': {('b:B', 'a'), ('b:B', 'b')}}
    weights = {'rated': 1.0, 'rated_by': 1.0, 'has_brand': brand_weight, 'brand_of': brand_weight}
    return Walk(nodes, edges, TYPES, weights)


class StepCount(unittest.TestCase):
    def test_plan_step_counts(self):
        self.assertEqual([step_count(a) for a in (0.15, 0.3, 0.5)], [43, 20, 10])


class WalkMatrix(unittest.TestCase):
    def test_rows_sum_to_one_for_nodes_with_links(self):
        walk = tiny(brand_weight=2.0)
        sums = walk.transition_t.to_dense().sum(dim=0)
        self.assertTrue(torch.allclose(sums, torch.ones(4)))

    def test_hand_worked_two_steps(self):
        # P: u->a 1; a->u 1/2, a->B 1/2; b->B 1; B->a 1/2, B->b 1/2. alpha 0.5, two steps:
        # r1 = .5u + .5a; r2 = .5u + .5(.5a + .5(.5u + .5B)) = .625u + .25a + .125B.
        r = tiny().rank(['u'], alpha=0.5, steps=2)
        node = tiny().index
        self.assertAlmostEqual(float(r[node[('User', 'u')], 0]), 0.625)
        self.assertAlmostEqual(float(r[node[('Product', 'a')], 0]), 0.25)
        self.assertAlmostEqual(float(r[node[('Brand', 'b:B')], 0]), 0.125)
        self.assertAlmostEqual(float(r[node[('Product', 'b')], 0]), 0.0)

    def test_planned_steps_match_the_exact_solution(self):
        walk = tiny()
        p = walk.transition_t.to_dense().T.double()
        e = torch.zeros(4, dtype=torch.float64)
        e[walk.index[('User', 'u')]] = 1
        exact = 0.3 * e @ torch.linalg.inv(torch.eye(4, dtype=torch.float64) - 0.7 * p)
        r = walk.rank(['u'], alpha=0.3, steps=step_count(0.3))[:, 0].double()
        self.assertLess(float((r - exact).abs().sum()), 1e-3)

    def test_fact_weight_changes_only_fact_links(self):
        light, heavy = tiny(0.5).transition_t.to_dense().T, tiny(2.0).transition_t.to_dense().T
        node = tiny().index
        u, a, b, brand = (node[k] for k in (('User', 'u'), ('Product', 'a'), ('Product', 'b'), ('Brand', 'b:B')))
        self.assertEqual(float(light[u, a]), float(heavy[u, a]))
        self.assertEqual(float(light[brand, a]), float(heavy[brand, a]))
        self.assertAlmostEqual(float(light[a, u]), 1 / 1.5)
        self.assertAlmostEqual(float(heavy[a, u]), 1 / 3)

    def test_zero_fact_weight_equals_a_purchases_only_graph(self):
        nodes = {'User': ['u'], 'Product': ['a', 'b'], 'Brand': ['b:B']}
        purchases_only = Walk(nodes, {'rated': {('u', 'a')}, 'rated_by': {('a', 'u')}, 'has_brand': set(),
                                      'brand_of': set()}, TYPES, {'rated': 1, 'rated_by': 1, 'has_brand': 1, 'brand_of': 1})
        self.assertTrue(torch.equal(tiny(0.0).rank(['u'], 0.15, 43), purchases_only.rank(['u'], 0.15, 43)))

    def test_product_scores_follow_product_order(self):
        walk = tiny()
        scores = walk.product_scores(['u'], 0.5, 2)
        self.assertEqual(scores.shape, (1, 2))
        self.assertAlmostEqual(float(scores[0, 0]), 0.25)

    def test_float64_walk_matches_float32_closely(self):
        nodes = {'User': ['u'], 'Product': ['a', 'b'], 'Brand': ['b:B']}
        edges = {'rated': {('u', 'a')}, 'rated_by': {('a', 'u')},
                 'has_brand': {('a', 'b:B'), ('b', 'b:B')}, 'brand_of': {('b:B', 'a'), ('b:B', 'b')}}
        weights = {k: 1.0 for k in TYPES}
        double = Walk(nodes, edges, TYPES, weights, dtype=torch.float64).product_scores(['u'], 0.15, 43)
        self.assertEqual(double.dtype, torch.float64)
        self.assertTrue(torch.allclose(double.float(), tiny().product_scores(['u'], 0.15, 43), atol=1e-6))

    def test_deterministic(self):
        self.assertTrue(torch.equal(tiny().rank(['u'], 0.15, 43), tiny().rank(['u'], 0.15, 43)))

    def test_dropped_node_loses_every_link(self):
        nodes = {'User': ['u'], 'Product': ['a', 'b'], 'Brand': ['b:B']}
        edges = {'rated': {('u', 'a')}, 'rated_by': {('a', 'u')},
                 'has_brand': {('a', 'b:B'), ('b', 'b:B')}, 'brand_of': {('b:B', 'a'), ('b:B', 'b')}}
        walk = Walk(nodes, edges, TYPES, {k: 1.0 for k in TYPES}, drop={('Brand', 'b:B')})
        self.assertEqual(float(walk.product_scores(['u'], 0.15, 43)[0, 1]), 0.0)


class Weights(unittest.TestCase):
    def test_purchase_links_weigh_one_and_facts_weigh_w(self):
        weights = relation_weights(['rated', 'rated_by', 'has_brand', 'accessory_for'], 2.0)
        self.assertEqual(weights, {'rated': 1.0, 'rated_by': 1.0, 'has_brand': 2.0, 'accessory_for': 2.0})

    def test_removing_a_link_type_zeroes_both_directions_only(self):
        weights = relation_weights(['rated', 'rated_by', 'has_brand', 'brand_of', 'accessory_for', 'has_accessory'],
                                   1.0, without=('accessory',))
        self.assertEqual(weights, {'rated': 1.0, 'rated_by': 1.0, 'has_brand': 1.0, 'brand_of': 1.0,
                                   'accessory_for': 0.0, 'has_accessory': 0.0})

    def test_removing_several_link_types_zeroes_each(self):
        weights = relation_weights(['rated', 'has_brand', 'in_series', 'series_contains', 'has_accessory'],
                                   2.0, without=('series', 'accessory'))
        self.assertEqual(weights, {'rated': 1.0, 'has_brand': 2.0, 'in_series': 0.0, 'series_contains': 0.0,
                                   'has_accessory': 0.0})

    def test_link_types_cover_every_fact_relation_once(self):
        from scripts.graph_variants import KG_V3
        grouped = [r for rels in LINK_TYPES.values() for r in rels]
        self.assertEqual(len(grouped), len(set(grouped)))
        self.assertEqual(set(grouped) | set(PURCHASE), set(KG_V3.relation_types))


class LowRatedLinks(unittest.TestCase):
    def test_rating_ge_4_graph_has_no_low_rated_purchase(self):
        from scripts.graph_variants import KG_V3, build_variant_graph
        from scripts.recommendation_evaluation import TrainingContext
        context = TrainingContext([('u1', 'p1', 5.0), ('u1', 'p2', 2.0), ('u2', 'p2', 4.0), ('u2', 'p1', 4.0)],
                                  condition='rating_ge_4')
        graph = build_variant_graph(KG_V3, context, {}, kg_v2_brands={}, attributes={}, roles={})
        self.assertNotIn(('u1', 'p2'), graph.edges['rated'])
        self.assertIn(('u1', 'p1'), graph.edges['rated'])


class Runner(unittest.TestCase):
    def test_grid_order_and_exact_ties_keep_the_first(self):
        from scripts.kg_ppr_validation import choose, grid
        with_facts, no_facts = grid()
        self.assertEqual(with_facts[:4], [(0.15, 0.5), (0.15, 1), (0.15, 2), (0.3, 0.5)])
        self.assertEqual(no_facts, [(0.15, 0), (0.3, 0), (0.5, 0)])
        ndcg = {s: 0.1 for s in with_facts}
        ndcg[(0.3, 1)] = ndcg[(0.5, 2)] = 0.2
        self.assertEqual(choose(with_facts, ndcg), (0.3, 1))

    def test_link_type_rule_keeps_a_type_whose_removal_hurts_in_one_condition(self):
        from scripts.kg_ppr_validation import keep_link_types
        upper = {'all_ratings': {'brand': -0.0004, 'family': 0.0001, 'series': 0.0002, 'accessory': 0.0005},
                 'rating_ge_4': {'brand': -0.0005, 'family': -0.00001, 'series': 0.0, 'accessory': 0.0003}}
        self.assertEqual(keep_link_types(upper), (['brand', 'family'], ['accessory', 'series']))

    def test_link_type_rule_gives_the_recorded_step_3_decision(self):
        import json
        from pathlib import Path

        from scripts.kg_ppr_validation import keep_link_types
        report = Path(__file__).resolve().parents[1] / 'data/reports/kg-only-ppr-v1/validation.json'
        if not report.exists():
            report = Path(__file__).resolve().parents[4] / 'data/reports/kg-only-ppr-v1/validation.json'
        if not report.exists():
            self.skipTest('step 3 report not on disk')
        step3 = json.loads(report.read_text())
        upper = {c: {t: v['intervals'][f'without {t} - KG-only']['NDCG@10']['ci95'][1] for t in LINK_TYPES}
                 for c, v in step3['conditions'].items()}
        self.assertEqual(keep_link_types(upper), (step3['link_types_kept'], step3['link_types_dropped']))


class Coverage(unittest.TestCase):
    def test_coverage_counts_distinct_products_in_each_top_k_over_the_warm_pool(self):
        from scripts.report_extras import catalog_coverage
        tops = [['a', 'b', 'c', 'd', 'e', 'f'], ['a', 'g'], ['b', 'a', 'h']]
        self.assertEqual(catalog_coverage(tops, 10, cutoffs=(1, 2, 5)),
                         {'CatalogCoverage@1': 0.2, 'CatalogCoverage@2': 0.3, 'CatalogCoverage@5': 0.7})


class Parts(unittest.TestCase):
    def test_a_part_is_written_whole_and_never_overwritten(self):
        import tempfile
        from pathlib import Path

        from scripts.kg_ppr_validation import Parts as Store
        with tempfile.TemporaryDirectory() as root:
            store = Store(root, {'code_sha256': 'x'})
            store.put('all_ratings', 'a0.3-w2', {'overall_metrics': {'NDCG@10': 0.1}})
            self.assertEqual(store.get('all_ratings', 'a0.3-w2')['overall_metrics'], {'NDCG@10': 0.1})
            with self.assertRaises(FileExistsError):
                store.put('all_ratings', 'a0.3-w2', {'overall_metrics': {}})
            self.assertEqual([p.name for p in (Path(root) / 'parts/all_ratings').iterdir()], ['a0.3-w2.json'])
            with self.assertRaises(SystemExit):
                Store(root, {'code_sha256': 'y'}).get('all_ratings', 'a0.3-w2')

    def test_code_fingerprint_covers_the_evaluator_and_graph_code(self):
        from scripts.kg_ppr_validation import code_sha256
        _, modules = code_sha256()
        for name in ('scripts.kg_ppr', 'scripts.kg_ppr_validation', 'scripts.graph_variants', 'scripts.kg_v3_graph',
                     'scripts.vectorized_evaluation', 'scripts.recommendation_evaluation'):
            self.assertIn(name, modules)



class RunnerImportsAndReport(unittest.TestCase):
    def test_runner_does_not_load_duckdb(self):
        import subprocess
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        out = subprocess.run([sys.executable, '-c', 'import sys, scripts.kg_ppr_validation; print("duckdb" in sys.modules)'],
                             cwd=root, capture_output=True, text=True, check=True)
        self.assertEqual(out.stdout.strip(), 'False')

    def test_a_crash_while_writing_the_report_leaves_no_report(self):
        import tempfile
        from pathlib import Path
        from unittest import mock

        from scripts import kg_ppr_validation
        with tempfile.TemporaryDirectory() as root:
            argv = ['--data', 'd', '--manifest-sha256', 'x', '--graph', 'g', '--recorded', 'r', '--out', root]
            with mock.patch.object(kg_ppr_validation, 'run', return_value={'ok': 1, 'bad': object()}):
                with self.assertRaises(TypeError):
                    kg_ppr_validation.main(argv)
            self.assertEqual(list(Path(root).iterdir()), [])
            with mock.patch.object(kg_ppr_validation, 'run', return_value={'ok': 1}):
                kg_ppr_validation.main(argv)
            self.assertEqual(json.loads((Path(root) / 'validation.json').read_text()), {'ok': 1})



DRIVER = """
import json, sys
opened = []
sys.addaudithook(lambda event, args: opened.append(str(args[0])) if event == 'open' else None)
from scripts import kg_ppr_validation
common = sys.argv[2:]
kg_ppr_validation.main(common + ['--out', sys.argv[1] + '/step3'])
kg_ppr_validation.main(common + ['--out', sys.argv[1] + '/final', '--final-from', sys.argv[1] + '/step3'])
print(json.dumps(opened))
"""


class EndToEnd(unittest.TestCase):
    """The whole runner, grid then final mode, on a tiny staged dataset."""

    def setUp(self):
        import hashlib
        import tempfile
        from pathlib import Path

        import pyarrow as pa
        import pyarrow.parquet as pq
        from test_profiling_data import TRAIN, VALID, _csv, _kg_root

        from scripts.popularity import evaluate_popularity
        from scripts.profiling_data import CONDITIONS, MANIFEST_NAME, ProfilingData, _sha256, stage_dataset
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        tmp = self.tmp = Path(self._tmp.name)
        splits = tmp / 'splits'
        splits.mkdir()
        _csv(splits / 'Musical_Instruments.train.csv', TRAIN)
        _csv(splits / 'Musical_Instruments.valid.csv', VALID)
        _csv(splits / 'Musical_Instruments.test.csv', VALID)
        self.data = tmp / 'dataset'
        stage_dataset(_kg_root(tmp), splits, self.data)
        self.sha = _sha256(self.data / MANIFEST_NAME)
        graph = tmp / 'graph'
        graph.mkdir()
        rows = [('p1', 'category', 'c:["Instruments","Guitars"]'), ('p2', 'category', 'c:["Instruments"]'),
                ('p3', 'category', 'c:["Accessories"]'), ('p1', 'brand', 'Acme'), ('p2', 'brand', 'Acme'),
                ('p1', 'attribute', 'color=black'), ('p3', 'attribute', 'color=black'),
                ('p1', 'is_family', 'guitar'), ('p3', 'serves_family', 'guitar'),
                ('p1', 'series', 'acme:x'), ('p2', 'series', 'acme:x'),
                ('p3', 'accessory_for', 'p1'), ('p1', 'has_accessory', 'p3')]
        table = graph / 'graph-facts.parquet'
        pq.write_table(pa.table({k: [r[i] for r in rows] for i, k in enumerate(('subject', 'relation', 'value'))}),
                       table)
        (graph / 'graph-facts-manifest.json').write_text(json.dumps(
            {'table_sha256': hashlib.sha256(table.read_bytes()).hexdigest(), 'counts': {'rows': len(rows)}}))
        data = ProfilingData(self.data, self.sha)
        self.recorded = {'conditions': {c: {'Popularity': {'overall_metrics': evaluate_popularity(
            data.context(c), data.validation_targets())['overall_metrics']}} for c in CONDITIONS}}
        self.args = ['--data', str(self.data), '--manifest-sha256', self.sha, '--graph', str(graph),
                     '--recorded', str(self.write('recorded.json', self.recorded))]

    def write(self, name, obj):
        path = self.tmp / name
        path.write_text(json.dumps(obj))
        return path

    def test_both_modes_run_and_never_open_the_test_split(self):
        import subprocess
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        out = subprocess.run([sys.executable, '-c', DRIVER, str(self.tmp / 'runs'), *self.args],
                             cwd=root, capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr[-2000:])
        opened = json.loads(out.stdout.strip().splitlines()[-1])
        self.assertTrue(any(p.endswith('Musical_Instruments.valid.csv') for p in opened))
        self.assertTrue((self.tmp / 'splits/Musical_Instruments.test.csv').exists())
        self.assertEqual([p for p in opened if 'test.csv' in p], [])
        step3 = json.loads((self.tmp / 'runs/step3/validation.json').read_text())
        final = json.loads((self.tmp / 'runs/final/final.json').read_text())
        self.assertEqual(step3['root_category'], 'c:["Instruments"]')
        self.assertEqual(final['link_types_dropped'], step3['link_types_dropped'])
        for condition in step3['conditions']:
            self.assertTrue(final['conditions'][condition]['step3_chosen_setting_reproduced'])
        from scripts import report_extras
        report_extras.main(['--data', str(self.data), '--manifest-sha256', self.sha,
                            '--report', str(self.tmp / 'runs/final'), '--out', str(self.tmp / 'extras.json')])
        extras = json.loads((self.tmp / 'extras.json').read_text())
        for condition, methods in extras['conditions'].items():
            recorded = final['conditions'][condition]['kg_only']['overall_metrics']['CatalogCoverage@10']
            self.assertEqual(methods['KG-only']['coverage']['CatalogCoverage@10'], recorded)
            self.assertEqual(set(methods['Popularity']['coverage']),
                             {'CatalogCoverage@5', 'CatalogCoverage@10', 'CatalogCoverage@20'})
            self.assertIn('RQ1', methods['KG-only']['rq'])

    def test_a_test_split_file_in_the_dataset_stops_the_run(self):
        from scripts import kg_ppr_validation
        from scripts.profiling_data import ProfilingDataError
        (self.data / 'Musical_Instruments.test.csv').write_text('x')
        with self.assertRaisesRegex(ProfilingDataError, 'test-split'):
            kg_ppr_validation.main(self.args + ['--out', str(self.tmp / 'refused')])
        self.assertFalse((self.tmp / 'refused').exists())

    def test_popularity_mismatch_stops_before_any_setting_runs(self):
        from scripts import kg_ppr_validation
        self.recorded['conditions']['rating_ge_4']['Popularity']['overall_metrics']['NDCG@10'] = -1.0
        args = [a if not a.endswith('recorded.json') else str(self.write('recorded.json', self.recorded))
                for a in self.args]
        with self.assertRaisesRegex(RuntimeError, 'rating_ge_4: Popularity'):
            kg_ppr_validation.main(args + ['--out', str(self.tmp / 'stopped')])
        self.assertFalse((self.tmp / 'stopped/parts').exists())



class RetiredV2(unittest.TestCase):
    def test_v3_runners_load_no_retired_v2_module(self):
        import subprocess
        import sys
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        record = json.loads((root / 'configs/retire-v2-amendment.json').read_text())
        for entry in record['v3_entry_modules']:
            code = f'import json, sys, {entry}; print(json.dumps(sorted(sys.modules)))'
            out = subprocess.run([sys.executable, '-c', code], cwd=root, capture_output=True, text=True, check=True)
            loaded = set(json.loads(out.stdout))
            self.assertEqual(sorted(loaded & set(record['retired_modules'])), [], entry)


if __name__ == '__main__':
    unittest.main()
