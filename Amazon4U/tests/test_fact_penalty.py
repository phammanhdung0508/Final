"""The fact-table penalty (docs/kg-gnn-v3-negatives-plan.md): model loss and runner option.

With the penalty on, each batch loss gains `FACT_PENALTY` times the mean squared row norm
over every fact table's rows. With it off, the loss is exactly the step 4 loss.
"""

import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from scripts import graph_check_run
from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import DESIGNS, KG_V3, NO_METADATA, SchemaHeteroGNN, build_variant_graph
from scripts.vector_trainer import VectorTrainer, fixture_rng
from tests.test_graph_variants import FINGERPRINT, kg_v2_inputs
from tests.test_weighted_negatives import run_on_fixture

CPU = torch.device('cpu')
DESIGN = DESIGNS['no_matrices']
FACT_TABLES = ('category_embeddings', 'brand_embeddings', 'attribute_embeddings', 'family_embeddings',
               'series_embeddings')


def v3_graph():
    context, cats, _, _ = synthetic(5, 'all_ratings')
    brands, attributes, roles = kg_v2_inputs(context.sorted_warm_items)
    series = {p: f'brand {i % 3}:s' for i, p in enumerate(context.sorted_warm_items) if i % 2}
    return build_variant_graph(KG_V3, context, cats, kg_v2_brands=brands, attributes=attributes, roles=roles,
                               series=series)


def batch(model):
    t = VectorTrainer(model, [], rng=fixture_rng(5), batch_size=8, validation_frequency=1, fingerprint=FINGERPRINT)
    return [column[:16] for column in t.sample_epoch()[:3]]


class FactPenaltyLoss(unittest.TestCase):
    def test_total_loss_is_the_step_4_loss_plus_the_hand_computed_penalty(self):
        graph = v3_graph()
        off = SchemaHeteroGNN(graph, 5, CPU, DESIGN)
        on = SchemaHeteroGNN(graph, 5, CPU, DESIGN, fact_penalty=graph_check_run.FACT_PENALTY)
        b = batch(off)
        plain, penalized = off.compute_batch_loss(*b), on.compute_batch_loss(*b)
        rows = [row for name in FACT_TABLES for row in getattr(on, name).detach().double().tolist()]
        self.assertEqual(len(rows), sum(len(graph.node_ids[t]) for t in
                                        ('CategoryPath', 'Brand', 'Attribute', 'InstrumentFamily', 'Series')))
        self.assertGreater(len(graph.node_ids['Series']), 0)
        hand = 0.0015 * sum(sum(x * x for x in row) for row in rows) / len(rows)
        self.assertAlmostEqual(penalized['fact_penalty_loss'].item(), hand, places=7)
        self.assertAlmostEqual(penalized['total_loss'].item(), plain['total_loss'].item() + hand, places=6)
        for key in ('ranking_loss', 'reg_loss'):
            self.assertTrue(torch.equal(penalized[key], plain[key]), key)

    def test_the_penalty_reaches_fact_rows_only(self):
        graph = v3_graph()
        on = SchemaHeteroGNN(graph, 5, CPU, DESIGN, fact_penalty=0.0015)
        on.compute_batch_loss(*batch(on))['fact_penalty_loss'].backward()
        self.assertGreater(float(on.series_embeddings.grad.abs().sum()), 0)
        self.assertIsNone(on.user_embeddings.grad)

    def test_off_returns_exactly_the_step_4_loss_keys_and_values(self):
        graph = v3_graph()
        a, b = SchemaHeteroGNN(graph, 5, CPU, DESIGN), SchemaHeteroGNN(graph, 5, CPU, DESIGN, fact_penalty=None)
        x = batch(a)
        la, lb = a.compute_batch_loss(*x), b.compute_batch_loss(*x)
        self.assertEqual(set(la), {'total_loss', 'ranking_loss', 'reg_loss'})
        for key in la:
            self.assertTrue(torch.equal(la[key], lb[key]), key)

    def test_a_graph_without_fact_rows_is_refused(self):
        context = synthetic(5, 'all_ratings')[0]
        with self.assertRaisesRegex(ValueError, 'no fact rows'):
            SchemaHeteroGNN(build_variant_graph(NO_METADATA, context), 5, CPU, DESIGN, fact_penalty=0.0015)


class RunnerFactPenalty(unittest.TestCase):
    def test_spec_records_the_penalty_only_when_on_and_training_changes(self):
        off, on = run_on_fixture(v3_graph()), run_on_fixture(v3_graph(), fact_penalty=True)
        self.assertNotIn('fact_penalty', off['spec'])
        self.assertEqual(on['spec'], {**off['spec'], 'fact_penalty': 0.0015})
        self.assertGreater(on['epochs'][0]['mean_total_loss'], off['epochs'][0]['mean_total_loss'])

    def test_no_metadata_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'no fact rows'):
            run_on_fixture(fact_penalty=True)

    def test_combining_with_weighted_negatives_is_refused_before_any_data_loads(self):
        with mock.patch.object(graph_check_run, 'ProfilingData') as data, \
                self.assertRaisesRegex(ValueError, 'combining them is refused'):
            graph_check_run.run('unused', 'sha', CPU, graph='kg_v3', condition='all_ratings', learning_rate=0.0005,
                                seed=42, negatives='popularity_0.75', fact_penalty=True)
        data.assert_not_called()

    def test_cli_flag_reaches_the_run(self):
        result = {'status': 'run_complete', 'selected_epoch': 1, 'selected_validation': {'NDCG@10': 0.1}}
        for argv, want in (([], False), (['--fact-penalty'], True)):
            with self.subTest(argv), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(graph_check_run, 'run', return_value=result) as run, \
                    mock.patch('sys.stdout', io.StringIO()):
                graph_check_run.main(['--device', 'cpu', '--accelerator', 'none', '--data', 'd',
                                      '--manifest-sha256', 'sha', '--graph', 'kg_v3', '--condition', 'all_ratings',
                                      '--learning-rate', '0.0005', '--seed', '42',
                                      '--out', str(Path(tmp) / 'r.json'), *argv])
                self.assertIs(run.call_args.kwargs['fact_penalty'], want)


if __name__ == '__main__':
    unittest.main()
