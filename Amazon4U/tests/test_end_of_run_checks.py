"""End-of-run checks on the selected model (scripts/end_of_run_checks.py)."""

import unittest

import torch

from scripts.end_of_run_checks import end_of_run_checks
from scripts.epoch_diagnostics import EpochDiagnostics
from scripts.graph_variants import ROUND3_DESIGNS, SchemaHeteroGNN
from scripts.vectorized_evaluation import evaluate_model
from scripts.vectorized_models import LOSSES
from tests.test_graph_variants import CPU
from tests.test_time_variant import facts_graph


class FactsModel(unittest.TestCase):
    def setUp(self):
        self.graph, self.targets = facts_graph(7)
        self.model = SchemaHeteroGNN(self.graph, 7, CPU, ROUND3_DESIGNS['buyers_full_weight'],
                                     loss=LOSSES['softmax_dot'])
        self.diagnostics = EpochDiagnostics(self.graph.context, self.targets, self.graph.users, self.graph.products)
        with torch.no_grad():
            self.selected = evaluate_model(self.model, self.targets, chunk_users=1024)

    def test_each_present_fact_type_then_all_facts_then_length(self):
        out = end_of_run_checks(self.model, self.targets, self.selected, self.diagnostics)
        present = {name for name, rels in (('brand', 'has_brand'), ('category', 'belongs_to'),
                                           ('attribute', 'has_attribute'), ('family', 'is_family'))
                   if len(self.model.edges[rels][0])}
        self.assertEqual(set(out), {f'without_{n}' for n in present} | {'without_all_facts', 'product_length_off'})
        for name, check in out.items():
            with self.subTest(name):
                self.assertEqual(check['minus_selected']['users'], len(self.selected['per_user_results']))
                self.assertAlmostEqual(check['minus_selected']['mean_difference'],
                                       check['NDCG@10'] - self.selected['overall_metrics']['NDCG@10'], places=9)
        self.assertNotIn('has_brand', out['without_attribute']['relations'])

    def test_the_model_is_left_as_found(self):
        edges = dict(self.model.edges)
        end_of_run_checks(self.model, self.targets, self.selected, self.diagnostics)
        self.assertEqual(set(self.model.edges), set(edges))
        for r in edges:
            self.assertTrue(torch.equal(self.model.edges[r][0], edges[r][0]), r)
        self.assertNotIn('representations', vars(self.model))
        with torch.no_grad():
            again = evaluate_model(self.model, self.targets, chunk_users=1024)
        self.assertEqual(again['overall_metrics'], self.selected['overall_metrics'])

    def test_switching_off_all_facts_changes_the_scores(self):
        out = end_of_run_checks(self.model, self.targets, self.selected, self.diagnostics)
        with torch.no_grad():
            full = self.model.representations()[1]
        self.assertGreater(len(out['without_all_facts']['relations']), 2)
        self.assertTrue(torch.isfinite(full).all())
        self.assertNotEqual(out['without_all_facts']['minus_selected']['ci95'], [0.0, 0.0])


if __name__ == '__main__':
    unittest.main()
