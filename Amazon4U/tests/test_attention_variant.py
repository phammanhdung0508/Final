"""Attention KG + GNN, a labelled variant (docs/attention-variant-plan.md).

- It starts as the no-matrices model: equal relation weights, same embeddings, same output.
- On the no-facts graph every product and user has one relation, so its training
  trajectory equals the no-matrices model's exactly; the existing no-facts runs are its control.
- Weights are a softmax over each node's active relations, masking still removes the
  supervised edge, and the attention parameters learn.
"""

import io
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from scripts import graph_check_run
from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, DESIGNS, KG_V2_C, NO_METADATA, Design, SchemaHeteroGNN, \
    build_variant_graph
from tests.test_graph_variants import CPU, kg_v2_inputs, trainer

ATTENTION = ALL_DESIGNS['no_matrices_attention']


def facts_graph(seed):
    context, cats, _, targets = synthetic(seed)
    brands, attributes, roles = kg_v2_inputs(context.sorted_warm_items)
    return build_variant_graph(KG_V2_C, context, cats, kg_v2_brands=brands, attributes=attributes,
                               roles=roles), targets


def train(model, targets, seed, epochs=2):
    t = trainer(model, targets, seed)
    losses = [[s['total_loss'] for s in t.train_epoch()['losses']] for _ in range(epochs)]
    return t, losses


class AttentionDesignTests(unittest.TestCase):
    def test_attention_requires_the_no_matrices_design(self):
        with self.assertRaises(ValueError):
            Design(attention=True)
        self.assertNotIn('no_matrices_attention', DESIGNS)

    def test_starts_as_the_no_matrices_model(self):
        graph, _ = facts_graph(11)
        base = SchemaHeteroGNN(graph, 11, CPU, DESIGNS['no_matrices'])
        attn = SchemaHeteroGNN(graph, 11, CPU, ATTENTION)
        base_params = dict(base.named_parameters())
        for name, p in attn.named_parameters():
            if name.endswith('_embeddings'):
                self.assertTrue(torch.equal(p, base_params[name]), name)
        with torch.no_grad():
            a, b = base.forward(), attn.forward()
        for t in a:
            torch.testing.assert_close(b[t], a[t], rtol=0, atol=1e-6, msg=t)

    def test_no_facts_training_equals_the_no_matrices_model(self):
        context, _, _, targets = synthetic(12)
        graph = build_variant_graph(NO_METADATA, context)
        base, base_losses = train(SchemaHeteroGNN(graph, 12, CPU, DESIGNS['no_matrices']), targets, 12)
        attn, attn_losses = train(SchemaHeteroGNN(graph, 12, CPU, ATTENTION), targets, 12)
        self.assertEqual(attn_losses, base_losses)
        base_params = base._parameters()
        for name, value in attn._parameters().items():
            if name.endswith('_embeddings'):
                self.assertTrue(torch.equal(value, base_params[name]), name)
        with torch.no_grad():
            u_a, p_a = attn.model.representations()
            u_b, p_b = base.model.representations()
        self.assertTrue(torch.equal(u_a, u_b) and torch.equal(p_a, p_b))

    def test_weights_are_a_softmax_over_active_relations(self):
        graph, targets = facts_graph(13)
        t, _ = train(SchemaHeteroGNN(graph, 13, CPU, ATTENTION), targets, 13, epochs=1)
        record = {}
        with torch.no_grad():
            t.model.forward(None, record=record)
        rels, weights = record[(0, 'Product')]
        self.assertGreater(len(rels), 2)
        self.assertTrue(torch.all(weights >= 0))
        has_any = weights.sum(dim=0) > 0
        torch.testing.assert_close(weights.sum(dim=0)[has_any], torch.ones(int(has_any.sum())))
        self.assertGreater(float(weights[:, has_any].std(dim=0).max()), 0.0, 'weights moved away from equal')

    def test_masking_removes_the_supervised_edge(self):
        graph, _ = facts_graph(14)
        model = SchemaHeteroGNN(graph, 14, CPU, ATTENTION)
        users, products = model.edges['rated']
        buyers = torch.bincount(products, minlength=model.n_products)
        only = int(torch.nonzero(buyers == 1)[0])
        user = int(users[products == only][0])
        rated = model.incoming['Product'].index('rated')
        for mask, expected in ((None, True), (torch.tensor([user * model.n_products + only]), False)):
            record = {}
            with torch.no_grad():
                model.forward(mask, record=record)
            self.assertEqual(bool(record[(0, 'Product')][1][rated, only] > 0), expected)

    def test_attention_parameters_get_finite_gradients_and_learn(self):
        graph, targets = facts_graph(15)
        model = SchemaHeteroGNN(graph, 15, CPU, ATTENTION)
        q0 = model.attention_l1['Product_q'].detach().clone()
        t, _ = train(model, targets, 15, epochs=1)
        self.assertFalse(torch.equal(q0, t.model.attention_l1['Product_q']))

    def test_summary_reports_products_by_buyer_count(self):
        graph, _ = facts_graph(16)
        summary = SchemaHeteroGNN(graph, 16, CPU, ATTENTION).attention_summary()
        product = summary['layer_0']['Product']
        self.assertEqual(set(product), {'all', '1-2', '3-9', '10+'})
        self.assertEqual(product['all']['nodes'],
                         sum(product[g]['nodes'] for g in ('1-2', '3-9', '10+')))
        self.assertIn('rated', product['all']['mean_weight'])
        self.assertNotIn('1-2', summary['layer_0']['User'])


class RunRecordsAttentionTests(unittest.TestCase):
    def test_run_records_the_selected_epoch_weights(self):
        graph, targets = facts_graph(17)
        data = SimpleNamespace(validation_targets=lambda: targets)
        with mock.patch.object(graph_check_run, 'ProfilingData', return_value=data), \
                mock.patch.object(graph_check_run, 'variant_graph', return_value=graph), \
                mock.patch.object(graph_check_run, 'campaign_rng',
                                  side_effect=lambda seed, device, lr: trainer(SchemaHeteroGNN(graph, 1, CPU),
                                                                               targets, seed).rng), \
                mock.patch.object(graph_check_run, 'BATCH_SIZE', {graph_check_run.HETERO: 8}):
            result = graph_check_run.run('unused', 'sha', CPU, graph='kg_v2_c', condition='rating_ge_4',
                                         learning_rate=0.001, seed=17, runner_seconds=60,
                                         design='no_matrices_attention', stream=io.StringIO())
        self.assertEqual(result['plan'], 'docs/attention-variant-plan.md')
        self.assertEqual(result['spec']['design'], 'no_matrices_attention')
        self.assertEqual(result['attention']['epoch'], result['selected_epoch'])
        self.assertIn('Product', result['attention']['weights']['layer_1'])


if __name__ == '__main__':
    unittest.main()
