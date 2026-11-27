"""Graph variants for the KG + GNN graph check (docs/kg-gnn-graph-check-plan.md).

- On KG_V1, SchemaHeteroGNN equals the accepted VectorHeteroGNN: same parameter names,
  order and values, the same masked losses, and the same 3-epoch training trajectory.
- NO_METADATA has no category or brand edges and keeps the KG-v1 initial user and
  product embeddings.
- KG_V2_C adds Attribute and InstrumentFamily nodes for warm products only; a product
  outside the training warm pool gets no edge. The builder takes no held-out input.
"""

import unittest

import torch

from scripts.differentiable_models import build_hetero_graph
from scripts.gpu_ready_parity import synthetic
from scripts.gpu_runtime import environment_fingerprint
from scripts.graph_variants import DESIGNS, KG_V1, KG_V2_C, NO_METADATA, SchemaHeteroGNN, build_variant_graph
from scripts.vector_trainer import VectorTrainer, fixture_rng
from scripts.vectorized_models import VectorHeteroGNN

CPU = torch.device('cpu')
FINGERPRINT = environment_fingerprint(CPU)


def trainer(model, targets, seed):
    return VectorTrainer(model, targets, rng=fixture_rng(seed), batch_size=8,
                         validation_frequency=1, fingerprint=FINGERPRINT)


def kg_v2_inputs(products):
    products = sorted(products)
    brands = {p: f'brand {i % 3}' for i, p in enumerate(products)}
    attributes = {p: [f'color=c{i % 2}'] + (['connector=xlr'] if i % 4 == 0 else []) for i, p in enumerate(products)}
    roles = {p: ({'guitar'}, set()) if i % 5 == 0 else (set(), {'guitar', 'drums'} if i % 2 else set())
             for i, p in enumerate(products)}
    return brands, attributes, roles


class KGV1EquivalenceTests(unittest.TestCase):
    def test_parameters_equal_the_accepted_model(self):
        for seed in (1, 42):
            context, cats, brands, _ = synthetic(seed)
            old = VectorHeteroGNN(build_hetero_graph(context, cats, brands), seed, CPU)
            new = SchemaHeteroGNN(build_variant_graph(KG_V1, context, cats, brands), seed, CPU)
            old_p, new_p = list(old.named_parameters()), list(new.named_parameters())
            self.assertEqual([n for n, _ in old_p], [n for n, _ in new_p])
            for (name, a), (_, b) in zip(old_p, new_p):
                self.assertTrue(torch.equal(a, b), name)

    def test_training_trajectory_equals_the_accepted_model(self):
        for condition in ('all_ratings', 'rating_ge_4'):
            context, cats, brands, targets = synthetic(7, condition)
            runs = []
            for model in (VectorHeteroGNN(build_hetero_graph(context, cats, brands), 7, CPU),
                          SchemaHeteroGNN(build_variant_graph(KG_V1, context, cats, brands), 7, CPU)):
                t = trainer(model, targets, 7)
                logs = [t.train_epoch() for _ in range(3)]
                runs.append(([[s['total_loss'] for s in log['losses']] for log in logs],
                             [log['score'] for log in logs], t._parameters(),
                             t.validation_report['per_user_results']))
            (old_loss, old_score, old_params, old_users), (new_loss, new_score, new_params, new_users) = runs
            self.assertEqual(old_loss, new_loss)
            self.assertEqual(old_score, new_score)
            self.assertEqual(old_users, new_users)
            for name in old_params:
                self.assertTrue(torch.equal(old_params[name], new_params[name]), name)


class NoMetadataTests(unittest.TestCase):
    def test_no_metadata_edges_and_kg_v1_start(self):
        context, cats, brands, _ = synthetic(3)
        graph = build_variant_graph(NO_METADATA, context)
        for rel in ('belongs_to', 'contains_product', 'has_brand', 'brand_of', 'category_child_of',
                    'category_parent_of'):
            self.assertEqual(graph.edges[rel], set(), rel)
        self.assertEqual(graph.node_ids['CategoryPath'], [])
        self.assertEqual(graph.node_ids['Brand'], [])
        bare = dict(SchemaHeteroGNN(graph, 3, CPU).named_parameters())
        full = dict(SchemaHeteroGNN(build_variant_graph(KG_V1, context, cats, brands), 3, CPU).named_parameters())
        self.assertEqual(bare.keys(), full.keys())
        for name in ('user_embeddings', 'product_embeddings'):
            self.assertTrue(torch.equal(bare[name], full[name]), name)

    def test_refuses_metadata(self):
        context, cats, brands, _ = synthetic(3)
        with self.assertRaises(ValueError):
            build_variant_graph(NO_METADATA, context, cats, brands)

    def test_trains(self):
        context, _, _, targets = synthetic(4)
        t = trainer(SchemaHeteroGNN(build_variant_graph(NO_METADATA, context), 4, CPU), targets, 4)
        before = {n: p.detach().clone() for n, p in t.model.named_parameters()}
        t.train_epoch()
        self.assertFalse(torch.equal(before['user_embeddings'], t.model.user_embeddings))


class KGV2CTests(unittest.TestCase):
    def build(self, seed=5, condition='rating_ge_4', with_cold=True):
        context, cats, _, targets = synthetic(seed, condition)
        products = set(context.sorted_warm_items) | ({'cold-product'} if with_cold else set())
        brands, attributes, roles = kg_v2_inputs(products)
        return build_variant_graph(KG_V2_C, context, cats, kg_v2_brands=brands, attributes=attributes,
                                   roles=roles), context, targets

    def test_new_nodes_and_edges_use_warm_products_only(self):
        graph, context, _ = self.build()
        warm = set(context.sorted_warm_items)
        self.assertEqual(graph.node_ids['InstrumentFamily'], ['f:drums', 'f:guitar'])
        self.assertIn('a:connector=xlr', graph.node_ids['Attribute'])
        for rel in ('has_attribute', 'is_family', 'serves_family', 'has_brand'):
            self.assertTrue(graph.edges[rel], rel)
            self.assertTrue({p for p, _ in graph.edges[rel]} <= warm, rel)
        for fwd, rev in (('has_attribute', 'attribute_of'), ('is_family', 'family_of'),
                         ('serves_family', 'served_by')):
            self.assertEqual(graph.edges[rev], {(d, s) for s, d in graph.edges[fwd]})
        self.assertTrue(all(b.startswith('b:brand ') for b in graph.node_ids['Brand']))

    def test_a_product_that_is_a_family_serves_none_in_the_graph(self):
        graph, _, _ = self.build()
        self.assertFalse({p for p, _ in graph.edges['is_family']} & {p for p, _ in graph.edges['serves_family']})

    def test_trains_and_messages_reach_products(self):
        graph, _, targets = self.build(with_cold=False)
        model = SchemaHeteroGNN(graph, 5, CPU)
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        trainer(model, targets, 5).train_epoch()
        for name in ('attribute_embeddings', 'family_embeddings', 'relation_weights_l0.attribute_of',
                     'relation_weights_l0.served_by'):
            self.assertFalse(torch.equal(before[name], dict(model.named_parameters())[name]), name)

    def test_brand_must_not_be_kg_v1(self):
        context, cats, brands, _ = synthetic(5)
        with self.assertRaises(ValueError):
            build_variant_graph(KG_V2_C, context, cats, brands)


class KGV3AccessoryTests(unittest.TestCase):
    def test_kg_v3_accessory_edges_are_paired_without_double_counting(self):
        from scripts.graph_variants import KG_V3, build_variant_graph
        context, cats, _, _ = synthetic(5)
        warm = list(context.sorted_warm_items)
        accessory_for = {(warm[0], warm[1]), (warm[2], warm[1])}
        has_accessory = {(warm[1], warm[0]), (warm[1], warm[2])}
        brands, attributes, roles = kg_v2_inputs(warm)
        series = {warm[0]: 's:series1', warm[1]: 's:series1'}
        graph = build_variant_graph(
            KG_V3, context, cats, kg_v2_brands=brands, attributes=attributes,
            roles=roles, series=series, accessory_for=accessory_for, has_accessory=has_accessory
        )
        self.assertIn('accessory_for', graph.edges)
        self.assertIn('has_accessory', graph.edges)
        self.assertEqual(graph.edges['has_accessory'], {(dst, src) for src, dst in graph.edges['accessory_for']})
        self.assertEqual(len(graph.edges['accessory_for']), 2)
        self.assertEqual(len(graph.edges['has_accessory']), 2)
        self.assertEqual(set(graph.edges.keys()), set(KG_V3.relation_types.keys()))


if __name__ == '__main__':
    unittest.main()


class DesignTests(unittest.TestCase):
    """Overfit check designs (docs/kg-gnn-overfit-check-plan.md)."""

    def test_designs_start_from_the_frozen_embeddings_and_drop_only_the_matrices(self):
        context, _, _, _ = synthetic(6)
        graph = build_variant_graph(NO_METADATA, context)
        frozen = dict(SchemaHeteroGNN(graph, 6, CPU).named_parameters())
        for name, design in DESIGNS.items():
            with self.subTest(name):
                params = dict(SchemaHeteroGNN(graph, 6, CPU, design).named_parameters())
                if design.matrices:
                    self.assertEqual(list(params), list(frozen))
                else:
                    self.assertEqual(sorted(params), sorted(n for n in frozen if n.endswith('_embeddings')))
                for n, p in params.items():
                    self.assertTrue(torch.equal(p, frozen[n]), n)

    def test_frozen_design_is_the_default_model(self):
        context, _, _, targets = synthetic(7)
        runs = []
        for model in (SchemaHeteroGNN(build_variant_graph(NO_METADATA, context), 7, CPU),
                      SchemaHeteroGNN(build_variant_graph(NO_METADATA, context), 7, CPU, DESIGNS['frozen'])):
            t = trainer(model, targets, 7)
            losses = [[s['total_loss'] for s in t.train_epoch()['losses']] for _ in range(2)]
            runs.append((losses, t._parameters()))
        self.assertEqual(runs[0][0], runs[1][0])
        for name, value in runs[0][1].items():
            self.assertTrue(torch.equal(value, runs[1][1][name]), name)

    def test_each_design_changes_the_output_and_trains(self):
        context, _, _, targets = synthetic(8)
        graph = build_variant_graph(NO_METADATA, context)
        outputs = {}
        for name, design in DESIGNS.items():
            model = SchemaHeteroGNN(graph, 8, CPU, design)
            with torch.no_grad():
                outputs[name] = model.representations()[1]
            t = trainer(model, targets, 8)
            before = t.model.product_embeddings.detach().clone()
            t.train_epoch()
            self.assertFalse(torch.equal(before, t.model.product_embeddings), name)
        names = list(outputs)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(torch.equal(outputs[a], outputs[b]), (a, b))
