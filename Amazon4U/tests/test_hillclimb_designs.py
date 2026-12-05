"""Hill-climb designs for KG + GNN (docs/kg-gnn-v3-hillclimb.md).

- Every existing design gives the outputs, losses and trained parameters it gave before the
  hill-climb switches existed (digests taken from the code before the change).
- `no_product_ids`: the product table starts and stays zero, products differ by their buyers
  and facts.
- `product_id_dropout`: training drops product ID rows from a private, seeded stream; scoring
  uses every row; the trainer's draws are untouched.
- `three_layers`: a third hop, and a batch's hidden purchases are invisible at every hop.
- A saved model of every design is rebuilt and re-scored by the runner.
"""

import hashlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from scripts import graph_check_run
from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ALL_DESIGNS, DESIGNS, HILLCLIMB_DESIGNS, NO_METADATA, ROUND2_DESIGNS, ROUND3_DESIGNS, ROUND5_DESIGNS, \
    ROUND6_DESIGNS, ROUND7_DESIGNS, ROUND8_DESIGNS, ROUND9_DESIGNS, ROUND10_DESIGNS, ROUND11_DESIGNS, Design, \
    SchemaHeteroGNN, build_variant_graph
from scripts.recommendation_evaluation import TrainingContext
from tests.test_graph_variants import CPU, trainer
from tests.test_time_variant import TimeMaskingTests, facts_graph, same_parameters

NO_MATRICES = DESIGNS['no_matrices']
NO_IDS, DROPOUT, THREE = (HILLCLIMB_DESIGNS[n] for n in ('no_product_ids', 'product_id_dropout', 'three_layers'))
# sha256 of `design_digest(name)`, from graph_variants.py before the hill-climb switches.
REFERENCE = {
    'frozen': '2ca3745c00c649a98a8858f2db6d9021644cf7546f56b69d1953fd3fe7740c90',
    'lightgcn_like': '3509c383499885fe9d9202dbfed1635e45b5e32d47a87c1a9b0c16d600d02817',
    'no_matrices': 'de604f5d24d9ec5753d18ea626f6f1fb72311b251bca9f6ec280092431475983',
    'no_matrices_attention': '9677b491e36d6effa48b1e4a4a0d816fce72f052b9b992db8a92a49c49b9aa8a',
    'no_matrices_no_relu': 'ee5b65b0dfe6b07f4fd6299fff727184df770240c4d8c332b3b14fc5c89e7b73',
    'no_matrices_time': '8bc4e1a102b188bda14584ad50d8d469c1d075369203b85f4342fb14a8f99492',
}
# The same, for the round 1 designs, from graph_variants.py before the round 2 scoring rules.
ROUND1_REFERENCE = {
    'no_product_ids': '571fec10402cb391c89b4bf77edb6e426c3bffc45b1c05d13f64688e1ae9ab4d',
    'product_id_dropout': '60724cd77d59cb759b3c644ef6cf5fb85f01df54f86a782d1361506b06273923',
    'three_layers': '8e2be5a88398c3a6e7aaf3070e9c9023de970679c02ff0972eda64e62c358150',
}


def design_digest(name, seed=21):
    """Forward outputs with and without a mask, one batch loss, and two epochs' losses and parameters."""
    graph, targets = facts_graph(seed)
    model = SchemaHeteroGNN(graph, seed, CPU, ALL_DESIGNS[name])
    h = hashlib.sha256()
    mask = torch.unique(model.edges['rated'][0][:7] * model.n_products + model.edges['rated'][1][:7])
    with torch.no_grad():
        for keys in (None, mask):
            out = model.forward(keys)
            for t in model.node_types:
                h.update(out[t].contiguous().numpy().tobytes())
    users, positives, negatives = (c[:16] for c in trainer(model, targets, seed).sample_epoch()[:3])
    loss = model.compute_batch_loss(users, positives, negatives)
    h.update(json.dumps({k: float(v.detach()) for k, v in sorted(loss.items())}).encode())
    t = trainer(model, targets, seed)
    h.update(json.dumps([[s['total_loss'] for s in t.train_epoch()['losses']] for _ in range(2)]).encode())
    for n, p in t._parameters().items():
        h.update(n.encode() + p.contiguous().numpy().tobytes())
    return h.hexdigest()


def train(design, seed=9, epochs=2):
    graph, targets = facts_graph(seed)
    t = trainer(SchemaHeteroGNN(graph, seed, CPU, design), targets, seed)
    return t, [[s['total_loss'] for s in t.train_epoch()['losses']] for _ in range(epochs)]


class DefaultsUnchanged(unittest.TestCase):
    def test_every_existing_design_reproduces_its_digest(self):
        self.assertEqual(set(REFERENCE), set(ALL_DESIGNS) - set(HILLCLIMB_DESIGNS) - set(ROUND2_DESIGNS) - set(ROUND3_DESIGNS)
                         - set(ROUND5_DESIGNS) - set(ROUND6_DESIGNS)
                         - set(ROUND7_DESIGNS) - set(ROUND8_DESIGNS) - set(ROUND9_DESIGNS) - set(ROUND10_DESIGNS) - set(ROUND11_DESIGNS))
        self.assertEqual(set(ROUND1_REFERENCE), set(HILLCLIMB_DESIGNS))
        for name, want in (REFERENCE | ROUND1_REFERENCE).items():
            with self.subTest(name):
                self.assertEqual(design_digest(name), want)

    def test_defaults_are_the_current_model(self):
        d = Design()
        self.assertEqual((d.product_ids, d.product_id_dropout, d.layers, d.scoring), (True, None, 2, 'user_vector'))


class HillclimbRegistry(unittest.TestCase):
    def test_three_designs_each_one_switch_off_no_matrices(self):
        self.assertEqual(HILLCLIMB_DESIGNS, {
            'no_product_ids': replace(NO_MATRICES, product_ids=False),
            'product_id_dropout': replace(NO_MATRICES, product_id_dropout=0.5),
            'three_layers': replace(NO_MATRICES, layers=3)})
        self.assertLessEqual(HILLCLIMB_DESIGNS.items(), ALL_DESIGNS.items())

    def test_invalid_combinations_are_refused(self):
        for kw in ({'product_id_dropout': 0.0}, {'product_id_dropout': 1.0}, {'product_id_dropout': -0.1},
                   {'product_id_dropout': 1.5}, {'product_id_dropout': 0.5, 'product_ids': False},
                   {'layers': 0}, {'layers': -1}):
            with self.subTest(kw), self.assertRaises(ValueError):
                Design(matrices=False, **kw)
        for kw in ({'layers': 3}, {'layers': 1}, {'matrices': False, 'attention': True, 'layers': 3}):
            with self.subTest(kw), self.assertRaisesRegex(ValueError, 'layers'):
                Design(**kw)

    def test_cli_accepts_the_new_designs(self):
        result = {'status': 'run_complete', 'selected_epoch': 1, 'selected_validation': {'NDCG@10': 0.1}}
        for name in HILLCLIMB_DESIGNS:
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(graph_check_run, 'run', return_value=result) as run, \
                    mock.patch('sys.stdout', io.StringIO()):
                graph_check_run.main(['--device', 'cpu', '--accelerator', 'none', '--data', 'd',
                                      '--manifest-sha256', 'sha', '--graph', 'kg_v3', '--condition', 'all_ratings',
                                      '--learning-rate', '0.0005', '--seed', '42', '--design', name,
                                      '--out', str(Path(tmp) / 'r.json')])
                self.assertEqual(run.call_args.kwargs['design'], name)


class NoProductIds(unittest.TestCase):
    def test_other_tables_start_as_no_matrices_and_products_start_at_zero(self):
        graph, _ = facts_graph(9)
        base = dict(SchemaHeteroGNN(graph, 9, CPU, NO_MATRICES).named_parameters())
        bare = dict(SchemaHeteroGNN(graph, 9, CPU, NO_IDS).named_parameters())
        self.assertEqual(list(bare), list(base))
        self.assertFalse(bare['product_embeddings'].requires_grad)
        self.assertEqual(float(bare['product_embeddings'].abs().sum()), 0.0)
        for name in base:
            if name != 'product_embeddings':
                self.assertTrue(torch.equal(bare[name], base[name]), name)

    def test_product_rows_stay_zero_after_training_and_products_still_differ(self):
        t, losses = train(NO_IDS)
        self.assertTrue(all(torch.isfinite(torch.tensor(e)).all() for e in losses))
        self.assertEqual(float(t.model.product_embeddings.abs().sum()), 0.0)
        self.assertIsNone(t.model.product_embeddings.grad)
        with torch.no_grad():
            products = t.model.representations()[1]
        self.assertEqual(len(torch.unique(products, dim=0)), len(products))


class ProductIdDropout(unittest.TestCase):
    def test_training_differs_from_no_dropout(self):
        self.assertNotEqual(train(DROPOUT)[1], train(NO_MATRICES)[1])

    def test_two_constructions_with_one_seed_train_identically(self):
        (a, la), (b, lb) = train(DROPOUT), train(DROPOUT)
        self.assertEqual(la, lb)
        pa, pb = a._parameters(), b._parameters()
        for name in pa:
            self.assertTrue(torch.equal(pa[name], pb[name]), name)

    def test_each_training_forward_draws_a_new_mask(self):
        graph, targets = facts_graph(9)
        model = SchemaHeteroGNN(graph, 9, CPU, DROPOUT)
        batch = [c[:16] for c in trainer(model, targets, 9).sample_epoch()[:3]]
        with torch.no_grad():
            first, second = (model.compute_batch_loss(*batch)['total_loss'] for _ in range(2))
        self.assertNotEqual(float(first), float(second))

    def test_scoring_equals_the_no_dropout_model_with_the_same_weights(self):
        t, _ = train(DROPOUT)
        graph, _ = facts_graph(9)
        plain = same_parameters(SchemaHeteroGNN(graph, 9, CPU, NO_MATRICES), t._parameters())
        with torch.no_grad():
            for a, b in zip(t.model.representations(), plain.representations()):
                self.assertTrue(torch.equal(a, b))

    def test_the_trainer_draws_the_same_triples(self):
        seen = {}
        for name, design in (('plain', NO_MATRICES), ('dropout', DROPOUT)):
            graph, targets = facts_graph(9)
            t = trainer(SchemaHeteroGNN(graph, 9, CPU, design), targets, 9)
            draws, original = [], t.sample_epoch
            t.sample_epoch = lambda: draws.append(original()) or draws[-1]
            for _ in range(2):
                t.train_epoch()
            seen[name] = [[c.tolist() for c in d[:3]] for d in draws]
        self.assertEqual(seen['plain'], seen['dropout'])


class ThreeLayers(unittest.TestCase):
    def test_a_third_hop_changes_the_output(self):
        graph, _ = facts_graph(9)
        two, three = SchemaHeteroGNN(graph, 9, CPU, NO_MATRICES), SchemaHeteroGNN(graph, 9, CPU, THREE)
        with torch.no_grad():
            self.assertFalse(torch.allclose(two.representations()[1], three.representations()[1]))

    def test_hiding_purchases_equals_a_graph_without_them_at_all_three_hops(self):
        records = [r[:3] for r in TimeMaskingTests.RECORDS]
        cases = {'one': [('u1', 'picks')], 'middle': [('u1', 'strings')], 'other user': [('u3', 'guitar')],
                 'several users': [('u1', 'picks'), ('u2', 'strings'), ('u3', 'picks')]}
        for name, hidden in cases.items():
            with self.subTest(name):
                full = SchemaHeteroGNN(build_variant_graph(NO_METADATA, TrainingContext(records)), 5, CPU, THREE)
                without = build_variant_graph(NO_METADATA, TrainingContext([r for r in records if r[:2] not in hidden]))
                without = same_parameters(SchemaHeteroGNN(without, 5, CPU, THREE), dict(full.named_parameters()))
                users, products = full.graph.node_to_idx['User'], full.graph.node_to_idx['Product']
                keys = torch.tensor([users[u] * full.n_products + products[p] for u, p in hidden])
                with torch.no_grad():
                    masked, expected, unmasked = full.forward(keys), without.forward(), full.forward()
                for t in expected:
                    torch.testing.assert_close(masked[t], expected[t], rtol=0, atol=1e-6)
                self.assertFalse(torch.allclose(masked['Product'], unmasked['Product']))


def run_and_rescore(name):
    """`graph_check_run.run` with a saved model on a synthetic graph, then `rescore` of that model."""
    from tests.test_graph_variants import trainer as fixture_trainer
    graph, targets = facts_graph(5)
    data = SimpleNamespace(validation_targets=lambda: targets)
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(graph_check_run, 'ProfilingData', return_value=data), \
            mock.patch.object(graph_check_run, 'variant_graph', return_value=graph), \
            mock.patch.object(graph_check_run, 'campaign_rng',
                              side_effect=lambda seed, *_: fixture_trainer(
                                  SchemaHeteroGNN(graph, 1, CPU), targets, seed).rng), \
            mock.patch.object(graph_check_run, 'BATCH_SIZE', {graph_check_run.HETERO: 8}):
        path = Path(tmp) / 'model.pt'
        result = graph_check_run.run('unused', 'sha', CPU, graph='kg_v2_c', condition='all_ratings',
                                     learning_rate=0.0005, seed=5, runner_seconds=120, design=name,
                                     stream=io.StringIO(), model_out=path)
        saved = graph_check_run.load_model(path, result['model']['sha256'])
        return result, saved, graph_check_run.rescore('unused', 'sha', result, path)


class SavedModels(unittest.TestCase):
    def test_every_design_round_trips_through_save_and_rescore(self):
        for name in sorted(ALL_DESIGNS):
            with self.subTest(name):
                result, saved, metrics = run_and_rescore(name)
                self.assertEqual(result['status'], 'run_complete')
                self.assertEqual(result['spec'].get('design', 'frozen'), name)
                self.assertEqual(metrics, result['selected_validation'])
                if name == 'no_product_ids':
                    self.assertEqual(float(saved['parameters']['product_embeddings'].abs().sum()), 0.0)

    def test_hillclimb_results_cite_the_hillclimb_plan(self):
        self.assertEqual({graph_check_run._plan_of(d) for d in HILLCLIMB_DESIGNS.values()},
                         {'docs/kg-gnn-v3-hillclimb.md'})


if __name__ == '__main__':
    unittest.main()
