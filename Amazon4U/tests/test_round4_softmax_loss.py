"""Round 4 of the KG + GNN hill-climb (docs/kg-gnn-v3-hillclimb.md): the softmax loss.

Each positive is ranked against every negative in its batch. A negative the user has rated
is masked out. `softmax_cos` scores and trains on unit vectors. BPR stays the default and
is unchanged (the design digests in tests/test_hillclimb_designs.py).
"""

import io
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from scripts import graph_check_run
from scripts.gpu_ready_parity import synthetic
from scripts.graph_variants import ROUND3_DESIGNS, Design, SchemaHeteroGNN
from scripts.learned_models import LightGCNGraph
from scripts.vectorized_models import LOSSES, RankingLoss, ranking_loss
from tests.test_graph_variants import CPU, trainer
from tests.test_time_variant import facts_graph

BUYERS = ROUND3_DESIGNS['buyers_full_weight']


def lightgcn(seed, loss):
    context, _, _, targets = synthetic(seed, condition='all_ratings')
    data = SimpleNamespace(context=lambda condition: context)
    return graph_check_run.lightgcn_model(data, 'all_ratings', seed, CPU, loss), targets


class LossRegistry(unittest.TestCase):
    def test_round_4_losses_stay_and_bpr_is_the_default(self):
        self.assertLessEqual({'bpr': RankingLoss(), 'softmax_dot': RankingLoss('softmax', 1.0, False),
                              'softmax_cos': RankingLoss('softmax', 0.1, True)}.items(), LOSSES.items())
        graph, _ = facts_graph(2)
        self.assertEqual(SchemaHeteroGNN(graph, 2, CPU).loss, RankingLoss())

    def test_invalid_losses_are_refused(self):
        for kw in ({'kind': 'hinge'}, {'kind': 'softmax', 'temperature': 0.0}, {'temperature': 0.5},
                   {'cosine': True}):
            with self.subTest(kw), self.assertRaises(ValueError):
                RankingLoss(**kw)

    def test_softmax_needs_user_vector_scoring_and_no_fact_penalty(self):
        graph, _ = facts_graph(2)
        for design, penalty in ((Design(matrices=False, scoring='item_softmax'), None), (BUYERS, 0.01)):
            with self.subTest(design.scoring), self.assertRaises(ValueError):
                SchemaHeteroGNN(graph, 2, CPU, design, fact_penalty=penalty, loss=LOSSES['softmax_dot'])


class SoftmaxValue(unittest.TestCase):
    def test_equals_the_hand_computed_loss_with_rated_negatives_masked(self):
        torch.manual_seed(0)
        u, items = torch.randn(3, 4), torch.randn(6, 4)
        users, positives, negatives = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5])
        # User 1 rated item 5, so its logit is dropped from user 1's softmax.
        sup = SimpleNamespace(n_items=6, observed=torch.tensor(sorted([0, 1 * 6 + 1, 1 * 6 + 5, 2 * 6 + 2])))
        rows = torch.zeros(3, 4), torch.zeros(6, 4)
        for loss in (LOSSES['softmax_dot'], LOSSES['softmax_cos']):
            with self.subTest(loss):
                a, b = (F.normalize(u, dim=-1), F.normalize(items, dim=-1)) if loss.cosine else (u, items)
                want = []
                for k in range(3):
                    negs = [c for c in (3, 4, 5) if not (k == 1 and c == 5)]
                    logits = [float(a[k] @ b[k]) / loss.temperature] + [float(a[k] @ b[c]) / loss.temperature
                                                                         for c in negs]
                    want.append(math.log(sum(math.exp(x) for x in logits)) - logits[0])
                got = ranking_loss(loss, u, items, *rows, users, positives, negatives, sup)
                self.assertAlmostEqual(float(got['ranking_loss']), sum(want) / 3, places=5)
                self.assertEqual(float(got['reg_loss']), 0.0)

    def test_bpr_through_ranking_loss_is_the_old_bpr(self):
        torch.manual_seed(1)
        u, items = torch.randn(3, 4), torch.randn(6, 4)
        users, positives, negatives = torch.tensor([0, 1, 2]), torch.tensor([0, 1, 2]), torch.tensor([3, 4, 5])
        got = ranking_loss(LOSSES['bpr'], u, items, torch.zeros(3, 4), torch.zeros(6, 4), users, positives,
                           negatives, None)
        want = F.softplus((u * items[3:]).sum(-1) - (u * items[:3]).sum(-1)).mean()
        self.assertEqual(float(got['ranking_loss']), float(want))


class Training(unittest.TestCase):
    def models(self, loss):
        graph, targets = facts_graph(4)
        yield 'kg_gnn', SchemaHeteroGNN(graph, 4, CPU, BUYERS, loss=loss), targets
        yield ('lightgcn', *lightgcn(4, loss))

    def test_each_model_trains_finite_and_the_loss_falls(self):
        for name in ('softmax_dot', 'softmax_cos'):
            for model_name, model, targets in self.models(LOSSES[name]):
                with self.subTest(name, model=model_name):
                    t = trainer(model, targets, 4)
                    means = [sum(s['total_loss'] for s in log) / len(log) for log in (t.train_epoch()['losses'] for _ in range(4))]
                    self.assertTrue(all(math.isfinite(m) for m in means))
                    self.assertLess(means[-1], means[0])

    def test_cosine_scores_with_unit_vectors(self):
        for model_name, model, _ in self.models(LOSSES['softmax_cos']):
            with self.subTest(model_name), torch.no_grad():
                users, items = model.representations()
                torch.testing.assert_close(users.norm(dim=1), torch.ones(users.shape[0]))
                torch.testing.assert_close(items.norm(dim=1), torch.ones(items.shape[0]))

    def test_lightgcn_matches_the_protocol_build(self):
        model, _ = lightgcn(4, LOSSES['bpr'])
        context, _, _, _ = synthetic(4, condition='all_ratings')
        graph = LightGCNGraph(context)
        gen = torch.Generator().manual_seed(4)
        self.assertTrue(torch.equal(model.user_embeddings.detach(), torch.normal(0.0, 0.1, (len(graph.users), 64),
                                                                                 generator=gen)))
        self.assertTrue(torch.equal(model.item_embeddings.detach(),
                                    torch.normal(0.0, 0.1, (len(graph.warm_items), 64), generator=gen)))


class Runner(unittest.TestCase):
    def run_lightgcn(self, loss):
        context, _, _, targets = synthetic(6, condition='all_ratings')
        data = SimpleNamespace(validation_targets=lambda: targets, context=lambda condition: context)
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(graph_check_run, 'ProfilingData', return_value=data), \
                mock.patch.object(graph_check_run, 'campaign_rng',
                                  side_effect=lambda seed, *_: trainer(lightgcn(6, LOSSES['bpr'])[0], targets,
                                                                       seed).rng), \
                mock.patch.object(graph_check_run, 'BATCH_SIZE', {graph_check_run.HETERO: 8,
                                                                  graph_check_run.LIGHTGCN: 8}):
            path = Path(tmp) / 'model.pt'
            result = graph_check_run.run('unused', 'sha', CPU, graph='no_metadata', condition='all_ratings',
                                         learning_rate=0.001, seed=6, runner_seconds=120,
                                         design=graph_check_run.LIGHTGCN_DESIGN, loss=loss,
                                         stream=io.StringIO(), model_out=path)
            return result, graph_check_run.rescore('unused', 'sha', result, path)

    def test_lightgcn_with_each_softmax_loss_runs_saves_and_rescores(self):
        for loss in ('softmax_dot', 'softmax_cos'):
            with self.subTest(loss):
                result, metrics = self.run_lightgcn(loss)
                self.assertEqual(result['status'], 'run_complete')
                self.assertEqual((result['spec']['design'], result['spec']['loss']), ('lightgcn', loss))
                self.assertEqual(result['plan'], 'docs/kg-gnn-v3-hillclimb.md')
                self.assertEqual(metrics, result['selected_validation'])

    def test_lightgcn_refuses_facts_and_other_graphs(self):
        for kw in ({'graph': 'kg_v3'}, {'graph': 'no_metadata', 'fact_penalty': True},
                   {'graph': 'no_metadata', 'negatives': 'popularity_0.75'}):
            with self.subTest(kw), self.assertRaises(ValueError):
                graph_check_run.run('unused', 'sha', CPU, condition='all_ratings', learning_rate=0.001, seed=6,
                                    design=graph_check_run.LIGHTGCN_DESIGN, **kw)


if __name__ == '__main__':
    unittest.main()
