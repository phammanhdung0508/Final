"""Popularity-weighted negatives (docs/kg-gnn-v3-negatives-plan.md): trainer and runner.

The weighted draw must equal a brute-force sampler over the explicit eligible pool for the
same RNG integers. Uniform mode must draw the triples it drew before the option existed.
"""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from scripts import graph_check_run
from scripts.gpu_ready_parity import synthetic
from scripts.gpu_runtime import environment_fingerprint
from scripts.learned_models import LightGCNGraph
from scripts.recommendation_evaluation import TrainingContext
from scripts.vector_trainer import VectorTrainer, fixture_rng
from scripts.vectorized_models import VectorLightGCN

CPU = torch.device('cpu')
FINGERPRINT = environment_fingerprint(CPU)
WEIGHTS = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3]
OBSERVED = {'u_start': [0, 1], 'u_middle': [4], 'u_end': [9], 'u_adjacent': [3, 4, 5],
            'u_scattered': [0, 5, 9], 'u_all': list(range(10))}
# sha256 of the uniform triples of two epochs at seed 7 on `synthetic(7)`, from the trainer at c9ca468.
UNIFORM_TRIPLES_SHA256 = '4ad7414e51162b37ad993fdc1b62fea77015df9c8c4b2c180ecdd78835ffa249'


class Scripted:
    """An RNG stand-in that returns the given integers and records each pool size asked for."""
    def __init__(self):
        self.next, self.lengths = [], []

    def role_id(self, role):
        return role

    def index(self, gid, length):
        self.lengths.append(length)
        return self.next.pop(0)


def fixture_trainer(rng, weights=WEIGHTS):
    items = [f'p{i}' for i in range(10)]
    records = [(u, items[i], 5.0) for u, observed in OBSERVED.items() for i in observed]
    records.append(('u_none', 'p2', 5.0))
    context = TrainingContext(records, condition='all_ratings')
    graph = LightGCNGraph(context)
    model = VectorLightGCN(graph, torch.zeros(len(graph.users), 64), torch.zeros(len(graph.warm_items), 64), CPU)
    return VectorTrainer(model, [], rng=rng, batch_size=8, validation_frequency=1, fingerprint=FINGERPRINT,
                         negative_weights=weights)


def brute_force(weights, observed, r):
    """The eligible item holding integer `r` when the eligible items' weights are laid end to end."""
    cumulative = 0
    for item, w in enumerate(weights):
        if item in observed:
            continue
        cumulative += w
        if r < cumulative:
            return item
    raise AssertionError('r is outside the eligible pool')


class WeightedDraws(unittest.TestCase):
    def test_every_rng_integer_maps_to_the_brute_force_item(self):
        rng = Scripted()
        t = fixture_trainer(rng)
        self.assertEqual(t.items, [f'p{i}' for i in range(10)])
        for name in [*OBSERVED, 'u_none']:
            user = t.users.index(name)
            observed = set(t.observed[user])
            total = sum(w for i, w in enumerate(WEIGHTS) if i not in observed)
            if total == 0:
                continue
            with self.subTest(name):
                for r in range(total):
                    rng.next.append(r)
                    self.assertEqual(t._negative(user), brute_force(WEIGHTS, observed, r), r)
                    self.assertEqual(rng.lengths[-1], total)

    def test_fixture_covers_observed_items_at_the_start_middle_end_and_adjacent(self):
        t = fixture_trainer(Scripted())
        observed = {u: t.observed[t.users.index(u)] for u in OBSERVED}
        self.assertEqual(observed, OBSERVED)

    def test_an_empty_pool_returns_none_without_a_draw(self):
        rng = Scripted()
        t = fixture_trainer(rng)
        self.assertIsNone(t._negative(t.users.index('u_all')))
        self.assertEqual(rng.lengths, [])

    def test_draws_from_the_campaign_generator_match_the_brute_force_sampler(self):
        t, twin = fixture_trainer(fixture_rng(11)), fixture_rng(11)
        gid = twin.role_id('negative_sampler')
        for k in range(300):
            user = k % len(t.users)
            observed = set(t.observed[user])
            total = sum(w for i, w in enumerate(WEIGHTS) if i not in observed)
            want = brute_force(WEIGHTS, observed, twin.index(gid, total)) if total else None
            self.assertEqual(t._negative(user), want)

    def test_weights_must_be_one_positive_int_per_item(self):
        for weights in (WEIGHTS[:-1], [0, *WEIGHTS[1:]], [1.0, *WEIGHTS[1:]], [True, *WEIGHTS[1:]]):
            with self.subTest(weights), self.assertRaises(ValueError):
                fixture_trainer(Scripted(), weights)


def uniform_triples(seed):
    from scripts.differentiable_models import build_hetero_graph
    from scripts.vectorized_models import VectorHeteroGNN
    context, cats, brands, targets = synthetic(seed, 'all_ratings')
    t = VectorTrainer(VectorHeteroGNN(build_hetero_graph(context, cats, brands), seed, CPU), targets,
                      rng=fixture_rng(seed), batch_size=8, validation_frequency=1, fingerprint=FINGERPRINT)
    return [[c.tolist() for c in t.sample_epoch()[:3]] for _ in range(2)]


class UniformUnchanged(unittest.TestCase):
    def test_uniform_triples_equal_the_trainer_before_weighted_negatives(self):
        digest = hashlib.sha256(json.dumps(uniform_triples(7)).encode()).hexdigest()
        self.assertEqual(digest, UNIFORM_TRIPLES_SHA256)


def run_on_fixture(graph=None, **kw):
    """`graph_check_run.run` on a 5-seed synthetic graph, `no_metadata` unless `graph` is given."""
    from tests.test_graph_variants import trainer
    context, _, _, targets = synthetic(5, 'all_ratings')
    graph = graph or graph_check_run.build_variant_graph(graph_check_run.NO_METADATA, context)
    data = SimpleNamespace(validation_targets=lambda: targets)
    with mock.patch.object(graph_check_run, 'ProfilingData', return_value=data), \
            mock.patch.object(graph_check_run, 'variant_graph', return_value=graph), \
            mock.patch.object(graph_check_run, 'campaign_rng',
                              side_effect=lambda seed, *_: trainer(
                                  graph_check_run.SchemaHeteroGNN(graph, 1, CPU), targets, seed).rng), \
            mock.patch.object(graph_check_run, 'BATCH_SIZE', {graph_check_run.HETERO: 8}):
        return graph_check_run.run('unused', 'sha', CPU, graph=graph.schema.name, condition='all_ratings',
                                   learning_rate=0.0005, seed=5, runner_seconds=60, design='no_matrices',
                                   stream=io.StringIO(), **kw)


class RunnerNegatives(unittest.TestCase):
    def test_spec_records_negatives_only_in_popularity_mode(self):
        default, uniform, popular = run_on_fixture(), run_on_fixture(negatives='uniform'), \
            run_on_fixture(negatives='popularity_0.75')
        self.assertNotIn('negatives', default['spec'])
        self.assertEqual(uniform['spec'], default['spec'])
        self.assertEqual([e['mean_total_loss'] for e in uniform['epochs']],
                         [e['mean_total_loss'] for e in default['epochs']])
        self.assertEqual(uniform['ndcg'], default['ndcg'])
        self.assertEqual(popular['spec'], {**default['spec'], 'negatives': 'popularity_0.75'})
        self.assertNotEqual(popular['epochs'][0]['mean_total_loss'], default['epochs'][0]['mean_total_loss'])

    def test_weights_follow_buyers_to_the_power_0_75_and_refuse_a_zero(self):
        context = SimpleNamespace(popularity={'a': 1, 'b': 16, 'c': 3})
        self.assertEqual(graph_check_run.negative_weights('popularity_0.75', context, ['a', 'b', 'c']),
                         [1000, 8000, round(1000 * 3 ** 0.75)])
        self.assertIsNone(graph_check_run.negative_weights('uniform', context, ['a']))
        with self.assertRaisesRegex(ValueError, 'below 1'):
            graph_check_run.negative_weights('popularity_0.75', SimpleNamespace(popularity={'a': 0}), ['a'])
        with self.assertRaises(ValueError):
            graph_check_run.negative_weights('popularity_1.0', context, ['a'])

    def test_cli_flag_reaches_the_run(self):
        result = {'status': 'run_complete', 'selected_epoch': 1, 'selected_validation': {'NDCG@10': 0.1}}
        for argv, want in (([], 'uniform'), (['--negatives', 'popularity_0.75'], 'popularity_0.75')):
            with self.subTest(argv), tempfile.TemporaryDirectory() as tmp, \
                    mock.patch.object(graph_check_run, 'run', return_value=result) as run, \
                    mock.patch('sys.stdout', io.StringIO()):
                graph_check_run.main(['--device', 'cpu', '--accelerator', 'none', '--data', 'd',
                                      '--manifest-sha256', 'sha', '--graph', 'no_metadata',
                                      '--condition', 'all_ratings', '--learning-rate', '0.0005', '--seed', '42',
                                      '--out', str(Path(tmp) / 'r.json'), *argv])
                self.assertEqual(run.call_args.kwargs['negatives'], want)
        with self.assertRaises(SystemExit), mock.patch('sys.stderr', io.StringIO()):
            graph_check_run.main(['--negatives', 'popularity_1.0'])


if __name__ == '__main__':
    unittest.main()
