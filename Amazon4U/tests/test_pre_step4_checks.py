import json
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts.kg_only_lightgcn_contrast import contrast, seed_mean
from scripts.tie_check import count_ties, tied_rows

ROOT = Path(__file__).resolve().parents[1]
NONE = torch.zeros(1, 4, dtype=torch.bool)


class TiedRows(unittest.TestCase):
    def test_distinct_scores_are_not_tied(self):
        self.assertFalse(tied_rows(torch.tensor([[4., 3., 2., 1.]]), NONE, k=2).item())

    def test_tie_inside_top_k_counts(self):
        self.assertTrue(tied_rows(torch.tensor([[4., 4., 2., 1.]]), NONE, k=2).item())

    def test_tie_at_the_cutoff_counts(self):
        self.assertTrue(tied_rows(torch.tensor([[4., 3., 3., 1.]]), NONE, k=2).item())

    def test_tie_below_the_cutoff_does_not_count(self):
        self.assertFalse(tied_rows(torch.tensor([[4., 3., 1., 1.]]), NONE, k=2).item())

    def test_history_items_are_removed_before_comparing(self):
        excluded = torch.tensor([[False, True, False, False]])
        self.assertFalse(tied_rows(torch.tensor([[4., 4., 2., 1.]]), excluded, k=2).item())

    def test_fewer_candidates_than_k_is_not_a_tie(self):
        excluded = torch.tensor([[False, True, True, True]])
        self.assertFalse(tied_rows(torch.tensor([[4., 1., 1., 1.]]), excluded, k=2).item())


class CountTies(unittest.TestCase):
    def test_counts_a_mostly_zero_scorer_and_uses_history(self):
        context = SimpleNamespace(all_rated_history={'u1': {'a'}, 'u2': set()})
        rows = {'u1': [5., 0., 0., 0.], 'u2': [5., 4., 3., 2.]}
        out = count_ties(context, ['a', 'b', 'c', 'd'], lambda users: torch.tensor([rows[u] for u in users]),
                         ['u1', 'u2'], k=2)
        self.assertEqual(out, {'users': 2, 'tie_decided_users': 1, 'zero_score_in_top_k_users': 1, 'share': 0.5})


class Contrast(unittest.TestCase):
    def run_(self, ndcg, seed):
        return {'seed': seed, 'per_user': {'NDCG@10': ndcg, 'HitRate@10': ndcg},
                'overall_metrics': {'NDCG@10': sum(ndcg.values()) / 2, 'HitRate@10': sum(ndcg.values()) / 2}}

    def test_lightgcn_is_averaged_over_seeds_per_shopper(self):
        runs = [self.run_({'u1': 0.2, 'u2': 0.0}, 1), self.run_({'u1': 0.4, 'u2': 0.2}, 2)]
        self.assertEqual(seed_mean(runs, 'NDCG@10'), {'u1': 0.30000000000000004, 'u2': 0.1})
        out = contrast({'NDCG@10': {'u1': 0.5, 'u2': 0.1}, 'HitRate@10': {'u1': 0.5, 'u2': 0.1}}, runs, resamples=100)
        self.assertAlmostEqual(out['NDCG@10']['mean_difference'], 0.1)
        self.assertAlmostEqual(out['NDCG@10']['lightgcn_seed_mean'], 0.2)

    def test_seeds_with_different_shoppers_are_refused(self):
        runs = [self.run_({'u1': 0.2, 'u2': 0.0}, 1), self.run_({'u1': 0.4, 'u3': 0.2}, 2)]
        with self.assertRaises(ValueError):
            seed_mean(runs, 'NDCG@10')


class RetiredV2(unittest.TestCase):
    def test_loads_no_retired_v2_module(self):
        record = json.loads((ROOT / 'configs/retire-v2-amendment.json').read_text())
        for entry in ('scripts.tie_check', 'scripts.kg_only_lightgcn_contrast'):
            code = f'import json, sys, {entry}; print(json.dumps(sorted(sys.modules)))'
            out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertEqual(sorted(set(json.loads(out.stdout)) & set(record['retired_modules'])), [], entry)


if __name__ == '__main__':
    unittest.main()
