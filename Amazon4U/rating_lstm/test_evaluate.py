import unittest

import numpy as np

from rating_lstm.data import SequenceSet
from rating_lstm.evaluate import (
    bucket_rmse_rows,
    compare_seed_noise,
    fit_bias_baseline,
    history_bucket,
    predict_bias,
    rating_metrics,
)


def sample_set() -> SequenceSet:
    return SequenceSet(
        name="train",
        user_ids=np.asarray([0, 0, 1], dtype=np.int64),
        item_ids=np.asarray([0, 1, 0], dtype=np.int64),
        targets=np.asarray([5.0, 3.0, 4.0], dtype=np.float32),
        timestamps=np.asarray([10, 20, 30], dtype=np.int64),
        target_event_ids=np.asarray([1, 2, 3], dtype=np.int64),
        history_offsets=np.asarray([0, 0, 1, 4], dtype=np.int64),
        history_item_ids=np.asarray([0, 1, 0, 1], dtype=np.int64),
        history_rating_ids=np.asarray([4, 2, 3, 1], dtype=np.int64),
        history_event_ids=np.asarray([0, 1, 2, 3], dtype=np.int64),
        history_timestamps=np.asarray([5, 8, 9, 10], dtype=np.int64),
        history_split_ids=np.asarray([0, 0, 0, 0], dtype=np.int8),
    )


class RatingEvaluationTests(unittest.TestCase):
    def test_bias_baseline_predicts_clipped_warm_ratings(self):
        data = sample_set()
        model = fit_bias_baseline(data, num_users=2, num_items=2, l2=1.0, iterations=20)
        predictions = predict_bias(model, data, rating_min=1, rating_max=5)
        self.assertEqual(predictions.shape, data.targets.shape)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue(np.all((predictions >= 1) & (predictions <= 5)))
        self.assertLess(rating_metrics(data.targets, predictions)["rmse"], 1.0)

    def test_history_buckets_cover_empty_and_requested_ranges(self):
        self.assertEqual(
            [history_bucket(value) for value in (0, 1, 2, 3, 5, 6, 10, 11)],
            ["0", "1-2", "1-2", "3-5", "3-5", "6-10", "6-10", "11+"],
        )
        rows = bucket_rmse_rows(sample_set(), np.asarray([5, 3, 4]), "model", 42)
        self.assertEqual({row["bucket"] for row in rows}, {"0", "1-2", "3-5"})
        self.assertEqual(sum(row["n"] for row in rows), 3)

    def test_seed_noise_verdict_requires_consistent_paired_gains(self):
        rows = []
        for seed, pooled, lstm in ((42, 0.95, 0.80), (2026, 0.94, 0.82), (3407, 0.96, 0.81)):
            rows.extend(
                [
                    {"split": "test", "model": "User/item bias", "seed": "fixed", "rmse": 1.0},
                    {"split": "test", "model": "Pooled history", "seed": seed, "rmse": pooled},
                    {"split": "test", "model": "LSTM", "seed": seed, "rmse": lstm},
                ]
            )
        verdict = compare_seed_noise(rows, split="test")
        self.assertTrue(verdict["beats_bias_beyond_seed_noise"])
        self.assertTrue(verdict["beats_pooled_beyond_seed_noise"])

        rows[-1]["rmse"] = 0.97
        verdict = compare_seed_noise(rows, split="test")
        self.assertFalse(verdict["beats_pooled_beyond_seed_noise"])


if __name__ == "__main__":
    unittest.main()
