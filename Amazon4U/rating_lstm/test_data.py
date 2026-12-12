import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from rating_lstm.data import Interaction, audit_splits, build_sequence_sets, load_splits


class DataPipelineTests(unittest.TestCase):
    def setUp(self):
        self.rows = {
            "train": [
                ("u1", "A", 5, 100),
                ("u1", "B", 3, 90),
                ("u1", "C", 4, 100),
                ("u2", "X", 2, 50),
            ],
            "valid": [("u1", "A", 1, 110), ("u2", "X", 5, 60)],
            "test": [("u1", "B", 2, 110), ("u2", "X", 4, 70)],
        }
        self.splits = {
            split: [
                Interaction(split, index, user, item, float(rating), timestamp)
                for index, (user, item, rating, timestamp) in enumerate(rows)
            ]
            for split, rows in self.rows.items()
        }

    def test_histories_use_strict_time_and_stable_tie_order(self):
        datasets, summary = build_sequence_sets(self.splits, max_history=2)
        valid = datasets["valid"]
        user_one = next(index for index, uid in enumerate(valid.user_ids) if uid == 0)
        start, end = valid.history_offsets[user_one : user_one + 2]
        self.assertEqual(end - start, 2)
        self.assertEqual(valid.history_item_ids[start:end].tolist(), [0, 2])
        self.assertEqual(valid.history_timestamps[start:end].tolist(), [100, 100])
        self.assertTrue(np.all(valid.history_timestamps[start:end] < valid.timestamps[user_one]))
        self.assertTrue(np.all(valid.history_split_ids[start:end] == 0))
        self.assertNotIn(valid.target_event_ids[user_one], valid.history_event_ids[start:end])
        self.assertEqual(summary["warm_start"]["train"]["empty_history_rows"], 2)

    def test_empty_history_collates_without_inventing_a_rating(self):
        datasets, _ = build_sequence_sets(self.splits, max_history=2)
        train = datasets["train"]
        empty_row = int(np.flatnonzero(train.history_lengths == 0)[0])
        batch = train.collate(np.asarray([empty_row]), item_padding_id=3)
        self.assertEqual(batch["history_items"].shape, (1, 1))
        self.assertEqual(batch["history_items"].tolist(), [[3]])
        self.assertEqual(batch["history_ratings"].tolist(), [[5]])

    def test_audit_counts_duplicates_chronology_and_warm_rows(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            train_rows = self.splits["train"] + [
                Interaction("train", 4, "u1", "A", 3.0, 120)
            ]
            valid_rows = self.splits["valid"]
            test_rows = self.splits["test"]
            rows = {"train": train_rows, "valid": valid_rows, "test": test_rows}
            for split, records in rows.items():
                with (root / f"Fixture.{split}.csv").open("w", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(("user_id", "parent_asin", "rating", "timestamp"))
                    writer.writerows(
                        (row.user_id, row.item_id, row.rating, row.timestamp)
                        for row in records
                    )
            loaded = load_splits(root, "Fixture")
            report = audit_splits(loaded, root, "Fixture")
            self.assertEqual(
                report["splits"]["train"]["duplicate_user_item_pairs"],
                {"repeated_pairs": 1, "extra_rows": 1},
            )
            self.assertEqual(
                report["cross_split_duplicate_user_item_pairs"]["train/valid"]["distinct_pairs"],
                2,
            )
            self.assertEqual(
                report["chronology_vs_train"]["valid"]["timestamp_not_after_max_train"],
                1,
            )
            self.assertEqual(report["warm_start"]["valid"]["excluded_rows"], 0)

    def test_held_out_histories_never_include_held_out_events(self):
        datasets, _ = build_sequence_sets(self.splits, max_history=50)
        for name in ("valid", "test"):
            dataset = datasets[name]
            self.assertTrue(np.all(dataset.history_split_ids == 0))
            for index, target_event_id in enumerate(dataset.target_event_ids):
                start, end = dataset.history_offsets[index : index + 2]
                self.assertNotIn(target_event_id, dataset.history_event_ids[start:end])
                self.assertTrue(
                    np.all(dataset.history_timestamps[start:end] < dataset.timestamps[index])
                )


if __name__ == "__main__":
    unittest.main()
