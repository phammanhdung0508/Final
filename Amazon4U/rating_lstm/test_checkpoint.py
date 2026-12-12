from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from rating_lstm.checkpoint import HistoryRating, RatingPredictor, save_lstm_checkpoint
from rating_lstm.models import make_model
from rating_lstm.train import export_lstm

CONFIG = Path(__file__).with_name("config.yaml")


class CheckpointTests(unittest.TestCase):
    def test_cpu_round_trip_preserves_input_encoding(self):
        config = yaml.safe_load(CONFIG.read_text())["model"]
        model = make_model("lstm", 2, 3, 3.0, config).eval()
        with torch.no_grad():
            model.head[-1].weight.normal_(0, 0.2)
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "model.pt"
            arguments = dict(
                user_ids=["u1", "u2"], item_ids=["a", "b", "c"], model_config=config,
                target_mean=3.0, max_history=2, selection={"seed": 42},
            )
            save_lstm_checkpoint(checkpoint, model, **arguments)
            with self.assertRaises(FileExistsError):
                save_lstm_checkpoint(checkpoint, model, **arguments)
            self.assertEqual(checkpoint.stat().st_mode & 0o777, 0o600)
            predictor = RatingPredictor(checkpoint)
            history = [
                HistoryRating("b", 4, 15), HistoryRating("a", 3, 10),
                HistoryRating("c", 2, 15), HistoryRating("c", 5, 20),
                HistoryRating("b", 5, 21),
            ]
            with torch.inference_mode():
                expected = model(*(torch.tensor(x) for x in ([1], [0], [[1, 2]], [[3, 1]], [2]))).item()
                empty = model(*(torch.tensor(x) for x in ([1], [0], [[3]], [[5]], [0]))).item()
            self.assertAlmostEqual(predictor.predict("u2", "a", as_of_timestamp=20, history=history), expected)
            self.assertAlmostEqual(predictor.predict("u2", "a", as_of_timestamp=10, history=history), empty)
            with self.assertRaisesRegex(ValueError, "Unknown user_id"):
                predictor.predict("new-user", "a", as_of_timestamp=20, history=[])
            with self.assertRaisesRegex(ValueError, "Unknown parent_asin"):
                predictor.predict("u1", "new-item", as_of_timestamp=20, history=[])

    def test_train_validation_export_works_without_test_csv(self):
        config = yaml.safe_load(CONFIG.read_text())
        config["training"].update(device="cpu", epochs=2, batch_size=4, torch_num_threads=1)
        config["sanity"].update(user_fraction=1.0, batch_size=4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config_path = root / "config.yaml"
            train = root / "Musical_Instruments.train.csv"
            valid = root / "Musical_Instruments.valid.csv"
            header = "user_id,parent_asin,rating,timestamp\n"
            train.write_text(header + "u,a,1,100\nu,b,1,200\nv,b,5,100\nv,c,5,200\n")
            valid.write_text(header + "u,c,1,300\nv,a,5,300\n")
            config["dataset"]["input_sha256"] = {
                path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (train, valid)
            }
            config_path.write_text(yaml.safe_dump(config))
            threads = torch.get_num_threads()
            try:
                output = root / "outputs"
                checkpoint = export_lstm(config_path, root, output)
            finally:
                torch.set_num_threads(threads)
            self.assertEqual({p.name for p in output.iterdir()}, {"rating_lstm.pt", "training_runs.json", "sanity.json"})
            sanity = json.loads((output / "sanity.json").read_text())
            self.assertEqual(sanity["status"], "passed")
            self.assertNotIn("test", sanity["sequence_counts"]["warm_start"])
            report = json.loads((output / "training_runs.json").read_text())
            best = min(report["training_runs"], key=lambda fit: (fit["best_validation_rmse"], fit["seed"]))
            predictor = RatingPredictor(checkpoint)
            self.assertEqual(report["selection"], predictor.selection)
            self.assertEqual(predictor.selection["seed"], best["seed"])
            predictions = [
                predictor.predict("u", "c", as_of_timestamp=300, history=[HistoryRating("a", 1, 100), HistoryRating("b", 1, 200)]),
                predictor.predict("v", "a", as_of_timestamp=300, history=[HistoryRating("b", 5, 100), HistoryRating("c", 5, 200)]),
            ]
            rmse = (((predictions[0] - 1) ** 2 + (predictions[1] - 5) ** 2) / 2) ** 0.5
            self.assertAlmostEqual(rmse, best["best_validation_rmse"], places=6)
            train.write_text("changed data")
            rejected = root / "bad-input"
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                export_lstm(config_path, root, rejected)
            self.assertFalse(rejected.exists())
