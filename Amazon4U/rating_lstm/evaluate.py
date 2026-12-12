from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import torch

from rating_lstm.data import SequenceSet
from rating_lstm.models import RatingRegressor


@dataclass(frozen=True, slots=True)
class BiasModel:
    global_mean: float
    user_bias: np.ndarray
    item_bias: np.ndarray


def fit_bias_baseline(
    train: SequenceSet, num_users: int, num_items: int, l2: float, iterations: int
) -> BiasModel:
    if l2 < 0 or iterations < 1:
        raise ValueError("l2 must be nonnegative and iterations must be positive")
    users = train.user_ids
    items = train.item_ids
    ratings = train.targets.astype(np.float64)
    global_mean = float(ratings.mean())
    user_counts = np.bincount(users, minlength=num_users).astype(np.float64)
    item_counts = np.bincount(items, minlength=num_items).astype(np.float64)
    user_bias = np.zeros(num_users, dtype=np.float64)
    item_bias = np.zeros(num_items, dtype=np.float64)
    for _ in range(iterations):
        user_residual = ratings - global_mean - item_bias[items]
        user_bias = np.bincount(users, weights=user_residual, minlength=num_users) / (
            user_counts + l2
        )
        item_residual = ratings - global_mean - user_bias[users]
        item_bias = np.bincount(items, weights=item_residual, minlength=num_items) / (
            item_counts + l2
        )
    return BiasModel(global_mean, user_bias, item_bias)


def predict_bias(
    model: BiasModel,
    dataset: SequenceSet,
    rating_min: float = 1.0,
    rating_max: float = 5.0,
) -> np.ndarray:
    predictions = model.global_mean + model.user_bias[dataset.user_ids] + model.item_bias[dataset.item_ids]
    return np.clip(predictions, rating_min, rating_max).astype(np.float64)


def predict_global_mean(global_mean: float, dataset: SequenceSet) -> np.ndarray:
    return np.full(len(dataset), global_mean, dtype=np.float64)


def _tensor(values: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.as_tensor(values, dtype=dtype, device=device)


def predict_model(
    model: RatingRegressor,
    dataset: SequenceSet,
    num_items: int,
    batch_size: int,
    device: torch.device,
) -> np.ndarray:
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    model.eval()
    predictions: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(dataset), batch_size):
            indices = np.arange(start, min(start + batch_size, len(dataset)), dtype=np.int64)
            batch = dataset.collate(indices, item_padding_id=num_items)
            output = model(
                users=_tensor(batch["users"], device, torch.long),
                target_items=_tensor(batch["items"], device, torch.long),
                history_items=_tensor(batch["history_items"], device, torch.long),
                history_ratings=_tensor(batch["history_ratings"], device, torch.long),
                lengths=_tensor(batch["lengths"], device, torch.long),
            )
            predictions.append(output.detach().cpu().numpy())
    if not predictions:
        raise ValueError(f"Cannot predict empty {dataset.name} split")
    return np.concatenate(predictions).astype(np.float64)


def rating_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict[str, float | int]:
    truth = np.asarray(targets, dtype=np.float64)
    estimate = np.asarray(predictions, dtype=np.float64)
    if truth.shape != estimate.shape or truth.size == 0:
        raise ValueError("Targets and predictions must be non-empty arrays with matching shapes")
    if not np.isfinite(estimate).all():
        raise ValueError("Prediction contains a non-finite value")
    error = estimate - truth
    return {
        "n": int(truth.size),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
    }


def history_bucket(length: int) -> str:
    if length == 0:
        return "0"
    if length <= 2:
        return "1-2"
    if length <= 5:
        return "3-5"
    if length <= 10:
        return "6-10"
    return "11+"


BUCKETS = ("0", "1-2", "3-5", "6-10", "11+")


def bucket_rmse_rows(
    dataset: SequenceSet, predictions: np.ndarray, model_name: str, seed: int | str
) -> list[dict[str, object]]:
    metrics = np.asarray(predictions, dtype=np.float64)
    if metrics.shape != dataset.targets.shape:
        raise ValueError("Predictions do not match the dataset")
    buckets = np.asarray([history_bucket(int(length)) for length in dataset.history_lengths])
    rows = []
    for bucket in BUCKETS:
        mask = buckets == bucket
        if mask.any():
            values = rating_metrics(dataset.targets[mask], metrics[mask])
            rows.append(
                {
                    "split": dataset.name,
                    "model": model_name,
                    "seed": seed,
                    "bucket": bucket,
                    "n": values["n"],
                    "rmse": values["rmse"],
                }
            )
    return rows


def _aggregate(values: list[float]) -> tuple[float, float]:
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    return mean, std


def aggregate_metric_rows(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str], list[Mapping[str, object]]] = {}
    for row in rows:
        groups.setdefault((str(row["split"]), str(row["model"])), []).append(row)
    result = []
    split_order = {"valid": 0, "test": 1}
    model_order = {
        "Global mean": 0,
        "User/item bias": 1,
        "Pooled history": 2,
        "LSTM": 3,
        "LSTM shuffled history": 4,
    }
    for (split, model), values in sorted(
        groups.items(), key=lambda pair: (split_order.get(pair[0][0], 9), model_order.get(pair[0][1], 9))
    ):
        mae_mean, mae_std = _aggregate([float(row["mae"]) for row in values])
        rmse_mean, rmse_std = _aggregate([float(row["rmse"]) for row in values])
        result.append(
            {
                "split": split,
                "model": model,
                "mae_mean": mae_mean,
                "mae_std": mae_std,
                "rmse_mean": rmse_mean,
                "rmse_std": rmse_std,
                "seeds": len(values),
                "n": int(values[0]["n"]),
            }
        )
    return result


def aggregate_bucket_rows(rows: Iterable[Mapping[str, object]]) -> list[dict[str, object]]:
    groups: dict[tuple[str, str, str], list[Mapping[str, object]]] = {}
    for row in rows:
        groups.setdefault(
            (str(row["split"]), str(row["model"]), str(row["bucket"])), []
        ).append(row)
    bucket_order = {name: index for index, name in enumerate(BUCKETS)}
    split_order = {"valid": 0, "test": 1}
    result = []
    for (split, model, bucket), values in sorted(
        groups.items(),
        key=lambda item: (
            split_order.get(item[0][0], 9),
            item[0][1],
            bucket_order.get(item[0][2], 9),
        ),
    ):
        mean, std = _aggregate([float(row["rmse"]) for row in values])
        result.append(
            {
                "split": split,
                "model": model,
                "bucket": bucket,
                "n": int(values[0]["n"]),
                "rmse_mean": mean,
                "rmse_std": std,
                "seeds": len(values),
            }
        )
    return result


def write_csv(path: Path | str, rows: list[Mapping[str, object]], fields: tuple[str, ...]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def render_metrics_markdown(rows: list[Mapping[str, object]]) -> str:
    lines = [
        "# Rating prediction metrics",
        "",
        "MAE and RMSE are measured on the same warm-start targets for every model. Neural model values are mean ± sample standard deviation across three seeds. Baselines are deterministic.",
        "",
        "| Split | Model | MAE, mean ± SD | RMSE, mean ± SD | Seeds | Targets |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['model']} | {row['mae_mean']:.4f} ± {row['mae_std']:.4f} | {row['rmse_mean']:.4f} ± {row['rmse_std']:.4f} | {row['seeds']} | {row['n']:,} |"
        )
    return "\n".join(lines) + "\n"


def render_bucket_markdown(rows: list[Mapping[str, object]]) -> str:
    lines = [
        "# RMSE by history length",
        "",
        "Bucket `0` reports targets with no strictly earlier training rating. Neural values are mean ± sample standard deviation across seeds.",
        "",
        "| Split | Model | History length | Targets | RMSE, mean ± SD | Seeds |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['split']} | {row['model']} | {row['bucket']} | {row['n']:,} | {row['rmse_mean']:.4f} ± {row['rmse_std']:.4f} | {row['seeds']} |"
        )
    return "\n".join(lines) + "\n"


def write_metric_reports(
    output_dir: Path | str,
    per_seed_metrics: list[Mapping[str, object]],
    aggregate_metrics: list[Mapping[str, object]],
    per_seed_buckets: list[Mapping[str, object]],
    aggregate_buckets: list[Mapping[str, object]],
) -> None:
    output = Path(output_dir)
    write_csv(
        output / "metrics_by_seed.csv",
        per_seed_metrics,
        ("split", "model", "seed", "n", "mae", "rmse"),
    )
    write_csv(
        output / "metrics.csv",
        aggregate_metrics,
        ("split", "model", "mae_mean", "mae_std", "rmse_mean", "rmse_std", "seeds", "n"),
    )
    (output / "metrics.md").write_text(render_metrics_markdown(aggregate_metrics), encoding="utf-8")
    write_csv(
        output / "rmse_by_history_length_by_seed.csv",
        per_seed_buckets,
        ("split", "model", "seed", "bucket", "n", "rmse"),
    )
    write_csv(
        output / "rmse_by_history_length.csv",
        aggregate_buckets,
        ("split", "model", "bucket", "n", "rmse_mean", "rmse_std", "seeds"),
    )
    (output / "rmse_by_history_length.md").write_text(
        render_bucket_markdown(aggregate_buckets), encoding="utf-8"
    )


def compare_seed_noise(
    per_seed_metrics: list[Mapping[str, object]],
    split: str,
    noise_multiplier: float = 1.0,
) -> dict[str, object]:
    values = [row for row in per_seed_metrics if row["split"] == split]
    by_model: dict[str, list[Mapping[str, object]]] = {}
    for row in values:
        by_model.setdefault(str(row["model"]), []).append(row)
    bias = float(by_model["User/item bias"][0]["rmse"])
    pooled_by_seed = {int(row["seed"]): float(row["rmse"]) for row in by_model["Pooled history"]}
    lstm_by_seed = {int(row["seed"]): float(row["rmse"]) for row in by_model["LSTM"]}
    lstm_values = list(lstm_by_seed.values())
    lstm_mean, lstm_std = _aggregate(lstm_values)
    bias_gaps = [bias - value for value in lstm_values]
    paired_gaps = [pooled_by_seed[seed] - lstm_by_seed[seed] for seed in sorted(lstm_by_seed)]
    paired_mean, paired_std = _aggregate(paired_gaps)
    all_bias_wins = all(gap > 0 for gap in bias_gaps)
    all_pooled_wins = all(gap > 0 for gap in paired_gaps)
    beats_bias = all_bias_wins and bias - lstm_mean > noise_multiplier * lstm_std
    beats_pooled = all_pooled_wins and paired_mean > noise_multiplier * paired_std
    return {
        "split": split,
        "primary_metric": "RMSE",
        "noise_rule": f"All three paired seeds must favor the LSTM, and mean gain must exceed {noise_multiplier:g} sample standard deviations.",
        "lstm_rmse_mean": lstm_mean,
        "lstm_rmse_sample_std": lstm_std,
        "bias_rmse": bias,
        "mean_gain_vs_bias": bias - lstm_mean,
        "gain_sample_std_vs_bias": lstm_std,
        "paired_gain_vs_pooled_mean": paired_mean,
        "paired_gain_vs_pooled_sample_std": paired_std,
        "beats_bias_beyond_seed_noise": beats_bias,
        "beats_pooled_beyond_seed_noise": beats_pooled,
        "verdict": (
            "LSTM beats both baselines beyond observed seed variation."
            if beats_bias and beats_pooled
            else "LSTM does not beat both baselines beyond observed seed variation."
        ),
    }
