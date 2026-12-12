from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Mapping

import numpy as np
import torch
import torch.nn.functional as functional
import yaml

from rating_lstm.checkpoint import CHECKPOINT_FILENAME, save_lstm_checkpoint
from rating_lstm.data import (
    SPLITS,
    TRAIN_VALID_SPLITS,
    SequenceSet,
    audit_splits,
    build_sequence_sets,
    load_splits,
    render_audit_markdown,
    training_vocabularies,
    write_audit_report,
)
from rating_lstm.evaluate import (
    aggregate_bucket_rows,
    aggregate_metric_rows,
    bucket_rmse_rows,
    compare_seed_noise,
    fit_bias_baseline,
    predict_bias,
    predict_global_mean,
    predict_model,
    rating_metrics,
    write_metric_reports,
)
from rating_lstm.models import RatingRegressor, make_model

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = {"pooled": "Pooled history", "lstm": "LSTM"}


def _load_config(path: Path) -> dict[str, object]:
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    required = {"dataset", "model", "training", "sanity", "bias", "evaluation"}
    if not isinstance(config, dict) or required - set(config):
        raise ValueError(f"Configuration must define {sorted(required)}")
    if config["dataset"]["warm_start_only"] is not True:
        raise ValueError("This experiment evaluates warm-start targets only")
    if (config["dataset"]["rating_min"], config["dataset"]["rating_max"]) != (1.0, 5.0):
        raise ValueError("This experiment requires Amazon ratings from 1 to 5")
    training = config["training"]
    if training["optimizer"] != "Adam" or training["loss"] != "MSE":
        raise ValueError("This experiment uses Adam and MSE")
    if training["early_stopping_metric"] != "validation_RMSE":
        raise ValueError("Early stopping must use validation RMSE")
    if len(training["seeds"]) != 3 or len(set(training["seeds"])) != 3:
        raise ValueError("Exactly three distinct seeds are required")
    return config


def _resolve_from_project(path: str | Path, project_root: Path = PROJECT_ROOT) -> Path:
    candidate = Path(path)
    return candidate.resolve() if candidate.is_absolute() else (project_root / candidate).resolve()


def _output_directory(root: Path) -> Path:
    prior_run_files = (
        "sanity.json",
        "metrics.csv",
        "metrics_by_seed.csv",
        "rmse_by_history_length.csv",
        "summary.md",
    )
    if not any((root / name).exists() for name in prior_run_files):
        return root
    runs = root / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    base = datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")
    output = runs / base
    suffix = 1
    while output.exists():
        output = runs / f"{base}-{suffix}"
        suffix += 1
    return output


def _write_json_once(path: Path, value: object) -> None:
    content = json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if path.exists():
        if path.read_text(encoding="utf-8") != content:
            raise FileExistsError(f"Refusing to replace existing result: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _forward_batch(
    model: RatingRegressor,
    batch: Mapping[str, np.ndarray],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    users = torch.as_tensor(batch["users"], dtype=torch.long, device=device)
    target_items = torch.as_tensor(batch["items"], dtype=torch.long, device=device)
    history_items = torch.as_tensor(batch["history_items"], dtype=torch.long, device=device)
    history_ratings = torch.as_tensor(batch["history_ratings"], dtype=torch.long, device=device)
    lengths = torch.as_tensor(batch["lengths"], dtype=torch.long, device=device)
    targets = torch.as_tensor(batch["targets"], dtype=torch.float32, device=device)
    predictions = model(users, target_items, history_items, history_ratings, lengths)
    return predictions, targets


def _fit_model(
    model: RatingRegressor,
    train: SequenceSet,
    valid: SequenceSet,
    num_items: int,
    device: torch.device,
    training_config: Mapping[str, object],
    seed: int,
    epochs: int | None = None,
    batch_size: int | None = None,
) -> dict[str, object]:
    max_epochs = int(epochs if epochs is not None else training_config["epochs"])
    batch = int(batch_size if batch_size is not None else training_config["batch_size"])
    patience = int(training_config["early_stopping_patience"])
    minimum_delta = float(training_config["early_stopping_min_delta"])
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(training_config["learning_rate"]),
        betas=tuple(float(value) for value in training_config["adam_betas"]),
        eps=float(training_config["adam_epsilon"]),
        weight_decay=float(training_config["weight_decay"]),
    )
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    validation_rmses: list[float] = []
    best_rmse = math.inf
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_since_improvement = 0
    gradient_clip = float(training_config["gradient_clip_norm"])

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = (
            rng.permutation(len(train))
            if bool(training_config["shuffle_training_targets"])
            else np.arange(len(train), dtype=np.int64)
        )
        total_loss = 0.0
        total_rows = 0
        for start in range(0, len(order), batch):
            indices = order[start : start + batch]
            batch_data = train.collate(indices, item_padding_id=num_items)
            predictions, targets = _forward_batch(model, batch_data, device)
            loss = functional.mse_loss(predictions, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip)
            optimizer.step()
            size = len(indices)
            total_loss += float(loss.detach()) * size
            total_rows += size
        epoch_loss = total_loss / total_rows
        validation_predictions = predict_model(model, valid, num_items, batch, device)
        validation_rmse = float(rating_metrics(valid.targets, validation_predictions)["rmse"])
        losses.append(epoch_loss)
        validation_rmses.append(validation_rmse)
        print(
            f"Epoch {epoch}/{max_epochs}: train MSE {epoch_loss:.4f}, "
            f"valid RMSE {validation_rmse:.4f}.",
            flush=True,
        )
        if validation_rmse < best_rmse - minimum_delta:
            best_rmse = validation_rmse
            best_epoch = epoch
            best_state = {
                name: tensor.detach().cpu().clone()
                for name, tensor in model.state_dict().items()
            }
            epochs_since_improvement = 0
        else:
            epochs_since_improvement += 1
            if epochs_since_improvement >= patience:
                break
    if best_state is None:
        raise RuntimeError("Training did not produce a finite validation checkpoint")
    model.load_state_dict(best_state)
    model.to(device)
    return {
        "epochs_completed": len(losses),
        "best_epoch": best_epoch,
        "best_validation_rmse": best_rmse,
        "training_mse_by_epoch": losses,
        "validation_rmse_by_epoch": validation_rmses,
        "seed": seed,
    }


def _verify_histories(datasets: Mapping[str, SequenceSet]) -> dict[str, int]:
    checked_samples = checked_history_events = 0
    for split, dataset in datasets.items():
        for index, target_event_id in enumerate(dataset.target_event_ids):
            start, end = dataset.history_offsets[index : index + 2]
            events = dataset.history_event_ids[start:end]
            timestamps = dataset.history_timestamps[start:end]
            source_splits = dataset.history_split_ids[start:end]
            if np.any(events == target_event_id):
                raise AssertionError(f"Target event appears in its own {split} history")
            if np.any(timestamps >= dataset.timestamps[index]):
                raise AssertionError(f"Non-earlier event appears in {split} history")
            if np.any(source_splits != 0):
                raise AssertionError(f"A non-training event appears in {split} history")
            checked_samples += 1
            checked_history_events += end - start
    return {
        "samples": int(checked_samples),
        "history_events": int(checked_history_events),
    }


def _run_sanity(
    splits: Mapping[str, list],
    config: Mapping[str, object],
    device: torch.device,
    num_threads: int,
    output_dir: Path,
) -> dict[str, object]:
    data_config = config["dataset"]
    sanity_config = config["sanity"]
    model_config = config["model"]
    training_config = config["training"]
    max_history = int(data_config["max_history_length"])
    print("Building the sanity subset sequences.", flush=True)
    datasets, counts = build_sequence_sets(
        splits,
        max_history=max_history,
        sanity_user_fraction=float(sanity_config["user_fraction"]),
        sanity_seed=int(sanity_config["seed"]),
    )
    sizes = ", ".join(f"{split}: {len(dataset):,}" for split, dataset in datasets.items())
    print(f"Built sanity sequences for {counts['selected_users']:,} users ({sizes}).", flush=True)
    leakage = _verify_histories(datasets)
    print(f"Leakage checks passed for {leakage['samples']:,} sanity samples.", flush=True)
    results = []
    for variant, name in MODEL_NAMES.items():
        print(f"Starting {name} sanity training.", flush=True)
        seed = int(sanity_config["seed"]) + (0 if variant == "pooled" else 1)
        _seed_everything(seed)
        model = make_model(
            variant,
            num_users=int(counts["training_users"]),
            num_items=int(counts["training_items"]),
            target_mean=float(datasets["train"].targets.mean()),
            config=dict(model_config),
        ).to(device)
        fit = _fit_model(
            model,
            datasets["train"],
            datasets["valid"],
            int(counts["training_items"]),
            device,
            training_config,
            seed,
            epochs=int(sanity_config["epochs"]),
            batch_size=int(sanity_config["batch_size"]),
        )
        first_loss = float(fit["training_mse_by_epoch"][0])
        final_loss = float(fit["training_mse_by_epoch"][-1])
        results.append(
            {
                "model": name,
                "seed": seed,
                "training_rows": len(datasets["train"]),
                "validation_rows": len(datasets["valid"]),
                "first_epoch_training_mse": first_loss,
                "last_epoch_training_mse": final_loss,
                "loss_decreased": final_loss < first_loss,
                "fit": fit,
            }
        )
    passed = all(row["loss_decreased"] for row in results) and leakage["samples"] == sum(
        len(dataset) for dataset in datasets.values()
    )
    report = {
        "status": "passed" if passed else "failed",
        "user_fraction": float(sanity_config["user_fraction"]),
        "selected_users": counts["selected_users"],
        "training_users": counts["training_users"],
        "sequence_counts": counts,
        "leakage_assertions": {"status": "passed", **leakage},
        "models": results,
        "device": str(device),
        "torch_threads": num_threads,
    }
    _write_json_once(output_dir / "sanity.json", report)
    print(
        f"Sanity check {report['status']}: {report['selected_users']:,} users, "
        f"{leakage['samples']:,} samples checked for leakage."
    )
    for row in results:
        print(
            f"  {row['model']}: training MSE {row['first_epoch_training_mse']:.4f} "
            f"to {row['last_epoch_training_mse']:.4f}."
        )
    if not passed:
        raise RuntimeError("Sanity check failed; full training was not started")
    return report


def _metric_row(split: str, model: str, seed: int | str, targets: np.ndarray, predictions: np.ndarray) -> dict[str, object]:
    return {"split": split, "model": model, "seed": seed, **rating_metrics(targets, predictions)}


def _ablation_text(per_seed_metrics: list[Mapping[str, object]]) -> str:
    ordered = {
        int(row["seed"]): float(row["rmse"])
        for row in per_seed_metrics
        if row["split"] == "test" and row["model"] == "LSTM"
    }
    shuffled = {
        int(row["seed"]): float(row["rmse"])
        for row in per_seed_metrics
        if row["split"] == "test" and row["model"] == "LSTM shuffled history"
    }
    differences = [shuffled[seed] - ordered[seed] for seed in sorted(ordered)]
    mean = float(np.mean(differences))
    std = float(np.std(differences, ddof=1)) if len(differences) > 1 else 0.0
    if mean > std:
        result = "Shuffling raises RMSE by more than paired seed variation, so order appears helpful."
    elif mean < -std:
        result = "Shuffling lowers RMSE by more than paired seed variation, so the learned order appears harmful."
    else:
        result = "Shuffling changes RMSE by no more than paired seed variation, so this run shows no clear benefit from order."
    return f"{result} Mean shuffled-minus-ordered RMSE is {mean:.4f} ± {std:.4f} across paired seeds."


def _summary_markdown(
    audit: Mapping[str, object],
    sequence_counts: Mapping[str, object],
    metric_rows: list[Mapping[str, object]],
    verdict: Mapping[str, object],
    ablation: str,
    device: torch.device,
    cuda_available: bool,
    threads: int,
    run_directory: Path,
) -> str:
    within_duplicates = sum(
        audit["splits"][split]["duplicate_user_item_pairs"]["repeated_pairs"]
        for split in SPLITS
    )
    cross_duplicates = sum(
        values["distinct_pairs"]
        for values in audit["cross_split_duplicate_user_item_pairs"].values()
    )
    valid_violations = audit["chronology_vs_train"]["valid"]["timestamp_not_after_max_train"]
    test_violations = audit["chronology_vs_train"]["test"]["timestamp_not_after_max_train"]
    lines = [
        "# Rating prediction experiment summary",
        "",
        f"The experiment uses Amazon Reviews 2023 Musical Instruments ratings from `{audit['splits']['train']['path']}` and its published valid/test files. The data splits stay unchanged.",
        "",
        f"Training has {audit['splits']['train']['rows']:,} rows, {audit['splits']['train']['users']:,} users, and {audit['splits']['train']['items']:,} items. Timestamps are {audit['timestamp_unit']}. Repeated user-item pairs within splits: {within_duplicates:,}. Shared user-item pairs across split pairs: {cross_duplicates:,}.",
        f"There are {audit['training_targets_with_empty_strict_history']:,} training targets with no strictly earlier training rating. The models learn an empty-history state.",
        f"Validation excludes {audit['warm_start']['valid']['excluded_rows']:,} rows ({audit['warm_start']['valid']['excluded_percent']:.2f}%) because the user or item is absent from train. Test excludes {audit['warm_start']['test']['excluded_rows']:,} rows ({audit['warm_start']['test']['excluded_percent']:.2f}%).",
        f"Validation has {valid_violations:,} rows not later than the user's maximum train timestamp. Their input histories still include only strictly earlier train ratings. Test has {test_violations:,} such rows.",
        f"Warm sequence targets are {sequence_counts['warm_start']['train']['eligible_rows']:,} train, {sequence_counts['warm_start']['valid']['eligible_rows']:,} validation, and {sequence_counts['warm_start']['test']['eligible_rows']:,} test rows.",
        "",
        f"Training ran on `{device}`. CUDA available: `{str(cuda_available).lower()}`. PyTorch threads: {threads}.",
        "",
        "## Metrics",
        "",
        "| Split | Model | MAE, mean ± SD | RMSE, mean ± SD | Seeds | Targets |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in metric_rows:
        lines.append(
            f"| {row['split']} | {row['model']} | {row['mae_mean']:.4f} ± {row['mae_std']:.4f} | {row['rmse_mean']:.4f} ± {row['rmse_std']:.4f} | {row['seeds']} | {row['n']:,} |"
        )
    lines.extend(
        [
            "",
            "## Verdict",
            "",
            f"On test RMSE, {verdict['verdict']}",
            f"The LSTM mean test RMSE is {verdict['lstm_rmse_mean']:.4f} with seed SD {verdict['lstm_rmse_sample_std']:.4f}. The bias baseline RMSE is {verdict['bias_rmse']:.4f}. Mean LSTM gain over the bias baseline is {verdict['mean_gain_vs_bias']:.4f}, with LSTM seed SD {verdict['gain_sample_std_vs_bias']:.4f}.",
            f"Against the pooled model, mean paired RMSE gain is {verdict['paired_gain_vs_pooled_mean']:.4f} with paired seed SD {verdict['paired_gain_vs_pooled_sample_std']:.4f}.",
            str(verdict["noise_rule"]),
            "This one-standard-deviation check over three seeds is a practical comparison, not a significance test.",
            "",
            "## Order ablation",
            "",
            ablation,
            "",
            f"Detailed audit, per-seed metrics, and history-length results are in `{run_directory}`.",
            "",
        ]
    )
    return "\n".join(lines)


def _configure_device(training_config: Mapping[str, object]) -> tuple[torch.device, bool, int]:
    requested = str(training_config["device"])
    cuda_available = torch.cuda.is_available()
    if requested == "auto":
        requested = "cuda" if cuda_available else "cpu"
    device = torch.device(requested)
    if device.type == "cuda" and not cuda_available:
        raise RuntimeError("CUDA was requested but is unavailable")
    num_threads = int(training_config["torch_num_threads"])
    torch.set_num_threads(num_threads)
    print(f"Using {device}; CUDA available: {cuda_available}.", flush=True)
    return device, cuda_available, num_threads


def export_lstm(config_path: Path, data_dir: Path, output_dir: Path) -> Path:
    config = _load_config(config_path)
    data_config = config["dataset"]
    model_config = config["model"]
    training_config = config["training"]
    category = str(data_config["category"])
    max_history = int(data_config["max_history_length"])
    split_hashes = {}
    for split in TRAIN_VALID_SPLITS:
        name = f"{category}.{split}.csv"
        with (data_dir / name).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != data_config["input_sha256"][name]:
            raise ValueError(f"Published split hash mismatch: {name}")
        split_hashes[name] = digest
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / CHECKPOINT_FILENAME
    for name in (CHECKPOINT_FILENAME, "sanity.json", "training_runs.json"):
        if (output_dir / name).exists() or (output_dir / name).is_symlink():
            raise FileExistsError(output_dir / name)
    splits = load_splits(data_dir, category, include_test=False)
    device, _, threads = _configure_device(training_config)
    _run_sanity(splits, config, device, threads, output_dir)

    datasets, counts = build_sequence_sets(splits, max_history=max_history)
    leakage = _verify_histories(datasets)
    if leakage["samples"] != sum(len(dataset) for dataset in datasets.values()):
        raise AssertionError("Not every sample passed the leakage checks")
    train, valid = datasets["train"], datasets["valid"]
    users, items = training_vocabularies(splits["train"])
    target_mean = float(train.targets.mean())
    fits = []
    selected = None
    for seed in training_config["seeds"]:
        _seed_everything(int(seed))
        model = make_model("lstm", len(users), len(items), target_mean, dict(model_config)).to(device)
        fit = _fit_model(model, train, valid, len(items), device, training_config, int(seed))
        fits.append(fit)
        key = (float(fit["best_validation_rmse"]), int(seed))
        if selected is None or key < selected[0]:
            selected = (key, model.to("cpu"), fit)
    assert selected is not None
    _, model, fit = selected
    selection = {
        "seed": fit["seed"],
        "epoch": fit["best_epoch"],
        "validation_rmse": fit["best_validation_rmse"],
        "validation_warm_start": counts["warm_start"]["valid"],
    }
    _write_json_once(output_dir / "training_runs.json", {
        "selection": selection,
        "training_runs": fits,
        "leakage_assertions": {"status": "passed", **leakage},
        "input_sha256": split_hashes,
    })
    save_lstm_checkpoint(
        checkpoint_path, model, user_ids=users, item_ids=items, model_config=dict(model_config),
        target_mean=target_mean, max_history=max_history, selection=selection,
    )
    return checkpoint_path


def run_pipeline(
    config_path: Path,
    data_dir_override: Path | None = None,
    output_root_override: Path | None = None,
    sanity_only: bool = False,
) -> Path:
    config = _load_config(config_path)
    data_config = config["dataset"]
    training_config = config["training"]
    model_config = config["model"]
    sanity_config = config["sanity"]
    bias_config = config["bias"]
    evaluation_config = config["evaluation"]
    data_dir = data_dir_override or _resolve_from_project(str(data_config["data_dir"]))
    output_root = output_root_override or (PROJECT_ROOT / "rating_lstm" / "results")
    output_dir = _output_directory(output_root.resolve())
    output_dir.mkdir(parents=True, exist_ok=True)
    category = str(data_config["category"])
    max_history = int(data_config["max_history_length"])
    splits = load_splits(data_dir, category)
    audit = audit_splits(splits, data_dir, category)
    write_audit_report(audit, output_dir)
    print(render_audit_markdown(audit))

    device, cuda_available, num_threads = _configure_device(training_config)
    sanity = _run_sanity(splits, config, device, num_threads, output_dir)
    if sanity_only:
        return output_dir

    datasets, sequence_counts = build_sequence_sets(splits, max_history=max_history)
    leakage = _verify_histories(datasets)
    if leakage["samples"] != sum(len(dataset) for dataset in datasets.values()):
        raise AssertionError("Not every sample passed the leakage checks")
    num_users = int(sequence_counts["training_users"])
    num_items = int(sequence_counts["training_items"])
    train = datasets["train"]
    training_mean = float(train.targets.mean())
    global_valid_predictions = predict_global_mean(training_mean, datasets["valid"])
    bias = fit_bias_baseline(
        train,
        num_users=num_users,
        num_items=num_items,
        l2=float(bias_config["l2"]),
        iterations=int(bias_config["coordinate_descent_iterations"]),
    )
    bias_valid_predictions = predict_bias(
        bias,
        datasets["valid"],
        rating_min=float(data_config["rating_min"]),
        rating_max=float(data_config["rating_max"]),
    )

    per_seed_metrics: list[dict[str, object]] = []
    per_seed_buckets: list[dict[str, object]] = []
    training_runs: list[dict[str, object]] = []
    trained_models: list[tuple[str, int, RatingRegressor, dict[str, object]]] = []
    seeds = [int(seed) for seed in training_config["seeds"]]
    for name, predictions in (
        ("Global mean", global_valid_predictions),
        ("User/item bias", bias_valid_predictions),
    ):
        per_seed_metrics.append(
            _metric_row("valid", name, "fixed", datasets["valid"].targets, predictions)
        )
        per_seed_buckets.extend(
            bucket_rmse_rows(datasets["valid"], predictions, name, "fixed")
        )

    for variant, model_name in MODEL_NAMES.items():
        for seed in seeds:
            _seed_everything(seed)
            model = make_model(
                variant,
                num_users=num_users,
                num_items=num_items,
                target_mean=training_mean,
                config=dict(model_config),
            ).to(device)
            fit = _fit_model(
                model,
                train,
                datasets["valid"],
                num_items,
                device,
                training_config,
                seed,
            )
            valid_predictions = predict_model(
                model,
                datasets["valid"],
                num_items,
                int(evaluation_config["batch_size"]),
                device,
            )
            per_seed_metrics.append(
                _metric_row(
                    "valid", model_name, seed, datasets["valid"].targets, valid_predictions
                )
            )
            per_seed_buckets.extend(
                bucket_rmse_rows(datasets["valid"], valid_predictions, model_name, seed)
            )
            training_runs.append({"model": model_name, **fit})
            trained_models.append((variant, seed, model, fit))
            print(
                f"Trained {model_name} seed {seed}: best validation RMSE "
                f"{fit['best_validation_rmse']:.4f} at epoch {fit['best_epoch']}."
            )

    global_test_predictions = predict_global_mean(training_mean, datasets["test"])
    bias_test_predictions = predict_bias(
        bias,
        datasets["test"],
        rating_min=float(data_config["rating_min"]),
        rating_max=float(data_config["rating_max"]),
    )
    for name, predictions in (
        ("Global mean", global_test_predictions),
        ("User/item bias", bias_test_predictions),
    ):
        per_seed_metrics.append(
            _metric_row("test", name, "fixed", datasets["test"].targets, predictions)
        )
        per_seed_buckets.extend(
            bucket_rmse_rows(datasets["test"], predictions, name, "fixed")
        )

    for variant, seed, model, fit in trained_models:
        test_predictions = predict_model(
            model,
            datasets["test"],
            num_items,
            int(evaluation_config["batch_size"]),
            device,
        )
        model_name = MODEL_NAMES[variant]
        per_seed_metrics.append(
            _metric_row("test", model_name, seed, datasets["test"].targets, test_predictions)
        )
        per_seed_buckets.extend(
            bucket_rmse_rows(datasets["test"], test_predictions, model_name, seed)
        )
        if variant == "lstm":
            shuffle_seed = seed + int(evaluation_config["shuffle_seed_offset"])
            shuffled = datasets["test"].shuffled_histories(shuffle_seed)
            shuffled_predictions = predict_model(
                model,
                shuffled,
                num_items,
                int(evaluation_config["batch_size"]),
                device,
            )
            per_seed_metrics.append(
                _metric_row(
                    "test",
                    "LSTM shuffled history",
                    seed,
                    datasets["test"].targets,
                    shuffled_predictions,
                )
            )
            per_seed_buckets.extend(
                bucket_rmse_rows(
                    shuffled,
                    shuffled_predictions,
                    "LSTM shuffled history",
                    seed,
                )
            )

    aggregate_metrics = aggregate_metric_rows(per_seed_metrics)
    aggregate_buckets = aggregate_bucket_rows(per_seed_buckets)
    write_metric_reports(
        output_dir,
        per_seed_metrics,
        aggregate_metrics,
        per_seed_buckets,
        aggregate_buckets,
    )
    verdict = compare_seed_noise(
        per_seed_metrics,
        split="test",
        noise_multiplier=float(evaluation_config["seed_noise_multiplier"]),
    )
    ablation = _ablation_text(per_seed_metrics)
    _write_json_once(output_dir / "training_runs.json", training_runs)
    _write_json_once(output_dir / "sanity.json", sanity)
    _write_json_once(output_dir / "verdict.json", verdict)
    summary = _summary_markdown(
        audit,
        sequence_counts,
        aggregate_metrics,
        verdict,
        ablation,
        device,
        cuda_available,
        num_threads,
        output_dir,
    )
    (output_dir / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
    return output_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate the rating LSTM experiment")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "rating_lstm" / "config.yaml",
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sanity-only", action="store_true")
    mode.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    if args.export_only and args.output_dir is None:
        parser.error("--export-only requires --output-dir")
    config_path = _resolve_from_project(args.config)
    data_dir = _resolve_from_project(args.data_dir) if args.data_dir else None
    output_dir = _resolve_from_project(args.output_dir) if args.output_dir else None
    if args.export_only:
        config = _load_config(config_path)
        data_dir = data_dir or _resolve_from_project(str(config["dataset"]["data_dir"]))
        print(f"Checkpoint written to {export_lstm(config_path, data_dir, output_dir)}")
    else:
        result_dir = run_pipeline(config_path, data_dir, output_dir, args.sanity_only)
        print(f"Results written to {result_dir}")


if __name__ == "__main__":
    main()
