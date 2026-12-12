from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as functional
import yaml

from rating_lstm.data import build_sequence_sets, load_splits
from rating_lstm.train import PROJECT_ROOT, _forward_batch
from rating_lstm.models import make_model


def benchmark(config_path: Path, data_dir: Path, output_path: Path) -> dict[str, object]:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    splits = load_splits(data_dir, str(config["dataset"]["category"]))
    datasets, counts = build_sequence_sets(
        splits, max_history=int(config["dataset"]["max_history_length"])
    )
    train = datasets["train"]
    seed = int(config["training"]["seeds"][0])
    sample = np.random.default_rng(seed).permutation(len(train))[: int(config["training"]["batch_size"])]
    num_items = int(counts["training_items"])
    batch = train.collate(sample, item_padding_id=num_items)
    threads = int(config["training"]["torch_num_threads"])
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    base = make_model(
        "lstm",
        int(counts["training_users"]),
        num_items,
        float(train.targets.mean()),
        config["model"],
    )
    initial_state = {name: value.detach().clone() for name, value in base.state_dict().items()}
    optimizers: dict[str, tuple[torch.nn.Module, torch.optim.Optimizer]] = {}
    for name, foreach in (("default", None), ("foreach", True)):
        model = make_model(
            "lstm",
            int(counts["training_users"]),
            num_items,
            float(train.targets.mean()),
            config["model"],
        )
        model.load_state_dict(initial_state)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=float(config["training"]["learning_rate"]),
            betas=tuple(config["training"]["adam_betas"]),
            eps=float(config["training"]["adam_epsilon"]),
            weight_decay=float(config["training"]["weight_decay"]),
            foreach=foreach,
        )
        optimizers[name] = (model, optimizer)

    def step(name: str) -> float:
        model, optimizer = optimizers[name]
        model.train()
        start = time.perf_counter()
        prediction, target = _forward_batch(model, batch, torch.device("cpu"))
        loss = functional.mse_loss(prediction, target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        elapsed = time.perf_counter() - start
        if not torch.isfinite(loss) or not torch.isfinite(prediction).all():
            raise RuntimeError(f"Non-finite training step for {name}")
        if not torch.all((prediction >= 1) & (prediction <= 5)):
            raise RuntimeError(f"Out-of-range prediction for {name}")
        return elapsed

    step("default")
    step("foreach")
    samples = {"default": [], "foreach": []}
    for trial in range(5):
        order = ("default", "foreach") if trial % 2 == 0 else ("foreach", "default")
        for name in order:
            samples[name].append(step(name))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    ranges = {
        name: {"min_seconds": min(values), "max_seconds": max(values)}
        for name, values in samples.items()
    }
    report = {
        "claim_tested": "Compare default Adam with foreach Adam for one full-size LSTM training step.",
        "scope": "This is a CPU training-step microbenchmark, not end-to-end training time.",
        "input": {
            "targets_in_batch": len(sample),
            "padded_history_width": int(batch["history_items"].shape[1]),
            "history_steps": int(batch["lengths"].sum()),
            "training_rows": len(train),
            "users": int(counts["training_users"]),
            "items": int(counts["training_items"]),
        },
        "runtime": {
            "torch_version": torch.__version__,
            "device": "cpu",
            "cuda_available": torch.cuda.is_available(),
            "threads": threads,
            "load_average": list(__import__("os").getloadavg()),
        },
        "runs_per_option": 5,
        "warmup_steps_per_option": 1,
        "alternating_order": True,
        "seconds": samples,
        "median_seconds": medians,
        "range": ranges,
        "default_over_foreach_median_ratio": medians["default"] / medians["foreach"],
        "errors": 0,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise FileExistsError(f"Refusing to replace benchmark result: {output_path}")
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Adam CPU update modes on a real training batch")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "rating_lstm" / "config.yaml")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "benchmark" / "5core" / "last_out",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "rating_lstm" / "results" / "profiles" / "adam-foreach.json",
    )
    args = parser.parse_args()
    report = benchmark(args.config, args.data_dir, args.output)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
