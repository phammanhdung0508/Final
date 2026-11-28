"""Read approved training result files into a local, validation-only MLflow store."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] = "false"

EXPERIMENT = "Musical_Instruments"
IMPORT_VERSION = "1"
METRICS = {
    "NDCG@5": "ndcg_at_5", "HitRate@5": "hitrate_at_5",
    "NDCG@10": "ndcg_at_10", "HitRate@10": "hitrate_at_10",
    "NDCG@20": "ndcg_at_20", "HitRate@20": "hitrate_at_20",
    "CatalogCoverage@10": "catalog_coverage_at_10",
}


@dataclass(frozen=True)
class MetricPoint:
    name: str
    step: int
    value: float


@dataclass(frozen=True)
class RunRecord:
    batch: str
    source_run_id: str
    source_sha256: str
    tags: tuple[tuple[str, str], ...]
    params: tuple[tuple[str, str], ...]
    summary_metrics: tuple[tuple[str, float], ...]
    epoch_metrics: tuple[MetricPoint, ...]

    @property
    def identity(self) -> str:
        return f"{self.batch}/{self.source_run_id}"


@dataclass(frozen=True)
class BatchPolicy:
    schema: str
    run_numbers: tuple[int, ...]
    labels: tuple[tuple[str, str], ...]
    design: str | None = None
    tuning_seed: int | None = 42


BATCHES = {
    "training-mi-v1": BatchPolicy(
        "amazon4u-training-run-result-v1", tuple(range(1, 21)),
        (("LightGCN", "LightGCN"),
         ("Heterogeneous KG+GNN", "KG + GNN (KG-v1, earlier)"))),
    "research-training-v1": BatchPolicy(
        "amazon4u-graph-check-run-v1", tuple(range(1, 21)),
        (("kg_v2_c", "KG + GNN"), ("no_metadata", "KG + GNN no facts"))),
    "nomatrix-training-v1": BatchPolicy(
        "amazon4u-graph-check-run-v1", tuple(range(1, 21)),
        (("kg_v2_c", "New KG + GNN"), ("no_metadata", "New KG + GNN no facts")),
        "no_matrices"),
    "kg-gnn-graph-check-v1": BatchPolicy(
        "amazon4u-graph-check-run-v1", tuple(range(3, 7)),
        (("kg_v2_c", "KG + GNN (graph check)"),
         ("no_metadata", "KG + GNN no facts (graph check)"))),
}

# Source profiles for batches imported only by name (`--batch B --profile B`); never in the default import.
PROFILES = BATCHES | {
    "attention-training-v1": BatchPolicy(
        "amazon4u-graph-check-run-v1", (), (("kg_v2_c", "Attention KG + GNN"),), "no_matrices_attention"),
    "time-training-v1": BatchPolicy(
        "amazon4u-graph-check-run-v1", (), (("kg_v2_c", "Time KG + GNN"),), "no_matrices_time"),
    # Protocol v3 step 4: no tuning round, so every seed is a final run.
    "kg-gnn-v3-training-v1": BatchPolicy(
        "amazon4u-graph-check-run-v1", (),
        (("kg_v3", "KG + GNN"), ("no_metadata", "KG + GNN no facts")), "no_matrices", None),
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def number(value: object, name: str, *, fraction: bool = False) -> float:
    require(type(value) in (int, float), f"{name} must be numeric")
    try:
        result = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} is too large") from exc
    require(math.isfinite(result) and result >= 0, f"invalid {name}")
    require(not fraction or result <= 1, f"{name} must be a fraction")
    return result


def integer(value: object, name: str, low: int, high: int) -> int:
    require(type(value) is int and low <= value <= high, f"invalid {name}")
    return value


def batch_policy(batch: str, profile: str | None = None) -> BatchPolicy:
    require(isinstance(batch, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]*", batch) is not None,
            "unsafe batch name")
    require(batch != "gpu-ready-v1", "GPU checks are not training batches")
    require(profile is None or profile in PROFILES, "unknown source profile")
    if batch in BATCHES:
        require(profile is None or profile == batch, "historical batch profile cannot change")
        return BATCHES[batch]
    require(profile is not None, f"unapproved batch {batch}; an explicit source profile is required")
    return PROFILES[profile]


def validate_run_id(batch: str, source_run_id: str, policy: BatchPolicy) -> None:
    require(isinstance(source_run_id, str) and re.fullmatch(r"run-[1-9][0-9]*", source_run_id) is not None,
            "invalid run ID")
    if batch in BATCHES:
        require(source_run_id in {f"run-{i}" for i in policy.run_numbers}, "unapproved run ID")


def metric_values(raw: object, name: str, *, primary_required: bool = True) -> dict[str, float]:
    require(isinstance(raw, dict) and set(raw) <= set(METRICS), f"invalid {name} metric keys")
    require(not primary_required or "NDCG@10" in raw, f"missing {name} NDCG@10")
    return {k: number(v, f"{name}.{k}", fraction=True) for k, v in raw.items()}


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def parse_result(raw: bytes, batch: str, source_run_id: str, source_file: Path,
                 *, profile: str | None = None) -> RunRecord:
    """Normalize bytes without importing MLflow or touching any filesystem path."""
    policy = batch_policy(batch, profile)
    validate_run_id(batch, source_run_id, policy)
    try:
        data = json.loads(raw, object_pairs_hook=_json_object,
                          parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"invalid number {x}")))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("invalid result JSON") from exc
    require(isinstance(data, dict), "result must be an object")
    require(data.get("schema_version") == policy.schema, "unknown result schema")
    require(data.get("status") == "run_complete", "source run is incomplete")
    require(data.get("test_execution") == "not_run_test_split_not_loaded", "test execution is not allowed")
    spec = data.get("spec")
    require(isinstance(spec, dict), "missing spec")
    legacy = policy.schema == "amazon4u-training-run-result-v1"
    graph_check = (profile or batch) == "kg-gnn-graph-check-v1"
    keys = {"condition", "seed", "learning_rate", "batch_size", "dataset_manifest_sha256"}
    if legacy:
        keys |= {"category", "checkpoint_every", "method", "protocol_version", "schema", "stage", "validation_frequency"}
    else:
        keys |= {"graph", "graph_facts_manifest_sha256"}
        if not graph_check:
            keys.add("stage")
        if policy.design:
            keys.add("design")
    require(set(spec) == keys, "unknown or missing spec fields")
    selector = spec.get("method" if legacy else "graph")
    labels = dict(policy.labels)
    require(isinstance(selector, str) and selector in labels, "unknown model or graph")
    require(spec.get("design") == policy.design, "unknown design")
    require(spec["condition"] in ("all_ratings", "rating_ge_4"), "unknown condition")
    seed = integer(spec["seed"], "seed", 0, 10000)
    require(seed in ((42,) if graph_check else (42, 2026, 3407)), "unapproved seed")
    if not graph_check:
        require(spec["stage"] == ("tuning" if seed == policy.tuning_seed else "final"), "invalid training stage")
    lr = number(spec["learning_rate"], "learning_rate")
    require(lr in (0.0005, 0.001, 0.002) and (not graph_check or lr == 0.001), "unapproved learning rate")
    size = integer(spec["batch_size"], "batch_size", 1, 100000)
    require(size == (2048 if selector == "LightGCN" else 1024), "unapproved batch size")
    for key in ("dataset_manifest_sha256", "graph_facts_manifest_sha256"):
        if key not in spec:
            continue
        value = spec[key]
        if key == "graph_facts_manifest_sha256" and selector == "no_metadata":
            require(value is None, "no-facts graph has facts hash")
        else:
            require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None, f"invalid {key}")
    if legacy:
        require(spec["category"] == EXPERIMENT and spec["schema"] == policy.schema, "invalid legacy identity")
        require(spec["protocol_version"] == "amazon4u-protocol-v2.1.0", "unknown legacy protocol")
        require(type(spec["validation_frequency"]) is int and spec["validation_frequency"] == 1, "invalid validation frequency")
        require(type(spec["checkpoint_every"]) is int and spec["checkpoint_every"] == (20 if selector == "LightGCN" else 10), "invalid checkpoint frequency")
    else:
        require(data.get("split") == "validation", "only validation is allowed")
        require(data.get("stop_reason") in ("patience", "max_epochs", "patience_and_max_epochs"), "unknown stop reason")
        number(data.get("elapsed_seconds"), "elapsed_seconds")
    count = integer(data.get("epochs_run"), "epochs_run", 1, 100)
    selected = integer(data.get("selected_epoch"), "selected_epoch", 1, count)
    epochs = data.get("epochs")
    require(isinstance(epochs, list) and len(epochs) == count, "incomplete epoch history")
    if legacy:
        selected_metrics = {"NDCG@10": number(data.get("best_validation_NDCG@10"),
                                             "best_validation_NDCG@10", fraction=True)}
        if "selected_validation" in data:
            selected_raw = data["selected_validation"]
            require(isinstance(selected_raw, dict), "invalid selected validation")
            values = metric_values(selected_raw.get("overall_metrics"), "selected_validation", primary_required=False)
            require("NDCG@10" not in values or values["NDCG@10"] == selected_metrics["NDCG@10"],
                    "best score conflicts with selection")
            selected_metrics.update(values)
    else:
        selected_metrics = metric_values(data.get("selected_validation"), "selected_validation")
    points = []
    scores = []
    for step, epoch in enumerate(epochs, 1):
        require(isinstance(epoch, dict), "invalid epoch")
        require(integer(epoch.get("epoch"), "epoch", 1, count) == step, "epochs must be contiguous and ordered")
        loss = number(epoch.get("mean_total_loss"), "mean_total_loss")
        number(epoch.get("seconds"), "seconds")
        integer(epoch.get("empty_pool_skips"), "empty_pool_skips", 0, 2**63 - 1)
        if legacy:
            score = number(epoch.get("score"), "score", fraction=True)
            values = {}
            if "validation" in epoch:
                validation = epoch["validation"]
                require(isinstance(validation, dict), "invalid epoch validation")
                values = metric_values(validation.get("overall_metrics"), "epoch validation", primary_required=False)
            require("NDCG@10" not in values or score == values["NDCG@10"], "epoch score conflicts with validation")
            values["NDCG@10"] = score
            for key in ("optimizer_steps", "peak_gpu_allocated_bytes", "peak_host_bytes"):
                integer(epoch.get(key), key, 0, 2**63 - 1)
        else:
            values = metric_values(epoch.get("overall_metrics"), "epoch validation")
            score = values["NDCG@10"]
        scores.append(score)
        points.extend((MetricPoint("epoch_loss", step, loss),
                       MetricPoint("epoch_validation_ndcg_at_10", step, score)))
        if step == selected:
            require(all(math.isclose(values[k], selected_metrics[k], rel_tol=0, abs_tol=1e-12)
                        for k in values.keys() & selected_metrics.keys()), "selected metrics conflict with epoch")
            selected_metrics = dict(values, **selected_metrics)
    require(selected == scores.index(max(scores)) + 1, "selected epoch is not earliest best epoch")
    digest = hashlib.sha256(raw).hexdigest()
    tags = {"batch": batch, "source_run_id": source_run_id, "import_identity": f"{batch}/{source_run_id}",
            "mlflow.runName": f"{batch}/{source_run_id}",
            "source_sha256": digest, "source_file": str(source_file), "model": labels[selector],
            "condition": spec["condition"], "schema_version": policy.schema,
            "source_status": "run_complete", "split": "validation", "import_version": IMPORT_VERSION,
            "stop_reason": data.get("stop_reason", data["status"])}
    if batch not in BATCHES:
        tags["source_profile"] = profile
    if "stage" in spec:
        tags["stage"] = spec["stage"]
    params = {key: ("null" if value is None else str(value)) for key, value in spec.items()}
    summary = {"selected_epoch": float(selected), "epochs_run": float(count),
               "best_validation_ndcg_at_10": selected_metrics["NDCG@10"]}
    summary.update({f"validation_{METRICS[k]}": v for k, v in selected_metrics.items()})
    return RunRecord(batch, source_run_id, digest, tuple(sorted(tags.items())),
                     tuple(sorted(params.items())), tuple(sorted(summary.items())), tuple(points))


def safe_path(path: Path) -> Path:
    """Reject symlinks before resolution, including links in existing ancestors."""
    path = Path(os.path.abspath(path))
    for part in (*reversed(path.parents), path):
        require(not part.is_symlink(), f"symlink is not allowed: {part}")
    return path


def validate_paths(source_root: Path, store: Path) -> tuple[Path, Path]:
    source_root, store = safe_path(source_root), safe_path(store)
    require(source_root.is_dir(), "source root must be a reports directory")
    require(not (source_root == store or source_root in store.parents or store in source_root.parents), "source/store overlap")
    for name in ("mlflow.db", "import.lock", "artifacts"):
        path = safe_path(store / name)
        require(not path.exists() or path.stat().st_nlink == 1 or path.is_dir(), f"hardlinked store file: {path}")
    return source_root, store


def read_records(source_root: Path, store: Path, batches: tuple[str, ...],
                 *, profile: str | None = None) -> tuple[RunRecord, ...]:
    source_root, _ = validate_paths(source_root, store)
    require(bool(batches) and len(set(batches)) == len(batches), "empty or repeated batches")
    require(profile is None or len(batches) == 1, "a source profile requires one explicit batch")
    paths = []
    for batch in batches:
        policy = batch_policy(batch, profile)
        if batch in BATCHES:
            run_ids = [f"run-{i}" for i in policy.run_numbers]
        else:
            runs_path = safe_path(source_root / batch / "runs")
            require(runs_path.is_dir(), "missing batch runs directory")
            run_ids = []
            for entry in runs_path.iterdir():
                safe_path(entry)
                if re.fullmatch(r"run-[1-9][0-9]*", entry.name):
                    require(entry.is_dir(), f"run path is not a directory: {entry}")
                    run_ids.append(entry.name)
            run_ids.sort(key=lambda name: (len(name), name))
            require(bool(run_ids), "empty training batch")
        for run_id in run_ids:
            path = safe_path(source_root / batch / "runs" / run_id / "result.json")
            require(path.is_file(), f"missing source result: {path}")
            paths.append((batch, run_id, path))
    records = []
    for batch, run_id, path in paths:
        # O_NOFOLLOW also protects the final component between validation and open.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(fd, "rb") as source:
            records.append(parse_result(source.read(), batch, run_id, path, profile=profile))
    return tuple(records)


def local_client(store: Path):
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] = "false"
    from mlflow.tracking import MlflowClient
    uri = "sqlite:///" + str(store / "mlflow.db")
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


def all_runs(client, experiment_id: str) -> list:
    from mlflow.entities import ViewType
    result = []
    token = None
    while True:
        page = client.search_runs([experiment_id], run_view_type=ViewType.ALL,
                                  max_results=1000, page_token=token)
        result.extend(page)
        token = page.token
        if not token:
            return result


def reconcile(client, run, record: RunRecord, *, complete: bool) -> None:
    """Compare persisted points, then append only missing points after an interruption."""
    from mlflow.entities import Metric, Param, RunTag
    tags, params = dict(record.tags), dict(record.params)
    require(not (set(run.data.params) - set(params)), "unexpected stored parameters")
    require("stage" in tags or "stage" not in run.data.tags, "unexpected stored stage")
    missing_tags = []
    for key, value in tags.items():
        if key in run.data.tags:
            require(run.data.tags[key] == value, f"stored tag conflict: {key}")
        else:
            require(not complete, f"complete import missing tag {key}")
            missing_tags.append(RunTag(key, value))
    missing_params = []
    for key, value in params.items():
        if key in run.data.params:
            require(run.data.params[key] == value, f"stored param conflict: {key}")
        else:
            require(not complete, f"complete import missing param {key}")
            missing_params.append(Param(key, value))
    expected = defaultdict(dict)
    for key, value in record.summary_metrics:
        expected[key][0] = value
    for point in record.epoch_metrics:
        expected[point.name][point.step] = point.value
    require(not (set(run.data.metrics) - set(expected)), "unexpected stored metrics")
    missing_metrics = []
    for key, values in expected.items():
        seen = set()
        for point in client.get_metric_history(run.info.run_id, key):
            require(point.step in values and point.step not in seen and point.value == values[point.step]
                    and point.timestamp == point.step, f"stored metric conflict: {key}")
            seen.add(point.step)
        for step, value in values.items():
            if step not in seen:
                require(not complete, f"complete import missing metric {key}/{step}")
                missing_metrics.append(Metric(key, value, step, step))
    if complete:
        require(run.info.status == "FINISHED", "complete import is not finished")
        return
    client.log_batch(run.info.run_id, params=missing_params, tags=missing_tags, synchronous=True)
    for start in range(0, len(missing_metrics), 1000):
        client.log_batch(run.info.run_id, metrics=missing_metrics[start:start + 1000], synchronous=True)
    client.set_terminated(run.info.run_id, status="FINISHED")
    client.set_tag(run.info.run_id, "import_state", "complete")


def import_runs(source_root: Path, store: Path, batches: tuple[str, ...] = tuple(BATCHES),
                *, profile: str | None = None) -> dict[str, int]:
    source_root, store = validate_paths(source_root, store)
    records = read_records(source_root, store, batches, profile=profile)
    store.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(store / "import.lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(lock_fd, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        validate_paths(source_root, store)
        client = local_client(store)
        experiment = client.get_experiment_by_name(EXPERIMENT)
        artifact_uri = (store / "artifacts").as_uri()
        if experiment is None:
            experiment_id = client.create_experiment(EXPERIMENT, artifact_location=artifact_uri)
        else:
            require(experiment.lifecycle_stage == "active" and experiment.artifact_location == artifact_uri,
                    "experiment is deleted or has a nonlocal/unexpected artifact location")
            experiment_id = experiment.experiment_id
        indexed = defaultdict(list)
        for run in all_runs(client, experiment_id):
            identity = run.data.tags.get("import_identity")
            require(identity is not None, "unidentified run in dashboard experiment")
            indexed[identity].append(run)
        for identity, runs in indexed.items():
            require(len(runs) == 1, f"duplicate identity: {identity}")
            run = runs[0]
            stored_batch = run.data.tags.get("batch")
            stored_id = run.data.tags.get("source_run_id")
            policy = batch_policy(stored_batch, run.data.tags.get("source_profile"))
            validate_run_id(stored_batch, stored_id, policy)
            require(identity == f"{stored_batch}/{stored_id}", "unknown or inconsistent identity")
            if stored_batch not in BATCHES:
                require(run.data.tags.get("schema_version") == policy.schema
                        and run.data.tags.get("model") in dict(policy.labels).values(), "invalid stored source profile")
                require(run.data.tags.get("source_file") == str(source_root / stored_batch / "runs" / stored_id / "result.json"),
                        "invalid stored source path")
            require(run.info.lifecycle_stage == "active", f"deleted identity: {identity}")
            require(run.info.artifact_uri == (store / "artifacts" / run.info.run_id / "artifacts").as_uri(),
                    f"unexpected run artifact location: {identity}")
        for record in records:
            if record.identity in indexed:
                run = indexed[record.identity][0]
                require(run.data.tags.get("source_sha256") == record.source_sha256, f"source hash conflict: {record.identity}")
                require(run.data.tags.get("import_state") in ("pending", "complete"), "unknown import state")
        counts = {"created": 0, "recovered": 0, "skipped": 0}
        for record in records:
            if record.identity in indexed:
                run = indexed[record.identity][0]
                complete = run.data.tags["import_state"] == "complete"
                counts["skipped" if complete else "recovered"] += 1
            else:
                tags = dict(record.tags)
                tags["import_state"] = "pending"
                run = client.create_run(experiment_id, tags=tags, run_name=record.identity)
                complete = False
                counts["created"] += 1
            reconcile(client, run, record, complete=complete)
        return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="read-only data/reports directory")
    parser.add_argument("--store", type=Path, default=Path("data/mlflow"), help="local store directory")
    parser.add_argument("--batch", action="append", help="default: all four historical batches")
    parser.add_argument("--profile", choices=tuple(PROFILES), help="source/model profile for one explicit batch")
    args = parser.parse_args()
    if args.profile and (not args.batch or len(args.batch) != 1):
        parser.error("--profile requires exactly one --batch")
    print(json.dumps(import_runs(args.source_root, args.store, tuple(args.batch) if args.batch else tuple(BATCHES),
                                 profile=args.profile), sort_keys=True))


if __name__ == "__main__":
    main()
