"""Independently compare the 64 approved source results, plus the attention runs when present, with a local MLflow store."""

from __future__ import annotations

import argparse
from collections import Counter
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] = "false"

LABELS = {
    "training-mi-v1": {"LightGCN": "LightGCN", "Heterogeneous KG+GNN": "KG + GNN (KG-v1, earlier)"},
    "research-training-v1": {"kg_v2_c": "KG + GNN", "no_metadata": "KG + GNN no facts"},
    "nomatrix-training-v1": {"kg_v2_c": "New KG + GNN", "no_metadata": "New KG + GNN no facts"},
    "kg-gnn-graph-check-v1": {"kg_v2_c": "KG + GNN (graph check)", "no_metadata": "KG + GNN no facts (graph check)"},
}
# Imported only by profile. Checked when its folder exists in the source root; in both batches run 1
# never trained and a later run repeats it.
OPTIONAL = {"attention-training-v1": {"kg_v2_c": "Attention KG + GNN"},
            "time-training-v1": {"kg_v2_c": "Time KG + GNN"}}
RUN_NUMBERS = {"kg-gnn-graph-check-v1": range(3, 7), "attention-training-v1": range(2, 12),
               "time-training-v1": range(2, 7)}
DESIGNS = {"nomatrix-training-v1": "no_matrices", "attention-training-v1": "no_matrices_attention",
           "time-training-v1": "no_matrices_time"}
SCORE_NAMES = {
    "NDCG@5": "validation_ndcg_at_5", "NDCG@10": "validation_ndcg_at_10",
    "NDCG@20": "validation_ndcg_at_20", "HitRate@5": "validation_hitrate_at_5",
    "HitRate@10": "validation_hitrate_at_10", "HitRate@20": "validation_hitrate_at_20",
    "CatalogCoverage@10": "validation_catalog_coverage_at_10",
}


def check(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def score_fraction(value: object) -> float:
    check(type(value) in (int, float) and 0 <= value <= 1, "invalid validation fraction")
    check(math.isfinite(value), "nonfinite validation fraction")
    return float(value)


def checked_scores(raw: object, *, primary: bool) -> dict[str, float]:
    check(isinstance(raw, dict) and set(raw) <= set(SCORE_NAMES), "source validation metric keys")
    check(not primary or "NDCG@10" in raw, "missing source NDCG@10")
    return {key: score_fraction(value) for key, value in raw.items()}


def unlinked(path: Path) -> Path:
    path = Path(os.path.abspath(path))
    for parent in (*reversed(path.parents), path):
        check(not parent.is_symlink(), f"symlink: {parent}")
    return path


def check_label_documents(docs: Path, batches: dict[str, dict[str, str]]) -> None:
    plan = (docs / "mlflow-dashboard-plan.md").read_text()
    final = (docs / "final-test-plan.md").read_text()
    for batch, labels in batches.items():
        for selector, label in labels.items():
            check(f"| `{batch}` | {label} |" in plan, f"label not in dashboard plan: {label}")
            if batch in OPTIONAL:
                continue
            if batch == "training-mi-v1" and selector != "LightGCN":
                continue
            if batch == "kg-gnn-graph-check-v1":
                continue
            check(f"| {label} |" in final, f"label not in final-test-plan: {label}")


def verify_dashboard(source_root: Path, store: Path, docs: Path | None = None) -> dict:
    """Read only result.json evidence and MLflow entities. Never invoke the importer."""
    source_root, store = unlinked(source_root), unlinked(store)
    check(source_root.is_dir(), "missing source root")
    check(source_root != store and source_root not in store.parents and store not in source_root.parents,
          "source/store overlap")
    for name in ("mlflow.db", "import.lock", "artifacts"):
        unlinked(store / name)
    check((store / "mlflow.db").is_file(), "missing SQLite store")
    labels = LABELS | {b: l for b, l in OPTIONAL.items() if unlinked(source_root / b).exists()}
    check_label_documents(docs or Path(__file__).resolve().parents[1] / "docs", labels)
    paths = []
    for batch in labels:
        for i in RUN_NUMBERS.get(batch, range(1, 21)):
            path = unlinked(source_root / batch / "runs" / f"run-{i}" / "result.json")
            check(path.is_file(), f"missing source: {path}")
            paths.append((batch, f"run-{i}", path))
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_ENABLE_ASYNC_LOGGING"] = "false"
    from mlflow.entities import ViewType
    from mlflow.tracking import MlflowClient
    uri = "sqlite:///" + str(store / "mlflow.db")
    results = []
    batches, models, stages, seeds = Counter(), Counter(), Counter(), Counter()
    lock_fd = os.open(store / "import.lock", os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(lock_fd, "r") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        client = MlflowClient(tracking_uri=uri, registry_uri=uri)
        experiment = client.get_experiment_by_name("Musical_Instruments")
        check(experiment is not None and experiment.lifecycle_stage == "active", "missing active experiment")
        check(experiment.artifact_location == (store / "artifacts").as_uri(), "nonlocal artifact location")
        runs, token = [], None
        while True:
            page = client.search_runs([experiment.experiment_id], run_view_type=ViewType.ALL,
                                      max_results=1000, page_token=token)
            runs.extend(page)
            token = page.token
            if not token:
                break
        check(len(runs) == len(paths), f"expected {len(paths)} stored runs, got {len(runs)}")
        by_identity = {}
        for run in runs:
            identity = run.data.tags.get("import_identity")
            check(identity is not None and identity not in by_identity, f"duplicate/missing identity: {identity}")
            check(run.info.lifecycle_stage == "active" and run.info.status == "FINISHED", f"inactive/unfinished run: {identity}")
            check(run.info.artifact_uri == (store / "artifacts" / run.info.run_id / "artifacts").as_uri(),
                  f"unexpected run artifact URI: {identity}")
            by_identity[identity] = run
        for batch, source_id, path in paths:
            identity = f"{batch}/{source_id}"
            check(identity in by_identity, f"missing identity: {identity}")
            run = by_identity[identity]
            raw = path.read_bytes()
            source = json.loads(raw)
            spec = source["spec"]
            legacy = batch == "training-mi-v1"
            check(source["schema_version"] == ("amazon4u-training-run-result-v1" if legacy else "amazon4u-graph-check-run-v1"), f"schema: {identity}")
            check(source["status"] == "run_complete" and source["test_execution"] == "not_run_test_split_not_loaded", f"source status: {identity}")
            check(spec.get("design") == DESIGNS.get(batch), f"design: {identity}")
            label = labels[batch][spec["method" if legacy else "graph"]]
            expected_tags = {
                "batch": batch, "source_run_id": source_id, "import_identity": identity,
                "mlflow.runName": identity,
                "source_file": str(path), "source_sha256": hashlib.sha256(raw).hexdigest(),
                "model": label, "condition": spec["condition"], "schema_version": source["schema_version"],
                "source_status": "run_complete", "split": "validation", "import_version": "1",
                "stop_reason": source.get("stop_reason", source["status"]), "import_state": "complete",
            }
            if batch in OPTIONAL:
                expected_tags["source_profile"] = batch
            else:
                check("source_profile" not in run.data.tags, f"unexpected profile: {identity}")
            if "stage" in spec:
                expected_tags["stage"] = spec["stage"]
            else:
                check("stage" not in run.data.tags, f"invented stage: {identity}")
            for key, value in expected_tags.items():
                check(run.data.tags.get(key) == value, f"tag {key}: {identity}")
            check(run.data.params == {k: "null" if v is None else str(v) for k, v in spec.items()}, f"params: {identity}")
            check(len(source["epochs"]) == source["epochs_run"], f"source epoch count: {identity}")
            selected = source["selected_epoch"]
            check(type(selected) is int and 1 <= selected <= len(source["epochs"]), f"source selected epoch: {identity}")
            scores, losses = [], []
            selected_epoch_values = {}
            for step, epoch in enumerate(source["epochs"], 1):
                check(epoch["epoch"] == step, f"source epoch order: {identity}")
                losses.append((step, step, epoch["mean_total_loss"]))
                if legacy:
                    score = score_fraction(epoch["score"])
                    epoch_values = checked_scores(epoch["validation"]["overall_metrics"], primary=False) if "validation" in epoch else {}
                    check("NDCG@10" not in epoch_values or epoch_values["NDCG@10"] == score,
                          f"source epoch score conflict: {identity}")
                    epoch_values["NDCG@10"] = score
                else:
                    epoch_values = checked_scores(epoch["overall_metrics"], primary=True)
                    score = epoch_values["NDCG@10"]
                scores.append(score)
                if step == selected:
                    selected_epoch_values = epoch_values
            check(selected == scores.index(max(scores)) + 1, f"source first maximum: {identity}")
            if legacy:
                values = {"NDCG@10": score_fraction(source["best_validation_NDCG@10"])}
                if "selected_validation" in source:
                    summary = checked_scores(source["selected_validation"]["overall_metrics"], primary=False)
                    check("NDCG@10" not in summary or summary["NDCG@10"] == values["NDCG@10"],
                          f"source best score conflict: {identity}")
                    values.update(summary)
            else:
                values = checked_scores(source["selected_validation"], primary=True)
            for key in selected_epoch_values.keys() & values.keys():
                check(math.isclose(selected_epoch_values[key], values[key], rel_tol=0, abs_tol=1e-12),
                      f"source selected metric conflict: {identity}/{key}")
            values = {**selected_epoch_values, **values}
            expected = {SCORE_NAMES[k]: [(0, 0, v)] for k, v in values.items()}
            expected.update({"selected_epoch": [(0, 0, selected)],
                             "epochs_run": [(0, 0, source["epochs_run"])],
                             "best_validation_ndcg_at_10": [(0, 0, values["NDCG@10"])]})
            expected["epoch_loss"] = losses
            expected["epoch_validation_ndcg_at_10"] = [(step, step, score) for step, score in enumerate(scores, 1)]
            check(set(run.data.metrics) == set(expected), f"summary metric names: {identity}")
            for key, points in expected.items():
                history = client.get_metric_history(run.info.run_id, key)
                actual = sorted((p.step, p.timestamp, p.value) for p in history)
                check(actual == sorted(points), f"history {key}: {identity}")
                check(run.data.metrics[key] == points[-1][2], f"latest metric {key}: {identity}")
            check(not client.list_artifacts(run.info.run_id), f"unexpected uploaded artifacts: {identity}")
            batches[batch] += 1
            models[label] += 1
            stages[spec.get("stage", "omitted")] += 1
            seeds[str(spec["seed"])] += 1
            results.append({"identity": identity, "model": label, "verified": True,
                            "source_sha256": expected_tags["source_sha256"],
                            "summary_metrics": len(values) + 3, "epoch_points": len(source["epochs"]) * 2})
        check(set(by_identity) == {f"{b}/{r}" for b, r, _ in paths}, "unexpected identities")
    check(dict(batches) == {b: len(RUN_NUMBERS.get(b, range(1, 21))) for b in labels}, "batch counts")
    check(len(models) == sum(len(l) for l in labels.values()), "model label count")
    return {"verified": True, "source_count": len(paths), "stored_count": len(runs),
            "batch_counts": dict(batches), "model_counts": dict(models),
            "stage_counts": dict(stages), "seed_counts": dict(seeds), "results": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--store", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = verify_dashboard(args.source_root, args.store)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        print(json.dumps({"verified": False, "error": str(exc)}, sort_keys=True))
        raise SystemExit(1) from exc
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
