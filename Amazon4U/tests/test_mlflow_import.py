from dataclasses import FrozenInstanceError
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import mlflow_import as loader
import verify_mlflow_dashboard as verifier

V3 = "kg-gnn-v3-training-v1"


def fixture(batch, model="kg_v2_c", *, condition="all_ratings", seed=42, lr=0.001):
    legacy = batch == "training-mi-v1"
    spec = {"condition": condition, "seed": seed, "learning_rate": lr,
            "batch_size": 2048 if model == "LightGCN" else 1024,
            "dataset_manifest_sha256": "a" * 64}
    if batch != "kg-gnn-graph-check-v1":
        spec["stage"] = "tuning" if seed == 42 else "final"
    if legacy:
        spec.update({"method": model, "category": "Musical_Instruments", "checkpoint_every": 20 if model == "LightGCN" else 10,
                     "protocol_version": "amazon4u-protocol-v2.1.0", "schema": "amazon4u-training-run-result-v1", "validation_frequency": 1})
    else:
        spec.update({"graph": model, "graph_facts_manifest_sha256": None if model == "no_metadata" else "b" * 64})
        if batch == "nomatrix-training-v1":
            spec["design"] = "no_matrices"
        if batch == "attention-training-v1":
            spec["design"] = "no_matrices_attention"
        if batch == "time-training-v1":
            spec["design"] = "no_matrices_time"
        if batch == V3:
            spec["design"] = "no_matrices"
    selected = {"NDCG@5": 0.02, "NDCG@10": 0.03, "NDCG@20": 0.04,
                "HitRate@5": 0.04, "HitRate@10": 0.06, "HitRate@20": 0.08, "CatalogCoverage@10": 0.15}
    epochs = []
    for i, score in ((1, 0.03), (2, 0.02)):
        metrics = dict(selected, **{"NDCG@10": score})
        epoch = {"epoch": i, "mean_total_loss": 0.6 / i, "seconds": 0.1, "empty_pool_skips": 0}
        if legacy:
            epoch.update({"score": score, "validation": {"overall_metrics": metrics, "audit": {}},
                          "optimizer_steps": 2, "peak_gpu_allocated_bytes": 0, "peak_host_bytes": 0})
        else:
            epoch["overall_metrics"] = metrics
        epochs.append(epoch)
    result = {"spec": spec, "schema_version": "amazon4u-training-run-result-v1" if legacy else "amazon4u-graph-check-run-v1",
              "status": "run_complete", "test_execution": "not_run_test_split_not_loaded",
              "epochs_run": 2, "selected_epoch": 1, "epochs": epochs,
              "selected_validation": {"overall_metrics": selected, "audit": {}} if legacy else selected}
    if legacy:
        result["best_validation_NDCG@10"] = 0.03
    else:
        result.update({"split": "validation", "stop_reason": "patience", "elapsed_seconds": 0.2})
    return result


def write_sources(root):
    for batch in loader.BATCHES:
        if batch == "kg-gnn-graph-check-v1":
            specs = [(g, c, 42, 0.001) for g in ("no_metadata", "kg_v2_c") for c in ("all_ratings", "rating_ge_4")]
            start = 3
        else:
            models = ("LightGCN", "Heterogeneous KG+GNN") if batch == "training-mi-v1" else ("kg_v2_c", "no_metadata")
            specs = [(m, c, s, lr) for m in models for c in ("all_ratings", "rating_ge_4")
                     for s, lr in ((42, 0.0005), (42, 0.001), (42, 0.002), (2026, 0.001), (3407, 0.001))]
            start = 1
        for i, (model, condition, seed, lr) in enumerate(specs, start):
            path = root / batch / "runs" / f"run-{i}" / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(fixture(batch, model, condition=condition, seed=seed, lr=lr)))
    for batch, name in (("gpu-ready-v1", "run-1"), ("kg-gnn-graph-check-v1", "run-1")):
        path = root / batch / "runs" / name / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text("NOT AN APPROVED RESULT")


def snapshot(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "directory"
            for p in root.rglob("*")}


class ParseResultTests(unittest.TestCase):
    def parse(self, data, batch="training-mi-v1", run="run-1"):
        return loader.parse_result(json.dumps(data).encode(), batch, run, Path("/evidence/result.json"))

    def test_all_eight_historical_labels_and_immutable_domain(self):
        expected = [
            ("training-mi-v1", "LightGCN", "LightGCN"),
            ("training-mi-v1", "Heterogeneous KG+GNN", "KG + GNN (KG-v1, earlier)"),
            ("research-training-v1", "kg_v2_c", "KG + GNN"),
            ("research-training-v1", "no_metadata", "KG + GNN no facts"),
            ("nomatrix-training-v1", "kg_v2_c", "New KG + GNN"),
            ("nomatrix-training-v1", "no_metadata", "New KG + GNN no facts"),
            ("kg-gnn-graph-check-v1", "kg_v2_c", "KG + GNN (graph check)"),
            ("kg-gnn-graph-check-v1", "no_metadata", "KG + GNN no facts (graph check)"),
        ]
        for batch, model, label in expected:
            with self.subTest(batch=batch, model=model):
                record = self.parse(fixture(batch, model), batch, "run-3" if batch.startswith("kg-") else "run-1")
                self.assertEqual(dict(record.tags)["model"], label)
                self.assertEqual("stage" in dict(record.tags), not batch.startswith("kg-"))
                self.assertEqual(dict(record.summary_metrics)["validation_ndcg_at_10"], 0.03)
                self.assertEqual(dict(record.summary_metrics)["selected_epoch"], 1)
                self.assertEqual(len(record.summary_metrics), 10)
                self.assertEqual([(p.step, p.value) for p in record.epoch_metrics if p.name == "epoch_loss"], [(1, 0.6), (2, 0.3)])
                with self.assertRaises(FrozenInstanceError):
                    record.batch = "changed"
                with self.assertRaises(FrozenInstanceError):
                    record.epoch_metrics[0].value = 9

    def test_attention_profile_labels_only_its_design_and_stays_out_of_the_default_import(self):
        data = fixture("attention-training-v1", "kg_v2_c")
        record = loader.parse_result(json.dumps(data).encode(), "attention-training-v1", "run-11",
                                     Path("/evidence/result.json"), profile="attention-training-v1")
        self.assertEqual(dict(record.tags)["model"], "Attention KG + GNN")
        self.assertEqual(dict(record.tags)["source_profile"], "attention-training-v1")
        for design in ("no_matrices", None):
            changed = dict(data, spec={k: v for k, v in dict(data["spec"], design=design).items() if v is not None})
            with self.subTest(design=design), self.assertRaises(ValueError):
                loader.parse_result(json.dumps(changed).encode(), "attention-training-v1", "run-2",
                                    Path("/evidence/result.json"), profile="attention-training-v1")
        with self.assertRaisesRegex(ValueError, "explicit source profile"):
            loader.parse_result(json.dumps(data).encode(), "attention-training-v1", "run-2", Path("/e"))
        self.assertNotIn("attention-training-v1", loader.BATCHES)

    def test_time_profile_labels_only_its_design_and_stays_out_of_the_default_import(self):
        data = fixture("time-training-v1", "kg_v2_c")
        record = loader.parse_result(json.dumps(data).encode(), "time-training-v1", "run-6",
                                     Path("/evidence/result.json"), profile="time-training-v1")
        self.assertEqual(dict(record.tags)["model"], "Time KG + GNN")
        changed = dict(data, spec=dict(data["spec"], design="no_matrices"))
        with self.assertRaises(ValueError):
            loader.parse_result(json.dumps(changed).encode(), "time-training-v1", "run-1",
                                Path("/evidence/result.json"), profile="time-training-v1")
        self.assertNotIn("time-training-v1", loader.BATCHES)

    def test_v3_profile_labels_step_4_models_and_stays_out_of_the_default_import(self):
        for graph, label in (("kg_v3", "KG + GNN"), ("no_metadata", "KG + GNN no facts")):
            for seed in (42, 2026, 3407):
                data = fixture(V3, graph, seed=seed)
                record = loader.parse_result(json.dumps(data).encode(), V3, "run-1", Path("/e/result.json"), profile=V3)
                tags = dict(record.tags)
                self.assertEqual((tags["model"], tags["source_profile"], tags["stage"]),
                                 (label, V3, "tuning" if seed == 42 else "final"))
        with self.assertRaisesRegex(ValueError, "explicit source profile"):
            loader.parse_result(json.dumps(fixture(V3, "kg_v3")).encode(), V3, "run-1", Path("/e"))
        self.assertNotIn(V3, loader.BATCHES)

    def test_v3_profile_rejects_legacy_graphs_designs_and_stages(self):
        data = fixture(V3, "kg_v3")
        for change in ({"graph": "kg_v2_c"}, {"graph": "kg_v1"}, {"design": "frozen"},
                       {"design": "no_matrices_attention"}, {"stage": "final"}):
            bad = dict(data, spec=dict(data["spec"], **change))
            with self.subTest(change=change), self.assertRaises(ValueError):
                loader.parse_result(json.dumps(bad).encode(), V3, "run-1", Path("/e"), profile=V3)

    def test_importer_loads_no_retired_v2_module(self):
        root = SCRIPTS.parent
        retired = json.loads((root / "configs/retire-v2-amendment.json").read_text())["retired_modules"]
        code = "import json, sys; sys.path.insert(0, 'scripts'); import mlflow_import; print(json.dumps(sorted(sys.modules)))"
        loaded = set(json.loads(subprocess.run([sys.executable, "-c", code], cwd=root, capture_output=True,
                                               text=True, check=True).stdout))
        names = set(retired) | {m.split(".", 1)[1] for m in retired}
        self.assertEqual(sorted(loaded & names), [])

    def test_fail_closed_on_schema_identity_status_design_and_stage(self):
        cases = [
            ("schema_version", "unknown"), ("status", "running"),
            ("test_execution", "test_run"), ("spec.method", "MF"),
            ("spec.category", "Electronics"), ("spec.stage", "test"),
            ("spec.seed", True), ("spec.batch_size", 5),
            ("spec.learning_rate", 0), ("spec.dataset_manifest_sha256", "bad"),
            ("spec.design", "no_matrices"), ("selected_epoch", 3),
            ("epochs_run", 3), ("spec.validation_frequency", True),
        ]
        for key, value in cases:
            with self.subTest(key=key):
                data = fixture("training-mi-v1", "LightGCN")
                if key.startswith("spec."):
                    data["spec"][key[5:]] = value
                else:
                    data[key] = value
                with self.assertRaises(ValueError):
                    self.parse(data)
        for batch in ("research-training-v1", "nomatrix-training-v1", "kg-gnn-graph-check-v1"):
            for key, value in (("graph", "unknown"), ("design", "unknown"), ("stage", "test")):
                data = fixture(batch)
                data["spec"][key] = value
                with self.assertRaises(ValueError):
                    self.parse(data, batch, "run-3")
        with self.assertRaises(ValueError):
            self.parse(fixture("training-mi-v1", "LightGCN"), "gpu-ready-v1")
        with self.assertRaises(ValueError):
            self.parse(fixture("kg-gnn-graph-check-v1"), "kg-gnn-graph-check-v1", "run-1")

    def test_rejects_malformed_metrics_epochs_and_json(self):
        for batch, model in (("training-mi-v1", "LightGCN"), ("research-training-v1", "kg_v2_c")):
            for bad in (float("nan"), float("inf"), -0.1, True, "0.03", None, 1.01):
                data = fixture(batch, model)
                values = data["selected_validation"]["overall_metrics"] if batch.startswith("training") else data["selected_validation"]
                values["NDCG@10"] = bad
                with self.subTest(batch=batch, bad=bad), self.assertRaises(ValueError):
                    self.parse(data, batch)
            for field, bad in (("epoch", 2), ("mean_total_loss", "0.3"), ("mean_total_loss", float("inf")),
                               ("seconds", -1), ("empty_pool_skips", True)):
                data = fixture(batch, model)
                data["epochs"][0][field] = bad
                with self.subTest(field=field), self.assertRaises(ValueError):
                    self.parse(data, batch)
            data = fixture(batch, model)
            data["selected_epoch"] = 2
            with self.assertRaises(ValueError):
                self.parse(data, batch)
        for raw in (b'{"a": 1, "a": 2}', b'[]', b'null', b'{', b'\xff'):
            with self.assertRaises(ValueError):
                loader.parse_result(raw, "training-mi-v1", "run-1", Path("/source"))

    def test_optional_secondary_metrics_in_selected_and_epoch_maps(self):
        for batch, model in (("training-mi-v1", "LightGCN"), ("research-training-v1", "kg_v2_c")):
            data = fixture(batch, model)
            legacy = batch == "training-mi-v1"
            summary = data["selected_validation"]["overall_metrics"] if legacy else data["selected_validation"]
            summary.clear()
            summary.update({"NDCG@10": 0.03, "HitRate@10": 0.06})
            for epoch in data["epochs"]:
                values = epoch["validation"]["overall_metrics"] if legacy else epoch["overall_metrics"]
                primary = values["NDCG@10"]
                values.clear()
                values["NDCG@10"] = primary
            selected_values = data["epochs"][0]["validation"]["overall_metrics"] if legacy else data["epochs"][0]["overall_metrics"]
            selected_values["NDCG@5"] = 0.02
            with self.subTest(batch=batch):
                record = self.parse(data, batch)
                self.assertEqual(dict(record.summary_metrics), {
                    "selected_epoch": 1.0, "epochs_run": 2.0, "best_validation_ndcg_at_10": 0.03,
                    "validation_ndcg_at_10": 0.03, "validation_hitrate_at_10": 0.06,
                    "validation_ndcg_at_5": 0.02})
                self.assertEqual([(p.step, p.value) for p in record.epoch_metrics if p.name == "epoch_loss"],
                                 [(1, 0.6), (2, 0.3)])

    def test_legacy_absent_selected_and_epoch_validation(self):
        data = fixture("training-mi-v1", "LightGCN")
        del data["selected_validation"]
        record = self.parse(data)
        self.assertEqual(dict(record.summary_metrics)["validation_hitrate_at_10"], 0.06)
        for epoch in data["epochs"]:
            del epoch["validation"]
        record = self.parse(data)
        self.assertEqual(dict(record.summary_metrics), {
            "selected_epoch": 1.0, "epochs_run": 2.0,
            "best_validation_ndcg_at_10": 0.03, "validation_ndcg_at_10": 0.03})
        data["selected_validation"] = {"overall_metrics": {"HitRate@10": 0.06}}
        self.assertEqual(dict(self.parse(data).summary_metrics)["validation_hitrate_at_10"], 0.06)
        data["epochs"][1]["score"] = 0.03
        self.assertEqual(dict(self.parse(data).summary_metrics)["selected_epoch"], 1)
        data["selected_epoch"] = 2
        with self.assertRaises(ValueError):
            self.parse(data)

    def test_optional_metric_contradictions_unknown_keys_and_missing_primaries(self):
        for batch, model in (("training-mi-v1", "LightGCN"), ("research-training-v1", "kg_v2_c")):
            for change in ("secondary_conflict", "unknown_selected", "unknown_epoch", "bad_secondary", "primary_conflict"):
                data = fixture(batch, model)
                legacy = batch == "training-mi-v1"
                summary = data["selected_validation"]["overall_metrics"] if legacy else data["selected_validation"]
                epoch = data["epochs"][0]["validation"]["overall_metrics"] if legacy else data["epochs"][0]["overall_metrics"]
                if change == "secondary_conflict":
                    summary["HitRate@10"] = 0.07
                elif change == "unknown_selected":
                    summary["unknown@10"] = 0.1
                elif change == "unknown_epoch":
                    epoch["test_NDCG@10"] = 0.1
                elif change == "bad_secondary":
                    epoch["HitRate@5"] = 1.01
                else:
                    epoch["NDCG@10"] = 0.04
                with self.subTest(batch=batch, change=change), self.assertRaises(ValueError):
                    self.parse(data, batch)
        for location in ("selected_validation", "epoch"):
            data = fixture("research-training-v1")
            values = data["selected_validation"] if location == "selected_validation" else data["epochs"][0]["overall_metrics"]
            del values["NDCG@10"]
            with self.assertRaises(ValueError):
                self.parse(data, "research-training-v1")

    def test_explicit_new_batch_profile_normalizes_without_mlflow(self):
        record = loader.parse_result(json.dumps(fixture("research-training-v1")).encode(),
                                     "research-training-v2", "run-101", Path("/evidence/result.json"),
                                     profile="research-training-v1")
        self.assertEqual(record.identity, "research-training-v2/run-101")
        self.assertEqual(dict(record.tags)["source_profile"], "research-training-v1")
        self.assertEqual(dict(record.tags)["model"], "KG + GNN")
        code = (
            "import sys,json; from pathlib import Path; sys.path.insert(0,sys.argv[1]); "
            "import mlflow_import; "
            "r=mlflow_import.parse_result(sys.argv[2].encode(),'research-training-v2','run-101',"
            "Path('/evidence/result.json'),profile='research-training-v1'); "
            "assert r.identity=='research-training-v2/run-101'; assert 'mlflow' not in sys.modules"
        )
        subprocess.run([sys.executable, "-B", "-c", code, str(SCRIPTS), json.dumps(fixture("research-training-v1"))],
                       check=True, capture_output=True)


    def test_normalization_does_not_import_mlflow(self):
        code = "import sys,os; sys.path.insert(0,sys.argv[1]); import mlflow_import; assert 'mlflow' not in sys.modules; assert os.environ['MLFLOW_DISABLE_TELEMETRY']=='true'"
        subprocess.run([sys.executable, "-B", "-c", code, str(SCRIPTS)],
                       env=dict(os.environ, MLFLOW_DISABLE_TELEMETRY="false"), check=True, capture_output=True)


class LocalStoreTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / "reports"
        self.store = self.base / "data/mlflow"
        write_sources(self.source)
        self.before = snapshot(self.source)
        self.env = patch.dict(os.environ, {
            "MLFLOW_TRACKING_URI": "https://tracking.invalid/remote",
            "MLFLOW_REGISTRY_URI": "https://registry.invalid/remote",
            "MLFLOW_ARTIFACTS_DESTINATION": "s3://never-upload",
            "MLFLOW_DISABLE_TELEMETRY": "false", "MLFLOW_ENABLE_ASYNC_LOGGING": "true",
        })
        self.env.start()
        self.addCleanup(self.env.stop)
        self.sockets = patch.object(socket.socket, "connect", side_effect=AssertionError("outbound socket blocked"))
        self.sockets.start()
        self.addCleanup(self.sockets.stop)
        self.connections = patch.object(socket, "create_connection", side_effect=AssertionError("outbound connection blocked"))
        self.connections.start()
        self.addCleanup(self.connections.stop)
        self.batch = ("kg-gnn-graph-check-v1",)

    def tearDown(self):
        self.assertEqual(snapshot(self.source), self.before)

    def client(self):
        return loader.local_client(self.store)

    def runs(self):
        client = self.client()
        experiment = client.get_experiment_by_name(loader.EXPERIMENT)
        return loader.all_runs(client, experiment.experiment_id)

    def add_new_batch(self, profile="research-training-v1", batch="research-training-v2", run_ids=("run-101",)):
        model = "LightGCN" if profile == "training-mi-v1" else "kg_v2_c"
        for run_id in run_ids:
            path = self.source / batch / "runs" / run_id / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(fixture(profile, model)))
        self.before = snapshot(self.source)
        return (batch,)

    def test_new_batch_api_profiles_repeat_and_historical_coexistence(self):
        for i, profile in enumerate(loader.BATCHES):
            batch = self.add_new_batch(profile, f"downloaded-training-{i}", ("run-101", "run-2"))
            self.assertEqual(loader.import_runs(self.source, self.store, batch, profile=profile),
                             {"created": 2, "recovered": 0, "skipped": 0})
            self.assertEqual(loader.import_runs(self.source, self.store, batch, profile=profile),
                             {"created": 0, "recovered": 0, "skipped": 2})
        run = self.runs()[0]
        self.client().set_tag(run.info.run_id, "mlflow.note.content", "Keep new batch notes")
        self.assertEqual(loader.import_runs(self.source, self.store), {"created": 64, "recovered": 0, "skipped": 0})
        self.assertEqual(loader.import_runs(self.source, self.store), {"created": 0, "recovered": 0, "skipped": 64})
        self.assertEqual(loader.import_runs(self.source, self.store, ("kg-gnn-graph-check-v1",),
                                            profile="kg-gnn-graph-check-v1"),
                         {"created": 0, "recovered": 0, "skipped": 4})
        self.assertEqual(len(self.runs()), 72)
        identities = {r.data.tags["import_identity"] for r in self.runs()}
        self.assertNotIn("kg-gnn-graph-check-v1/run-1", identities)
        self.assertNotIn("kg-gnn-graph-check-v1/run-2", identities)
        self.assertFalse(any(identity.startswith("gpu-ready-v1/") for identity in identities))
        self.assertEqual(self.client().get_run(run.info.run_id).data.tags["mlflow.note.content"], "Keep new batch notes")
        with self.assertRaisesRegex(ValueError, "expected 64 stored runs"):
            verifier.verify_dashboard(self.source, self.store)
        self.client().delete_tag(run.info.run_id, "source_profile")
        with self.assertRaises(ValueError):
            loader.import_runs(self.source, self.store)

    def test_new_batch_cli_repeat_and_explicit_selection(self):
        batch = self.add_new_batch(run_ids=("run-101", "run-21"))
        ignored = self.source / batch[0] / "runs" / "not-a-run" / "held-out.json"
        ignored.parent.mkdir()
        ignored.write_text("NOT A TRAINING RESULT")
        self.before = snapshot(self.source)
        code = (
            "import runpy,socket,sys; from unittest.mock import patch; "
            "patch.object(socket.socket,'connect',side_effect=AssertionError('network forbidden')).start(); "
            "patch.object(socket,'create_connection',side_effect=AssertionError('network forbidden')).start(); "
            "sys.argv=[sys.argv[1]]+sys.argv[2:]; runpy.run_path(sys.argv[0],run_name='__main__')"
        )
        command = [sys.executable, "-B", "-c", code, str(SCRIPTS / "mlflow_import.py"),
                   "--source-root", str(self.source), "--store", str(self.store)]
        for expected in ({"created": 2, "recovered": 0, "skipped": 0}, {"created": 0, "recovered": 0, "skipped": 2}):
            result = subprocess.run(command + ["--batch", batch[0], "--profile", "research-training-v1"],
                                    check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(result.stdout), expected)
        for args in (["--profile", "research-training-v1"],
                     ["--batch", batch[0], "--batch", "training-mi-v1", "--profile", "research-training-v1"],
                     ["--batch", "../escape", "--profile", "research-training-v1"],
                     ["--batch", "gpu-ready-v1", "--profile", "research-training-v1"]):
            result = subprocess.run(command + args, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(self.runs()), 2)

    def test_new_batch_recovery_preserves_notes_and_history(self):
        from mlflow.tracking import MlflowClient
        batch = self.add_new_batch()
        original = MlflowClient.set_terminated
        def crash(client, *args, **kwargs):
            original(client, *args, **kwargs)
            raise RuntimeError("new batch interruption")
        with patch.object(MlflowClient, "set_terminated", crash), self.assertRaises(RuntimeError):
            loader.import_runs(self.source, self.store, batch, profile="research-training-v1")
        run = self.runs()[0]
        self.client().set_tag(run.info.run_id, "mlflow.note.content", "Keep recovery notes")
        self.assertEqual(loader.import_runs(self.source, self.store, batch, profile="research-training-v1"),
                         {"created": 0, "recovered": 1, "skipped": 0})
        self.assertEqual(loader.import_runs(self.source, self.store, batch, profile="research-training-v1"),
                         {"created": 0, "recovered": 0, "skipped": 1})
        self.assertEqual(len(self.runs()), 1)
        self.assertEqual(self.client().get_run(run.info.run_id).data.tags["mlflow.note.content"], "Keep recovery notes")
        self.assertEqual([(p.step, p.value) for p in self.client().get_metric_history(run.info.run_id, "epoch_loss")],
                         [(1, 0.6), (2, 0.3)])

    def test_new_batch_rejects_unsafe_empty_symlink_and_held_out_sources(self):
        for batch, profile in (("../escape", "research-training-v1"), ("/absolute", "research-training-v1"),
                               ("bad/name", "research-training-v1"), ("", "research-training-v1"),
                               ("gpu-ready-v1", "research-training-v1"),
                               ("new-batch", None), ("new-batch", "unknown"),
                               ("kg-gnn-graph-check-v1", "research-training-v1")):
            with self.subTest(batch=batch, profile=profile), self.assertRaises(ValueError):
                loader.import_runs(self.source, self.store, (batch,), profile=profile)
        with self.assertRaises(ValueError):
            loader.import_runs(self.source, self.store, profile="research-training-v1")
        empty = self.source / "empty-batch" / "runs"
        empty.mkdir(parents=True)
        self.before = snapshot(self.source)
        with self.assertRaises(ValueError):
            loader.import_runs(self.source, self.store, ("empty-batch",), profile="research-training-v1")
        self.assertFalse(self.store.exists())
        batch = self.add_new_batch()
        path = self.source / batch[0] / "runs" / "run-101" / "result.json"
        data = json.loads(path.read_text())
        data["split"] = "test"
        path.write_text(json.dumps(data))
        self.before = snapshot(self.source)
        with self.assertRaises(ValueError):
            loader.import_runs(self.source, self.store, batch, profile="research-training-v1")
        path.unlink()
        path.symlink_to(self.source / "research-training-v1" / "runs" / "run-1" / "result.json")
        self.before = snapshot(self.source)
        with self.assertRaisesRegex(ValueError, "symlink"):
            loader.import_runs(self.source, self.store, batch, profile="research-training-v1")
        path.unlink()
        path.write_text(json.dumps(fixture("research-training-v1")))
        link = path.parent.parent / "run-102"
        link.symlink_to(path.parent, target_is_directory=True)
        self.before = snapshot(self.source)
        with self.assertRaisesRegex(ValueError, "symlink"):
            loader.import_runs(self.source, self.store, batch, profile="research-training-v1")
        self.assertFalse(self.store.exists())

    def test_independent_verifier_optional_and_minimal_legacy_metrics(self):
        variants = ("selected_absent", "maps_absent", "partial", "summary_only")
        for i, variant in enumerate(variants, 1):
            path = self.source / "training-mi-v1" / "runs" / f"run-{i}" / "result.json"
            data = json.loads(path.read_text())
            if variant in ("selected_absent", "maps_absent"):
                del data["selected_validation"]
            if variant in ("maps_absent", "summary_only"):
                for epoch in data["epochs"]:
                    del epoch["validation"]
            if variant == "partial":
                data["selected_validation"]["overall_metrics"] = {"HitRate@10": 0.06}
                for epoch in data["epochs"]:
                    epoch["validation"]["overall_metrics"] = {"NDCG@5": 0.02}
            path.write_text(json.dumps(data))
        path = self.source / "research-training-v1" / "runs" / "run-1" / "result.json"
        data = json.loads(path.read_text())
        data["selected_validation"] = {"NDCG@10": 0.03, "HitRate@10": 0.06}
        for epoch in data["epochs"]:
            epoch["overall_metrics"] = {"NDCG@10": epoch["overall_metrics"]["NDCG@10"], "NDCG@5": 0.02}
        path.write_text(json.dumps(data))
        self.before = snapshot(self.source)
        loader.import_runs(self.source, self.store)
        with patch.object(loader, "parse_result", side_effect=AssertionError("verifier must be independent")):
            report = verifier.verify_dashboard(self.source, self.store)
        summaries = {r["identity"]: r["summary_metrics"] for r in report["results"]}
        self.assertEqual(summaries["training-mi-v1/run-2"], 4)
        self.assertEqual(summaries["training-mi-v1/run-3"], 6)
        self.assertEqual(summaries["research-training-v1/run-1"], 6)
        self.assertEqual(loader.import_runs(self.source, self.store), {"created": 0, "recovered": 0, "skipped": 64})

    def test_independent_verifier_rejects_optional_metric_contradictions(self):
        loader.import_runs(self.source, self.store)
        run = next(r for r in self.runs() if r.data.tags["import_identity"] == "training-mi-v1/run-1")
        path = self.source / "training-mi-v1" / "runs" / "run-1" / "result.json"
        original = path.read_bytes()
        for change in ("summary_conflict", "epoch_conflict", "unknown_key", "invalid_fraction"):
            data = json.loads(original)
            if change == "summary_conflict":
                data["selected_validation"]["overall_metrics"]["HitRate@10"] = 0.07
            elif change == "epoch_conflict":
                data["epochs"][0]["validation"]["overall_metrics"]["NDCG@10"] = 0.04
            elif change == "unknown_key":
                data["selected_validation"]["overall_metrics"]["unknown@10"] = 0.1
            else:
                data["epochs"][1]["validation"]["overall_metrics"]["HitRate@5"] = 1.1
            path.write_text(json.dumps(data))
            self.before = snapshot(self.source)
            self.client().set_tag(run.info.run_id, "source_sha256", hashlib.sha256(path.read_bytes()).hexdigest())
            with self.subTest(change=change), self.assertRaises(ValueError):
                verifier.verify_dashboard(self.source, self.store)
        path.write_bytes(original)
        self.before = snapshot(self.source)
        self.client().set_tag(run.info.run_id, "source_sha256", hashlib.sha256(original).hexdigest())
        self.assertTrue(verifier.verify_dashboard(self.source, self.store)["verified"])

    def test_verifier_requires_exactly_the_attention_runs_when_their_folder_exists(self):
        batch = "attention-training-v1"
        specs = [(c, s, lr) for c in ("all_ratings", "rating_ge_4")
                 for s, lr in ((42, 0.0005), (42, 0.001), (42, 0.002), (2026, 0.001), (3407, 0.001))]
        for i, (condition, seed, lr) in enumerate(specs, 2):
            path = self.source / batch / "runs" / f"run-{i}" / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(fixture(batch, condition=condition, seed=seed, lr=lr)))
        self.before = snapshot(self.source)
        loader.import_runs(self.source, self.store)
        with self.assertRaisesRegex(ValueError, "expected 74 stored runs, got 64"):
            verifier.verify_dashboard(self.source, self.store)
        self.assertEqual(loader.import_runs(self.source, self.store, (batch,), profile=batch),
                         {"created": 10, "recovered": 0, "skipped": 0})
        report = verifier.verify_dashboard(self.source, self.store)
        self.assertEqual((report["stored_count"], report["batch_counts"][batch]), (74, 10))
        self.assertEqual(report["model_counts"]["Attention KG + GNN"], 10)
        run = next(r for r in self.runs() if r.data.tags["import_identity"] == f"{batch}/run-2")
        self.client().delete_tag(run.info.run_id, "source_profile")
        with self.assertRaisesRegex(ValueError, "tag source_profile"):
            verifier.verify_dashboard(self.source, self.store)

    def test_verifier_requires_exactly_the_time_runs_when_their_folder_exists(self):
        batch = "time-training-v1"
        specs = [(42, 0.0005), (42, 0.001), (42, 0.002), (2026, 0.001), (3407, 0.001)]
        for i, (seed, lr) in zip((6, 2, 3, 4, 5), specs):
            path = self.source / batch / "runs" / f"run-{i}" / "result.json"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps(fixture(batch, condition="all_ratings", seed=seed, lr=lr)))
        self.before = snapshot(self.source)
        loader.import_runs(self.source, self.store)
        with self.assertRaisesRegex(ValueError, "expected 69 stored runs, got 64"):
            verifier.verify_dashboard(self.source, self.store)
        self.assertEqual(loader.import_runs(self.source, self.store, (batch,), profile=batch),
                         {"created": 5, "recovered": 0, "skipped": 0})
        report = verifier.verify_dashboard(self.source, self.store)
        self.assertEqual((report["stored_count"], report["batch_counts"][batch]), (69, 5))
        self.assertEqual(report["model_counts"]["Time KG + GNN"], 5)

    def test_all_64_repeated_import_and_independent_verifier(self):
        self.assertEqual(loader.import_runs(self.source, self.store), {"created": 64, "recovered": 0, "skipped": 0})
        self.assertEqual(loader.import_runs(self.source, self.store), {"created": 0, "recovered": 0, "skipped": 64})
        report = verifier.verify_dashboard(self.source, self.store)
        self.assertTrue(report["verified"])
        self.assertEqual(report["source_count"], 64)
        self.assertEqual(len(report["model_counts"]), 8)
        self.assertEqual(report["stage_counts"], {"tuning": 36, "final": 24, "omitted": 4})
        self.assertEqual(os.environ["MLFLOW_DISABLE_TELEMETRY"], "true")
        self.assertEqual(self.client().tracking_uri, "sqlite:///" + str(self.store / "mlflow.db"))
        self.assertEqual(self.client()._registry_uri, self.client().tracking_uri)
        run = self.runs()[0]
        self.client().set_tag(run.info.run_id, "model", "incorrect label")
        with self.assertRaisesRegex(ValueError, "tag model"):
            verifier.verify_dashboard(self.source, self.store)
        self.client().set_tag(run.info.run_id, "model", run.data.tags["model"])
        self.client().set_tag(run.info.run_id, "mlflow.note.content", "Keep my notes")
        loader.import_runs(self.source, self.store)
        self.assertEqual(self.client().get_run(run.info.run_id).data.tags["mlflow.note.content"], "Keep my notes")
        self.client().log_metric(run.info.run_id, "epoch_loss", 999, timestamp=99, step=99)
        with self.assertRaisesRegex(ValueError, "history epoch_loss"):
            verifier.verify_dashboard(self.source, self.store)
        with self.assertRaisesRegex(ValueError, "stored metric conflict"):
            loader.import_runs(self.source, self.store)

    def test_interrupted_batch_recovery_preserves_run_notes_and_history(self):
        from mlflow.tracking import MlflowClient
        original = MlflowClient.log_batch
        calls = 0

        def crash_after_committed_write(client, *args, **kwargs):
            nonlocal calls
            result = original(client, *args, **kwargs)
            calls += 1
            if calls == 2:
                raise RuntimeError("simulated process interruption after commit")
            return result

        with patch.object(MlflowClient, "log_batch", crash_after_committed_write):
            with self.assertRaisesRegex(RuntimeError, "interruption"):
                loader.import_runs(self.source, self.store, self.batch)
        interrupted = self.runs()[0]
        client = self.client()
        client.set_tag(interrupted.info.run_id, "mlflow.note.content", "manual note while interrupted")
        history_before = client.get_metric_history(interrupted.info.run_id, "epoch_loss")
        self.assertEqual(len(history_before), 2)
        counts = loader.import_runs(self.source, self.store, self.batch)
        self.assertEqual(counts, {"created": 3, "recovered": 1, "skipped": 0})
        recovered = client.get_run(interrupted.info.run_id)
        self.assertEqual(recovered.data.tags["mlflow.note.content"], "manual note while interrupted")
        self.assertEqual(recovered.data.tags["import_state"], "complete")
        self.assertEqual(client.get_metric_history(interrupted.info.run_id, "epoch_loss"), history_before)
        self.assertEqual(loader.import_runs(self.source, self.store, self.batch)["skipped"], 4)

    def test_recovery_appends_only_missing_partial_metric_history(self):
        from mlflow.tracking import MlflowClient
        original = MlflowClient.log_batch
        interrupted = False

        def partial_write(client, run_id, **kwargs):
            nonlocal interrupted
            if kwargs.get("metrics") and not interrupted:
                points = [p for p in kwargs["metrics"] if p.key == "epoch_loss"][:1]
                original(client, run_id, metrics=points, synchronous=True)
                interrupted = True
                raise RuntimeError("partial metric history")
            return original(client, run_id, **kwargs)

        with patch.object(MlflowClient, "log_batch", partial_write):
            with self.assertRaisesRegex(RuntimeError, "partial metric history"):
                loader.import_runs(self.source, self.store, self.batch)
        run = self.runs()[0]
        self.assertEqual(len(self.client().get_metric_history(run.info.run_id, "epoch_loss")), 1)
        self.assertEqual(loader.import_runs(self.source, self.store, self.batch)["recovered"], 1)
        points = self.client().get_metric_history(run.info.run_id, "epoch_loss")
        self.assertEqual(sorted((p.step, p.value) for p in points), [(1, 0.6), (2, 0.3)])
        self.assertEqual(loader.import_runs(self.source, self.store, self.batch)["skipped"], 4)

    def test_recovery_after_creation_partial_history_and_termination(self):
        from mlflow.tracking import MlflowClient
        for method in ("create_run", "log_batch", "set_terminated", "set_tag"):
            with self.subTest(method=method):
                store = self.base / method / "data/mlflow"
                original = getattr(MlflowClient, method)
                hit = False

                def crash(client, *args, **kwargs):
                    nonlocal hit
                    result = original(client, *args, **kwargs)
                    if not hit:
                        hit = True
                        raise RuntimeError("crash")
                    return result

                with patch.object(MlflowClient, method, crash):
                    with self.assertRaisesRegex(RuntimeError, "crash"):
                        loader.import_runs(self.source, store, self.batch)
                loader.import_runs(self.source, store, self.batch)
                self.assertEqual(loader.import_runs(self.source, store, self.batch)["skipped"], 4)

    def test_rejects_source_hash_conflicts_deleted_and_duplicate_identities(self):
        loader.import_runs(self.source, self.store, self.batch)
        run = self.runs()[0]
        client = self.client()
        path = Path(run.data.tags["source_file"])
        raw = path.read_bytes()
        path.write_bytes(raw + b"\n")
        try:
            with self.assertRaisesRegex(ValueError, "hash conflict"):
                loader.import_runs(self.source, self.store, self.batch)
        finally:
            path.write_bytes(raw)
        client.set_tag(run.info.run_id, "source_sha256", "c" * 64)
        with self.assertRaisesRegex(ValueError, "hash conflict"):
            loader.import_runs(self.source, self.store, self.batch)
        source_file = Path(run.data.tags["source_file"])
        client.set_tag(run.info.run_id, "source_sha256", hashlib.sha256(source_file.read_bytes()).hexdigest())
        client.delete_run(run.info.run_id)
        with self.assertRaisesRegex(ValueError, "deleted identity"):
            loader.import_runs(self.source, self.store, self.batch)
        client.restore_run(run.info.run_id)
        duplicate = client.create_run(run.info.experiment_id, tags=run.data.tags)
        with self.assertRaisesRegex(ValueError, "duplicate identity"):
            loader.import_runs(self.source, self.store, self.batch)
        client.delete_run(duplicate.info.run_id)
        with self.assertRaisesRegex(ValueError, "duplicate identity"):
            loader.import_runs(self.source, self.store, self.batch)

    def test_symlinks_overlap_missing_and_invalid_sources_before_store_write(self):
        with self.assertRaisesRegex(ValueError, "overlap"):
            loader.import_runs(self.source, self.source / "mlflow", self.batch)
        linked = self.base / "linked"
        linked.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            loader.import_runs(linked, self.store, self.batch)
        path = self.source / self.batch[0] / "runs/run-3/result.json"
        raw = path.read_bytes()
        target = self.base / "target.json"
        target.write_bytes(raw)
        path.unlink()
        path.symlink_to(target)
        try:
            with self.assertRaisesRegex(ValueError, "symlink"):
                loader.import_runs(self.source, self.store, self.batch)
        finally:
            path.unlink()
            path.write_bytes(raw)
        path.write_text("{}")
        try:
            with self.assertRaises(ValueError):
                loader.import_runs(self.source, self.store, self.batch)
        finally:
            path.write_bytes(raw)
        path.unlink()
        try:
            with self.assertRaisesRegex(ValueError, "missing"):
                loader.import_runs(self.source, self.store, self.batch)
        finally:
            path.write_bytes(raw)
        self.assertFalse(self.store.exists())
        self.store.parent.mkdir(parents=True)
        self.store.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            loader.import_runs(self.source, self.store, self.batch)

    def test_store_artifact_uri_and_symlink_guards(self):
        loader.import_runs(self.source, self.store, self.batch)
        client = self.client()
        exp = client.get_experiment_by_name(loader.EXPERIMENT)
        client.delete_experiment(exp.experiment_id)
        with self.assertRaisesRegex(ValueError, "experiment is deleted"):
            loader.import_runs(self.source, self.store, self.batch)
        client.restore_experiment(exp.experiment_id)
        artifacts = self.store / "artifacts"
        artifacts.symlink_to(self.source, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "symlink"):
            loader.import_runs(self.source, self.store, self.batch)

    def test_refuses_remote_artifact_experiment_and_hardlinked_database(self):
        self.store.mkdir(parents=True)
        self.client().create_experiment(loader.EXPERIMENT, artifact_location="s3://never-upload")
        with self.assertRaisesRegex(ValueError, "artifact location"):
            loader.import_runs(self.source, self.store, self.batch)
        db = self.store / "mlflow.db"
        os.link(db, self.base / "db-link")
        with self.assertRaisesRegex(ValueError, "hardlinked store"):
            loader.import_runs(self.source, self.store, self.batch)

    def test_os_lock_serializes_cooperating_importers(self):
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(loader.import_runs, self.source, self.store, self.batch) for _ in range(2)]
            counts = [job.result() for job in jobs]
        self.assertEqual(sum(x["created"] for x in counts), 4)
        self.assertEqual(sum(x["skipped"] for x in counts), 4)
        self.assertEqual(len(self.runs()), 4)


class PaginationTests(unittest.TestCase):
    def test_searches_all_lifecycle_states_and_pages(self):
        from mlflow.entities import ViewType
        from mlflow.store.entities.paged_list import PagedList
        from unittest.mock import Mock
        client = Mock()
        client.search_runs.side_effect = [PagedList(["active"], "next"), PagedList(["deleted"], None)]
        self.assertEqual(loader.all_runs(client, "123"), ["active", "deleted"])
        self.assertEqual(client.search_runs.call_args_list[0].kwargs["run_view_type"], ViewType.ALL)
        self.assertEqual(client.search_runs.call_args_list[1].kwargs["page_token"], "next")


if __name__ == "__main__":
    unittest.main()
