"""Read-only regression checks for versioned protocol records; no model execution."""

import hashlib
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
V2_0_MANIFEST_SHA256 = "f1ce495923f58a15c1c6a0574b88e6b0d343ffad1594d66e7f752d39a50a6743"
V2_1_MANIFEST_SHA256 = "c5d505e02451cc3153c58d2cfd9627c2804ca85a7821df2a1ac243af02a6e22e"
V2_2_MANIFEST_SHA256 = "dd6b0b0ddc8022fbb0f6bc5cce79814c1b251e5e1f503a84403d503c4f404eb3"
V3_0_MANIFEST_SHA256 = "b6a819a763eee377356b7fd660e02beb3d429f252e3661b59a923c39576e735c"
V3_1_MANIFEST_SHA256 = "65fb8a860f21abddb13ced26433e91e5fec2364d960eb9e000a3b21bd7112b08"


class ProtocolLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.record = json.loads((ROOT / "configs/protocol-lifecycle.json").read_text())

    def event(self, version):
        [event] = [e for e in self.record["history"] if e.get("protocol_version") == version
                   and e.get("prior_protocol_version")]
        return event

    def test_version_and_state_are_separate(self):
        self.assertRegex(self.record["protocol_version"], r"^amazon4u-protocol-v\d+\.\d+\.\d+$")
        self.assertIn(self.record["lifecycle_state"], self.record["lifecycle_order"])
        self.assertFalse(self.record["version_policy"]["state_transition_changes_version"])
        self.assertFalse(self.record["version_policy"]["state_transition_grants_authorization"])
        self.assertEqual(len(set(self.record["lifecycle_order"])), len(self.record["lifecycle_order"]))

    def test_baseline_freeze_is_not_training_permission(self):
        if self.record["lifecycle_state"] == "BASELINE_PROTOCOL_FROZEN":
            self.assertIsNone(self.record["execution_revision"])
            self.assertFalse(self.record["profiling_authorized"])
            self.assertFalse(self.record["training_authorized"])
            self.assertIsNone(self.record["profiling_scope"])
            self.assertIsNone(self.record["comparative_training_scope"])
        self.assertEqual(self.record["deployment_decision"], "NOT_AUTHORIZED")
        for name in ("training-semantics", "compute-plan"):
            cfg = json.loads((ROOT / f"configs/{name}.json").read_text())
            self.assertEqual(cfg["training_authorized"], self.record["training_authorized"])
            self.assertEqual(cfg["lifecycle_reference"], "configs/protocol-lifecycle.json")
        compute = json.loads((ROOT / "configs/compute-plan.json").read_text())
        self.assertEqual(compute["profiling_authorized"], self.record["profiling_authorized"])

    def test_frozen_snapshot_hashes_and_paths(self):
        manifest_path = ROOT / self.record["baseline_manifest"]
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["protocol_version"], self.record["protocol_version"])
        self.assertIsNone(manifest["execution_revision"])
        self.assertFalse(manifest["profiling_authorized_by_freeze"])
        self.assertFalse(manifest["training_authorized_by_freeze"])
        self.assertGreater(len(manifest["files"]), 0)
        sources = set()
        for entry in manifest["files"]:
            source = Path(entry["source_path"])
            snapshot = Path(entry["snapshot_path"])
            self.assertFalse(source.is_absolute())
            self.assertFalse(snapshot.is_absolute())
            self.assertNotIn("..", source.parts)
            self.assertNotIn("..", snapshot.parts)
            self.assertIn(source.parts[0], ("configs", "docs"))
            self.assertEqual(snapshot.parts[0], "snapshot")
            self.assertNotIn(str(source), sources)
            sources.add(str(source))
            content = (manifest_path.parent / snapshot).read_bytes()
            self.assertEqual(len(content), entry["bytes"])
            self.assertEqual(hashlib.sha256(content).hexdigest(), entry["sha256"])
        self.assertNotIn("configs/protocol-lifecycle.json", sources)
        self.assertNotIn("configs/compute-plan.json", sources)

    def test_unresolved_execution_is_explicit(self):
        pending = self.record["pending_before_comparative_training"]
        resolved = self.record["resolved_before_comparative_training_v2_1_0"]
        self.assertIn("explicit_comparative_training_authorization", pending)
        for choice in (
            "LightGCN_ID_initialization_distribution",
            "model_specific_batch_sizes",
            "validation_frequency_after_authorized_profiling",
            "tuning_search_spaces_trial_budgets_seed_and_reuse_policy",
        ):
            self.assertIn(choice, resolved)
            self.assertNotIn(choice, pending)
        semantics = json.loads((ROOT / "configs/training-semantics.json").read_text())
        recipe = semantics["learned_model_training_recipe"]
        self.assertEqual(recipe["learning_rate"], [0.0005, 0.001, 0.002])
        self.assertEqual(recipe["validation_frequency"], "every_epoch_full_ranking")
        self.assertEqual(recipe["batch_size"], {"LightGCN": 2048, "Heterogeneous KG+GNN": 1024})
        self.assertEqual(semantics["tuning"]["tuning_seed"], 42)
        self.assertEqual(semantics["execution_choices"]["LightGCN_ID_initialization"],
                         {"distribution": "normal", "mean": 0, "std": 0.1})
        self.assertFalse(self.record["training_authorized"])
        self.assertNotIn("bootstrap_comparison_metric_plan", pending)
        bootstrap = json.loads((ROOT / "configs/reproducibility.json").read_text())["bootstrap"]
        self.assertEqual(len(bootstrap["predeclared_comparisons"]), 3)
        self.assertEqual(bootstrap["predeclared_metrics"], ["NDCG@10", "HitRate@10"])
        self.assertEqual(bootstrap["planned_interval_count"], 36)
        self.assertEqual(
            [c["right"] for c in bootstrap["predeclared_comparisons"]],
            ["Popularity", "LightGCN", "KG-only"],
        )
        self.assertTrue(all(c["left"] == "Heterogeneous KG+GNN" for c in bootstrap["predeclared_comparisons"]))
        self.assertEqual(bootstrap["planned_interval_count"], len(bootstrap["predeclared_comparisons"]) * len(bootstrap["predeclared_metrics"]) * 6)

    def test_removed_model_absent_but_shared_bpr_recipe_retained(self):
        suite = json.loads((ROOT / "configs/model-suite.json").read_text())
        self.assertEqual(suite["core_models"], ["Popularity", "LightGCN", "KG-only", "Heterogeneous KG+GNN"])
        self.assertEqual(set(suite["model_specifications"]), set(suite["core_models"]))
        self.assertNotIn("BPR-MF", json.dumps(suite))
        self.assertEqual([c["name"] for c in suite["optional_comparisons"]], ["Matched KG+GNN without metadata relations"])
        semantics = json.loads((ROOT / "configs/training-semantics.json").read_text())
        learned = ["LightGCN", "Heterogeneous KG+GNN"]
        self.assertEqual(semantics["learned_model_training_recipe"]["applies_to"], learned)
        self.assertEqual(semantics["regularization"]["applies_to"], learned)
        self.assertEqual(semantics["learned_model_training_recipe"]["loss"]["name"], "BPR")
        self.assertEqual(semantics["regularization"]["coefficient"], 1e-5)
        self.assertIn("LightGCN_ID_initialization_distribution", semantics["resolved_choices_v2_1_0"])
        self.assertEqual(semantics["pending_choices"], [])
        self.assertNotIn("BPR_MF", json.dumps(semantics))

    def test_v2_2_freezes_the_final_test_plan_and_preserves_v2_1(self):
        prior_path = ROOT / "configs/protocols/v2.1.0/baseline-manifest.json"
        self.assertEqual(hashlib.sha256(prior_path.read_bytes()).hexdigest(), V2_1_MANIFEST_SHA256)
        v2_2 = ROOT / "configs/protocols/v2.2.0/baseline-manifest.json"
        self.assertEqual(hashlib.sha256(v2_2.read_bytes()).hexdigest(), V2_2_MANIFEST_SHA256)
        current = json.loads(v2_2.read_text())
        self.assertEqual(current["predecessor_manifest_sha256"], V2_1_MANIFEST_SHA256)
        self.assertFalse(current["heldout_model_results_exposed"])
        sources = {e["source_path"] for e in current["files"]}
        self.assertTrue({e["source_path"] for e in json.loads(prior_path.read_text())["files"]} <= sources)
        self.assertTrue({"configs/final-test-plan.json", "docs/final-test-plan.md", "docs/research-questions.md"} <= sources)
        plan = json.loads((ROOT / "configs/final-test-plan.json").read_text())
        self.assertEqual(plan["contrasts"]["core_frozen_v2_1_0"],
                         [[c["left"].replace("Heterogeneous KG+GNN", "KG + GNN"), c["right"]] for c in
                          json.loads((ROOT / "configs/reproducibility.json").read_text())["bootstrap"]["predeclared_comparisons"]])
        self.assertEqual((plan["bootstrap"]["replicates"], plan["bootstrap"]["seed"]), (10000, 12345))
        event = self.event("amazon4u-protocol-v2.2.0")
        self.assertEqual(event["prior_protocol_version"], "amazon4u-protocol-v2.1.0")
        self.assertFalse(event["heldout_model_results_exposed"])
        self.assertFalse(event["profiling_or_training_authorized_by_event"])

    def test_v3_freezes_the_approved_plan_and_preserves_v2_2(self):
        v3_0 = ROOT / "configs/protocols/v3.0.0/baseline-manifest.json"
        self.assertEqual(hashlib.sha256(v3_0.read_bytes()).hexdigest(), V3_0_MANIFEST_SHA256)
        prior_path = ROOT / "configs/protocols/v2.2.0/baseline-manifest.json"
        current = json.loads(v3_0.read_text())
        self.assertEqual(current["predecessor_manifest_sha256"], V2_2_MANIFEST_SHA256)
        self.assertTrue(current["heldout_model_results_exposed"])
        self.assertIn("Electronics", current["heldout_model_results_note"])
        sources = {e["source_path"] for e in current["files"]}
        self.assertTrue({e["source_path"] for e in json.loads(prior_path.read_text())["files"]} <= sources)
        self.assertTrue({"configs/protocol-v3-plan.json", "docs/protocol-v3-amendment-proposal.md"} <= sources)
        event = self.event("amazon4u-protocol-v3.0.0")
        self.assertEqual(event["prior_protocol_version"], "amazon4u-protocol-v2.2.0")
        self.assertTrue(event["version_bump"].startswith("major"))
        self.assertFalse(event["profiling_or_training_authorized_by_event"])

    def test_v3_1_adds_the_coverage_amendment_and_preserves_v3_0(self):
        v3_1 = ROOT / "configs/protocols/v3.1.0/baseline-manifest.json"
        self.assertEqual(hashlib.sha256(v3_1.read_bytes()).hexdigest(), V3_1_MANIFEST_SHA256)
        current = json.loads(v3_1.read_text())
        self.assertEqual(current["predecessor_manifest_sha256"], V3_0_MANIFEST_SHA256)
        self.assertTrue(current["heldout_model_results_exposed"])
        prior = {e["source_path"]: e["sha256"] for e in json.loads(
            (ROOT / "configs/protocols/v3.0.0/baseline-manifest.json").read_text())["files"]}
        files = {e["source_path"]: e["sha256"] for e in current["files"]}
        self.assertEqual({k: files[k] for k in prior}, prior)
        self.assertEqual(set(files) - set(prior), {"docs/coverage-amendment.md", "configs/coverage-amendment.json"})
        amendment = json.loads((ROOT / "configs/coverage-amendment.json").read_text())
        self.assertEqual(amendment["adds_reported_metrics"], ["CatalogCoverage@5", "CatalogCoverage@20"])
        self.assertFalse(amendment["used_for_selection"])
        metrics = json.loads((ROOT / "configs/evaluation-metrics.json").read_text())
        self.assertEqual(metrics["secondary_metrics"], ["HitRate@10", "CatalogCoverage@10"])
        event = self.event("amazon4u-protocol-v3.1.0")
        self.assertEqual(event["prior_protocol_version"], "amazon4u-protocol-v3.0.0")
        self.assertTrue(event["version_bump"].startswith("minor"))
        self.assertFalse(event["profiling_or_training_authorized_by_event"])

    def test_v3_2_retires_the_v2_methods_and_preserves_v3_1(self):
        self.assertEqual(self.record["protocol_version"], "amazon4u-protocol-v3.2.0")
        self.assertEqual(self.record["baseline_manifest"], "configs/protocols/v3.2.0/baseline-manifest.json")
        current = json.loads((ROOT / self.record["baseline_manifest"]).read_text())
        self.assertEqual(current["predecessor_manifest_sha256"], V3_1_MANIFEST_SHA256)
        prior = {e["source_path"]: e["sha256"] for e in json.loads(
            (ROOT / "configs/protocols/v3.1.0/baseline-manifest.json").read_text())["files"]}
        files = {e["source_path"]: e["sha256"] for e in current["files"]}
        self.assertEqual({k: files[k] for k in prior}, prior)
        self.assertEqual(set(files) - set(prior), {"docs/retire-v2-amendment.md", "configs/retire-v2-amendment.json"})
        record = json.loads((ROOT / "configs/retire-v2-amendment.json").read_text())
        plan = json.loads((ROOT / "configs/protocol-v3-plan.json").read_text())["bootstrap"]
        removed = ["KG + GNN", "v2.2.0 New KG + GNN"]
        self.assertEqual(record["musical_instruments_validation_contrasts"],
                         [c for c in plan["musical_instruments_validation_contrasts"] if c != removed])
        self.assertEqual(record["musical_instruments_interval_count"],
                         len(record["musical_instruments_validation_contrasts"]) * 2 * 2)
        event = self.event("amazon4u-protocol-v3.2.0")
        self.assertEqual(event["prior_protocol_version"], "amazon4u-protocol-v3.1.0")
        self.assertTrue(event["version_bump"].startswith("minor"))
        self.assertFalse(event["profiling_or_training_authorized_by_event"])
        self.assertIs(self.record["history"][-1], event)

    def test_v3_plan_records_the_agreed_decisions(self):
        plan = json.loads((ROOT / "configs/protocol-v3-plan.json").read_text())
        self.assertFalse(plan["authorizes_training_or_runs"])
        self.assertEqual(plan["core_models"]["KG-only"]["method"], "personalized_pagerank")
        self.assertEqual(plan["core_models"]["KG + GNN"]["method"], "no_matrices_heterogeneous_encoder")
        self.assertEqual(set(plan["graph"]["fixes"]), {"O1", "O2", "O5"})
        self.assertEqual(plan["model_options"]["order"], ["G2", "G3", "G4", "G5"])
        self.assertEqual(plan["musical_instruments"]["splits"], ["validation"])
        self.assertFalse(plan["musical_instruments"]["test_split_reused"])
        self.assertEqual(plan["fresh_category_final_test"]["category"], "Electronics")
        boot = plan["bootstrap"]
        self.assertEqual((boot["replicates"], boot["seed"]), (10000, 12345))
        contrasts = boot["musical_instruments_validation_contrasts"]
        self.assertEqual(len({tuple(c) for c in contrasts}), len(contrasts))
        self.assertEqual(boot["musical_instruments_interval_count"],
                         len(contrasts) * len(boot["metrics"]) * len(boot["conditions"]))
        suite = json.loads((ROOT / "configs/model-suite.json").read_text())
        self.assertEqual(set(suite["v3_0_0"]["core_roles"]), set(suite["core_models"]))
        self.assertEqual(suite["v3_0_0"]["plan"], "configs/protocol-v3-plan.json")

    def test_v2_1_amendment_preserves_the_v2_0_baseline(self):
        v2_1 = ROOT / "configs/protocols/v2.1.0/baseline-manifest.json"
        prior_path = ROOT / "configs/protocols/v2.0.0/baseline-manifest.json"
        self.assertEqual(hashlib.sha256(prior_path.read_bytes()).hexdigest(), V2_0_MANIFEST_SHA256)
        prior = json.loads(prior_path.read_text())
        for entry in prior["files"]:
            content = (prior_path.parent / entry["snapshot_path"]).read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), entry["sha256"])
        prior_semantics = json.loads((prior_path.parent / "snapshot/configs/training-semantics.json").read_text())
        self.assertEqual(prior_semantics["learned_model_training_recipe"]["learning_rate"], 0.001)
        current = json.loads(v2_1.read_text())
        self.assertEqual(current["predecessor_manifest"], "configs/protocols/v2.0.0/baseline-manifest.json")
        self.assertEqual(current["predecessor_manifest_sha256"], V2_0_MANIFEST_SHA256)
        self.assertFalse(current["heldout_model_results_exposed"])
        self.assertTrue({e["source_path"] for e in prior["files"]} <= {e["source_path"] for e in current["files"]})
        for entry in current["files"]:
            content = v2_1.parent.joinpath(entry["snapshot_path"]).read_bytes()
            self.assertEqual(hashlib.sha256(content).hexdigest(), entry["sha256"])
        event = self.event("amazon4u-protocol-v2.1.0")
        self.assertEqual(event["prior_protocol_version"], "amazon4u-protocol-v2.0.0")
        self.assertFalse(event["heldout_model_results_exposed"])
        self.assertFalse(event["profiling_or_training_authorized_by_event"])

    def test_v2_amendment_preserves_original_frozen_baseline(self):
        old_path = ROOT / "configs/protocols/v1.0.0/baseline-manifest.json"
        self.assertEqual(hashlib.sha256(old_path.read_bytes()).hexdigest(), "7a19eec510050417700c462ac502c41811bdedd9a541b5f527ee9d6eb144475a")
        old = json.loads(old_path.read_text())
        for entry in old["files"]:
            content = (old_path.parent / entry["snapshot_path"]).read_bytes()
            self.assertEqual(len(content), entry["bytes"])
            self.assertEqual(hashlib.sha256(content).hexdigest(), entry["sha256"])
        original_suite = json.loads((old_path.parent / "snapshot/configs/model-suite.json").read_text())
        self.assertIn("BPR-MF", original_suite["core_models"])
        new_path = ROOT / "configs/protocols/v2.0.0/baseline-manifest.json"
        new = json.loads(new_path.read_text())
        self.assertEqual(new["predecessor_manifest"], "configs/protocols/v1.0.0/baseline-manifest.json")
        self.assertEqual(new["predecessor_manifest_sha256"], hashlib.sha256(old_path.read_bytes()).hexdigest())
        self.assertFalse(new["heldout_model_results_exposed"])
        self.assertEqual(self.record["lifecycle_state"], "IMPLEMENTATION_REGRESSION_VERIFICATION")
        self.assertIsNone(self.record["execution_revision"])
        self.assertFalse(self.record["profiling_authorized"])
        self.assertFalse(self.record["training_authorized"])


if __name__ == "__main__":
    unittest.main()
