from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import yaml

from rating_lstm import kaggle_job as job


class KaggleJobTests(unittest.TestCase):
    @contextmanager
    def prepared_run(self, *, export_only: bool = False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "rating_lstm"
            package.mkdir()
            for name in job.SOURCE_FILES:
                shutil.copyfile(job.PACKAGE / name, package / name)
            data_dir = root / "published-splits"
            data_dir.mkdir()
            for name in job.SPLITS:
                (data_dir / name).write_bytes((name + "\n").encode())
            config_path = package / "config.yaml"
            config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
            config["dataset"]["data_dir"] = "published-splits"
            config["dataset"]["input_sha256"] = {
                name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
                for name in job.SPLITS
            }
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            if export_only:
                (data_dir / job.SPLITS[-1]).unlink()
            runtime_root = package / ".runtime"
            with (
                patch.object(job, "PACKAGE", package),
                patch.object(job, "PROJECT", root),
                patch.object(job, "DEFAULT_RUNTIME_ROOT", runtime_root),
                patch.object(job, "DEFAULT_DATA_DIR", data_dir),
                patch.object(job, "_run_cli") as cli,
            ):
                runtime = job.prepare(runtime_root, package / "config.yaml", export_only=export_only)
                cli.assert_not_called()
                yield runtime, package

    def _remote_output(
        self,
        output_dir: Path,
        manifest: job.RunManifest,
        status: str,
        files: set[str] | None = None,
    ) -> None:
        result_dir = output_dir / "results"
        result_dir.mkdir(parents=True)
        required = job.REQUIRED_EXPORT_FILES if manifest.export_only else job.REQUIRED_RESULT_FILES
        file_names = files if files is not None else required
        for name in file_names:
            target = result_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                "verified fake output\n" if name == "summary.md" else f"fake {name}\n",
                encoding="utf-8",
            )
        split_files = {
            item["name"]: {"size_bytes": item["size_bytes"], "sha256": item["sha256"]}
            for item in manifest.splits
        }
        runtime = {
            "run_id": manifest.run_id,
            "status": status,
            "export_only": manifest.export_only,
            "source_sha256": manifest.source_sha256,
            "config_sha256": manifest.config_sha256,
            "split_files": split_files,
            "device": "cuda:0",
            "gpu_name": "Fake GPU",
            "output_files": {
                name: hashlib.sha256((result_dir / name).read_bytes()).hexdigest()
                for name in file_names
            },
        }
        (result_dir / "run_manifest.json").write_text(json.dumps(runtime), encoding="utf-8")

    def _write_remote_dataset_metadata(self, metadata_dir: Path, manifest: job.RunManifest) -> None:
        (metadata_dir / "dataset-metadata.json").write_text(
            json.dumps(
                {
                    "info": {
                        "ownerUser": manifest.owner,
                        "datasetSlug": manifest.dataset_slug,
                        "isPrivate": True,
                        "licenses": [{"name": "unknown"}],
                    }
                }
            ),
            encoding="utf-8",
        )

    def _write_remote_kernel(self, pull_dir: Path, manifest: job.RunManifest) -> None:
        code_name = f"{manifest.kernel_slug}.py"
        shutil.copyfile(Path(manifest.runtime_dir) / "kernel" / "kernel.py", pull_dir / code_name)
        metadata = {
            "id": f"{manifest.owner}/{manifest.kernel_slug}",
            "code_file": code_name,
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": False,
            "machine_shape": manifest.accelerator,
            "dataset_sources": [f"{manifest.owner}/{manifest.dataset_slug}"],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (pull_dir / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    def test_prepare_is_offline_private_and_contains_only_allowlisted_files(self):
        with self.prepared_run() as (runtime, _):
            manifest = job._load_manifest(runtime)
            dataset_dir = runtime / "dataset"
            kernel_dir = runtime / "kernel"
            self.assertEqual(
                {path.name for path in dataset_dir.iterdir()},
                set(job.SPLITS) | {"dataset-metadata.json"},
            )
            self.assertEqual(
                {path.name for path in kernel_dir.iterdir()},
                {"kernel.py", "kernel-metadata.json"},
            )
            self.assertEqual([row["name"] for row in manifest.splits], list(job.SPLITS))
            for row in manifest.splits:
                staged = dataset_dir / row["name"]
                self.assertEqual(staged.stat().st_size, row["size_bytes"])
                self.assertEqual(job._sha256_file(staged), row["sha256"])
                self.assertEqual(staged.stat().st_mode & 0o777, 0o600)
            with zipfile.ZipFile(runtime / "source.zip") as source:
                self.assertEqual(
                    set(source.namelist()),
                    {f"rating_lstm/{name}" for name in job.SOURCE_FILES},
                )
            metadata = json.loads((kernel_dir / "kernel-metadata.json").read_text())
            self.assertEqual(metadata["id"], f"{manifest.owner}/{manifest.kernel_slug}")
            self.assertEqual(metadata["kernel_type"], "script")
            self.assertEqual(metadata["is_private"], "true")
            self.assertEqual(metadata["enable_gpu"], "true")
            self.assertEqual(metadata["enable_tpu"], "false")
            self.assertEqual(metadata["accelerator"], manifest.accelerator)
            self.assertEqual(metadata["enable_internet"], "false")
            self.assertEqual(metadata["machine_shape"], manifest.accelerator)
            self.assertEqual(metadata["dataset_sources"], [f"{manifest.owner}/{manifest.dataset_slug}"])
            self.assertEqual(metadata["title"].lower().replace(" ", "-"), manifest.kernel_slug)
            dataset_metadata = json.loads((dataset_dir / "dataset-metadata.json").read_text())
            self.assertEqual(dataset_metadata["id"], f"{manifest.owner}/{manifest.dataset_slug}")
            self.assertEqual(dataset_metadata["licenses"], [{"name": "unknown"}])
            self.assertIs(dataset_metadata["isPrivate"], True)
            kernel_path = kernel_dir / "kernel.py"
            self.assertLess(kernel_path.stat().st_size, 1_000_000)
            compile(kernel_path.read_text(), str(kernel_path), "exec")
            kernel = kernel_path.read_text()
            self.assertIn("torch.cuda.is_available()", kernel)
            self.assertIn("observed_inputs", kernel)
            self.assertIn("pending_directories = [INPUT_ROOT]", kernel)
            self.assertIn("file_entries = [entry for entry in entries if entry.is_file()]", kernel)
            self.assertNotIn("candidate.is_symlink()", kernel)
            self.assertIn("data_dir_override=DATA_ROOT", kernel)
            self.assertIn("output_root_override=OUTPUT_ROOT", kernel)
            self.assertIn("run_pipeline(", kernel)

    def test_export_bundle_omits_test_and_requires_checkpoint(self):
        with self.prepared_run(export_only=True) as (runtime, _):
            manifest = job._load_manifest(runtime)
            kernel_dir, dataset_dir = job._validate_prepared(manifest)
            self.assertEqual(
                {path.name for path in dataset_dir.iterdir()},
                set(job.EXPORT_SPLITS) | {"dataset-metadata.json"},
            )
            kernel = (kernel_dir / "kernel.py").read_text()
            self.assertIn("EXPORT_ONLY = True", kernel)
            self.assertIn("export_lstm(config_path, DATA_ROOT, OUTPUT_ROOT)", kernel)
            self.assertNotIn(job.SPLITS[-1], kernel)
            with self.assertRaisesRegex(RuntimeError, "missing required"):
                self._remote_output(runtime / "incomplete", manifest, "COMPLETE", {"sanity.json"})
                job._remote_manifest(runtime / "incomplete", manifest)
            self._remote_output(runtime / "complete", manifest, "COMPLETE")
            result, _ = job._remote_manifest(runtime / "complete", manifest)
            self.assertTrue((result / "rating_lstm.pt").is_file())
            with (result / "rating_lstm.pt").open("ab") as file:
                file.write(b"tampered")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                job._remote_manifest(runtime / "complete", manifest)

    def test_quota_refusal_makes_no_cli_call(self):
        with self.prepared_run() as (runtime, _):
            with patch.object(job, "_run_cli") as cli:
                for value in (0.99, float("nan"), float("inf")):
                    with self.subTest(value=value), self.assertRaises(ValueError):
                        job.launch(runtime, value)
                cli.assert_not_called()
            self.assertEqual(job._load_manifest(runtime).state, job.RunState.PREPARED.value)

    def test_dataset_upload_is_reserved_before_call_and_ambiguous_upload_cannot_retry(self):
        with self.prepared_run() as (runtime, _):
            calls = []

            def fake_cli(arguments, timeout):
                calls.append(arguments)
                if arguments == ["--version"]:
                    return "Kaggle CLI 2.2.5"
                if arguments[:2] == ["datasets", "create"]:
                    self.assertEqual(job._load_manifest(runtime).state, job.RunState.DATASET_SUBMITTING.value)
                    self.assertIn("--keep-tabular", arguments)
                    self.assertNotIn("-u", arguments)
                    raise RuntimeError("ambiguous dataset upload")
                self.fail(f"Unexpected Kaggle call: {arguments}")

            with patch.object(job, "_run_cli", side_effect=fake_cli):
                with self.assertRaisesRegex(RuntimeError, "ambiguous dataset upload"):
                    job.launch(runtime, 1.0)
            self.assertEqual(job._load_manifest(runtime).state, job.RunState.UNKNOWN.value)
            with patch.object(job, "_run_cli") as cli:
                with self.assertRaisesRegex(RuntimeError, "one-shot"):
                    job.launch(runtime, 1.0)
                cli.assert_not_called()
            self.assertEqual(len(calls), 2)

    def test_launch_pins_private_dataset_gpu_timeout_and_output_version(self):
        with self.prepared_run() as (runtime, package):
            manifest = job._load_manifest(runtime)
            calls = []

            def fake_cli(arguments, timeout):
                calls.append(arguments)
                if arguments == ["--version"]:
                    return "Kaggle CLI 2.2.5"
                if arguments[:2] == ["datasets", "create"]:
                    self.assertIn("--keep-tabular", arguments)
                    self.assertNotIn("-u", arguments)
                    return "private dataset created"
                if arguments[:2] == ["datasets", "status"]:
                    return json.dumps({"status": "ready", "current_version_number": 1})
                if arguments[:2] == ["datasets", "files"]:
                    return json.dumps([
                        {"name": row["name"], "size": row["size_bytes"]}
                        for row in manifest.splits
                    ])
                if arguments[:2] == ["datasets", "metadata"]:
                    metadata_dir = Path(arguments[arguments.index("-p") + 1])
                    self._write_remote_dataset_metadata(metadata_dir, manifest)
                    return "metadata downloaded"
                if arguments[:2] == ["kernels", "push"]:
                    self.assertIn("-t", arguments)
                    self.assertEqual(arguments[arguments.index("-t") + 1], "3600")
                    self.assertEqual(arguments[arguments.index("--accelerator") + 1], "NvidiaTeslaT4")
                    return (
                        "Kernel version 1 successfully pushed. Please check progress at "
                        f"https://www.kaggle.com/code/{manifest.owner}/{manifest.kernel_slug}"
                    )
                if arguments[:2] == ["kernels", "pull"]:
                    pull_dir = Path(arguments[arguments.index("-p") + 1])
                    self._write_remote_kernel(pull_dir, manifest)
                    return "kernel metadata downloaded"
                if arguments[:2] == ["kernels", "status"]:
                    self.assertEqual(arguments[-1], f"{manifest.owner}/{manifest.kernel_slug}/1")
                    return f'{arguments[-1]} has status "KernelWorkerStatus.COMPLETE"'
                if arguments[:2] == ["kernels", "output"]:
                    self.assertEqual(arguments[2], f"{manifest.owner}/{manifest.kernel_slug}/1")
                    output_dir = Path(arguments[arguments.index("-p") + 1])
                    self._remote_output(output_dir, manifest, "COMPLETE")
                    return "outputs downloaded"
                self.fail(f"Unexpected Kaggle call: {arguments}")

            with patch.object(job, "_run_cli", side_effect=fake_cli):
                result = job.launch(runtime, 1.0)
            self.assertEqual(result, Path(manifest.result_dir))
            self.assertTrue((result / "summary.md").is_file())
            self.assertTrue((result / "collection_manifest.json").is_file())
            collected = job._load_manifest(runtime)
            self.assertEqual(collected.state, job.RunState.COLLECTED.value)
            self.assertEqual(collected.kernel_version, 1)
            self.assertEqual(collected.quota_confirmed_hours, 1.0)
            self.assertEqual(
                [call[:2] for call in calls[1:]],
                [
                    ["datasets", "create"],
                    ["datasets", "status"],
                    ["datasets", "files"],
                    ["datasets", "metadata"],
                    ["kernels", "push"],
                    ["kernels", "pull"],
                    ["kernels", "status"],
                    ["kernels", "output"],
                ],
            )
            self.assertTrue(result.is_relative_to(package / "results" / "runs"))

    def test_dataset_readiness_requires_exact_remote_split_files(self):
        with self.prepared_run() as (runtime, _):
            manifest = job._load_manifest(runtime)

            def fake_cli(arguments, timeout):
                if arguments[:2] == ["datasets", "status"]:
                    return json.dumps({"status": "ready", "current_version_number": 1})
                if arguments[:2] == ["datasets", "files"]:
                    return json.dumps([])
                self.fail(f"Unexpected Kaggle call: {arguments}")

            with patch.object(job, "_run_cli", side_effect=fake_cli):
                with self.assertRaisesRegex(TimeoutError, "exact files"):
                    job._verify_dataset_ready(manifest, 0, 1)

    def test_remote_kernel_without_dataset_attachment_is_refused(self):
        with self.prepared_run() as (runtime, _):
            manifest = job._load_manifest(runtime)
            manifest.kernel_version = 1

            def fake_cli(arguments, timeout):
                pull_dir = Path(arguments[arguments.index("-p") + 1])
                self._write_remote_kernel(pull_dir, manifest)
                metadata_path = pull_dir / "kernel-metadata.json"
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                metadata["dataset_sources"] = []
                metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
                return "kernel metadata downloaded"

            with patch.object(job, "_run_cli", side_effect=fake_cli):
                with self.assertRaisesRegex(RuntimeError, "dataset attachment"):
                    job._verify_remote_kernel(manifest, runtime / "kernel")

    def test_missing_required_complete_outputs_block_collection(self):
        with self.prepared_run() as (runtime, _):
            manifest = job._load_manifest(runtime)
            manifest.state = job.RunState.COMPLETE.value
            manifest.kernel_version = 1
            job._save_manifest(manifest)

            def fake_cli(arguments, timeout):
                output_dir = Path(arguments[arguments.index("-p") + 1])
                self._remote_output(output_dir, manifest, "COMPLETE", {"summary.md"})
                return "outputs downloaded"

            with patch.object(job, "_run_cli", side_effect=fake_cli):
                with self.assertRaisesRegex(RuntimeError, "missing required experiment outputs"):
                    job._collect_outputs(manifest, "COMPLETE")
            self.assertEqual(job._load_manifest(runtime).state, job.RunState.UNKNOWN.value)
            self.assertFalse(Path(manifest.result_dir).exists())

    def test_stale_bundle_is_rejected_before_any_cli_call(self):
        with self.prepared_run() as (runtime, package):
            config_path = package / "config.yaml"
            config_path.write_text(config_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with patch.object(job, "_run_cli") as cli:
                with self.assertRaisesRegex(RuntimeError, "config is stale"):
                    job.launch(runtime, 1.0)
                cli.assert_not_called()

    def test_recover_queries_and_never_submits(self):
        with self.prepared_run() as (runtime, _):
            manifest = job._load_manifest(runtime)
            manifest.state = job.RunState.SUBMITTED.value
            manifest.kernel_version = 1
            job._save_manifest(manifest)
            calls = []
            status_count = 0

            def fake_cli(arguments, timeout):
                nonlocal status_count
                calls.append(arguments)
                if arguments[:2] == ["kernels", "status"]:
                    status_count += 1
                    state = "RUNNING" if status_count == 1 else "COMPLETE"
                    return f'{manifest.owner}/{manifest.kernel_slug}/1 has status "KernelWorkerStatus.{state}"'
                if arguments[:2] == ["kernels", "output"]:
                    output_dir = Path(arguments[arguments.index("-p") + 1])
                    self._remote_output(output_dir, manifest, "COMPLETE")
                    return "outputs downloaded"
                self.fail(f"Unexpected Kaggle call: {arguments}")

            with (
                patch.object(job, "_run_cli", side_effect=fake_cli),
                patch.object(job.time, "sleep"),
            ):
                self.assertEqual(job.recover(runtime), job.RunState.COLLECTED.value)
            self.assertEqual(status_count, 2)
            self.assertTrue(any(call[:2] == ["kernels", "output"] for call in calls))
            self.assertTrue(all(call[:2] != ["kernels", "push"] for call in calls))

    def test_recover_pins_version_one_after_ambiguous_push_without_resubmitting(self):
        with self.prepared_run() as (runtime, _):
            manifest = job._load_manifest(runtime)
            manifest.state = job.RunState.UNKNOWN.value
            manifest.history.append(
                {"at_utc": job._utc_now(), "state": job.RunState.KERNEL_SUBMITTING.value, "detail": "reserved"}
            )
            job._save_manifest(manifest)
            calls = []
            status_count = 0

            def fake_cli(arguments, timeout):
                nonlocal status_count
                calls.append(arguments)
                if arguments[:2] == ["kernels", "status"]:
                    self.assertEqual(arguments[-1], f"{manifest.owner}/{manifest.kernel_slug}/1")
                    status_count += 1
                    state = "QUEUED" if status_count == 1 else "COMPLETE"
                    return f'{arguments[-1]} has status "KernelWorkerStatus.{state}"'
                if arguments[:2] == ["kernels", "output"]:
                    output_dir = Path(arguments[arguments.index("-p") + 1])
                    self._remote_output(output_dir, manifest, "COMPLETE")
                    return "outputs downloaded"
                self.fail(f"Unexpected Kaggle call: {arguments}")

            with (
                patch.object(job, "_run_cli", side_effect=fake_cli),
                patch.object(job.time, "sleep"),
            ):
                self.assertEqual(job.recover(runtime), job.RunState.COLLECTED.value)
            self.assertEqual(job._load_manifest(runtime).kernel_version, 1)
            self.assertTrue(all(call[:2] != ["kernels", "push"] for call in calls))

    def test_queue_timeout_is_bounded_and_recorded(self):
        with self.prepared_run() as (runtime, _):
            manifest = job._load_manifest(runtime)
            manifest.state = job.RunState.SUBMITTED.value
            manifest.kernel_version = 1
            job._save_manifest(manifest)
            status = f'{manifest.owner}/{manifest.kernel_slug}/1 has status "KernelWorkerStatus.QUEUED"'
            with (
                patch.object(job, "_status", return_value="QUEUED"),
                patch.object(job.time, "monotonic", side_effect=(0.0, 1800.0)),
                patch.object(job.time, "sleep") as sleep,
            ):
                with self.assertRaisesRegex(TimeoutError, "cancel it in Kaggle UI"):
                    job._poll(manifest, 30)
            self.assertEqual(job._load_manifest(runtime).state, job.RunState.QUEUE_TIMEOUT.value)
            sleep.assert_not_called()
            self.assertIn("KernelWorkerStatus.QUEUED", status)

    def test_push_receipt_requires_pinned_version_and_matching_kaggle_url(self):
        with self.prepared_run() as (runtime, _):
            manifest = job._load_manifest(runtime)
            output = (
                "Kernel version 1 successfully pushed.  Please check progress at "
                f"https://www.kaggle.com/code/{manifest.owner}/{manifest.kernel_slug}"
            )
            self.assertEqual(job._parse_push_version(output, manifest), 1)
            wrong_url = output.replace(manifest.kernel_slug, "another-kernel")
            with self.assertRaisesRegex(RuntimeError, "unexpected kernel"):
                job._parse_push_version(wrong_url, manifest)
            with self.assertRaises(RuntimeError):
                job._parse_push_version("Kernel version 1 successfully pushed.", manifest)

    def test_status_parser_requires_exact_kernel_version(self):
        reference = "dungsunf/mi-rating-lstm-test/1"
        self.assertEqual(
            job._parse_status(
                f'{reference} has status "KernelWorkerStatus.COMPLETE"',
                reference,
            ),
            "COMPLETE",
        )
        with self.assertRaises(RuntimeError):
            job._parse_status(
                'dungsunf/mi-rating-lstm-test has status "KernelWorkerStatus.COMPLETE"',
                reference,
            )


if __name__ == "__main__":
    unittest.main()
