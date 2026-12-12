from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
import uuid
import zipfile
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from string import Template
from typing import Any
from urllib.parse import urlsplit

import yaml

PACKAGE = Path(__file__).resolve().parent
PROJECT = PACKAGE.parent
DEFAULT_DATA_DIR = (PROJECT / "data/raw/benchmark/5core/last_out").resolve()
DEFAULT_RUNTIME_ROOT = PACKAGE / ".runtime"
SOURCE_FILES = (
    "__init__.py",
    "checkpoint.py",
    "data.py",
    "evaluate.py",
    "models.py",
    "train.py",
    "config.yaml",
)
EXPORT_SPLITS = tuple(f"Musical_Instruments.{split}.csv" for split in ("train", "valid"))
SPLITS = (*EXPORT_SPLITS, "Musical_Instruments.test.csv")
REQUIRED_EXPORT_FILES = frozenset({"rating_lstm.pt", "sanity.json", "training_runs.json"})
REQUIRED_RESULT_FILES = frozenset(
    {
        "audit.json",
        "audit.md",
        "metrics.csv",
        "metrics.md",
        "metrics_by_seed.csv",
        "rmse_by_history_length.csv",
        "rmse_by_history_length.md",
        "rmse_by_history_length_by_seed.csv",
        "sanity.json",
        "summary.md",
        "training_runs.json",
        "verdict.json",
    }
)
CLI = ("kaggle",)


class RunState(str, Enum):
    PREPARED = "PREPARED"
    DATASET_SUBMITTING = "DATASET_SUBMITTING"
    DATASET_READY = "DATASET_READY"
    KERNEL_SUBMITTING = "KERNEL_SUBMITTING"
    SUBMITTED = "SUBMITTED"
    QUEUED = "QUEUED"
    RUNNING = "RUNNING"
    QUEUE_TIMEOUT = "QUEUE_TIMEOUT"
    RUN_TIMEOUT = "RUN_TIMEOUT"
    COMPLETE = "COMPLETE"
    ERROR = "ERROR"
    UNKNOWN = "UNKNOWN"
    COLLECTED = "COLLECTED"


@dataclass(frozen=True, slots=True)
class SplitFile:
    name: str
    size_bytes: int
    sha256: str


@dataclass(slots=True)
class RunManifest:
    schema_version: int
    run_id: str
    owner: str
    state: str
    dataset_slug: str
    kernel_slug: str
    kernel_version: int | None
    runtime_dir: str
    result_dir: str
    splits: list[dict[str, Any]]
    source_sha256: str
    config_sha256: str
    kernel_sha256: str
    accelerator: str
    runtime_seconds: int
    queue_limit_seconds: int
    quota_confirmed_hours: float | None = None
    outputs_collected: bool = False
    history: list[dict[str, str]] = field(default_factory=list)
    export_only: bool = False

    @property
    def kernel_ref(self) -> str:
        if self.kernel_version is None:
            raise RuntimeError("The Kaggle kernel version is not known")
        return f"{self.owner}/{self.kernel_slug}/{self.kernel_version}"


KERNEL_TEMPLATE = Template(
    '''import base64
import hashlib
import io
import json
import os
import platform
import shutil
import sys
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

RUN_ID = $run_id
DATASET_SLUG = $dataset_slug
EXPORT_ONLY = $export_only
EXPECTED_SPLITS = $split_hashes
EXPECTED_SOURCE = $source_sha256
EXPECTED_CONFIG = $config_sha256
SOURCE_ARCHIVE_B64 = "$source_archive"
WORK_ROOT = Path("/kaggle/working")
INPUT_ROOT = Path("/kaggle/input")
OUTPUT_ROOT = WORK_ROOT / "results"


def digest_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def output_hashes(root):
    values = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise RuntimeError("Generated output contains a symbolic link")
        if path.is_file() and path.name != "run_manifest.json":
            values[path.relative_to(root).as_posix()] = digest_file(path)
    return values


def write_manifest(value):
    temporary = OUTPUT_ROOT / "run_manifest.tmp"
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\\n", encoding="utf-8")
    temporary.replace(OUTPUT_ROOT / "run_manifest.json")


if not INPUT_ROOT.is_dir():
    raise RuntimeError("Kaggle input root is missing")
expected_names = sorted(EXPECTED_SPLITS)
dataset_candidates = []
observed_inputs = {}
pending_directories = [INPUT_ROOT]
visited_directories = set()
while pending_directories:
    candidate = pending_directories.pop()
    if not candidate.is_dir():
        continue
    resolved_candidate = candidate.resolve()
    if resolved_candidate in visited_directories:
        continue
    visited_directories.add(resolved_candidate)
    entries = list(candidate.iterdir())
    file_entries = [entry for entry in entries if entry.is_file()]
    relative = candidate.relative_to(INPUT_ROOT).as_posix() or "."
    observed_inputs[relative] = sorted(entry.name for entry in file_entries)
    if sorted(entry.name for entry in file_entries) == expected_names:
        dataset_candidates.append(candidate)
    else:
        pending_directories.extend(entry for entry in entries if entry.is_dir())
if len(dataset_candidates) != 1:
    raise RuntimeError(
        "Expected exactly one attached directory containing the approved split files; "
        + json.dumps(observed_inputs, sort_keys=True)
    )
DATA_ROOT = dataset_candidates[0]
for name, expected in EXPECTED_SPLITS.items():
    path = DATA_ROOT / name
    if not path.is_file() or path.stat().st_size != expected["size_bytes"]:
        raise RuntimeError("The attached split file has an unexpected shape: " + name)
    if digest_file(path) != expected["sha256"]:
        raise RuntimeError("The attached split hash does not match: " + name)

archive = base64.b64decode(SOURCE_ARCHIVE_B64, validate=True)
if digest_bytes(archive) != EXPECTED_SOURCE:
    raise RuntimeError("The embedded source archive hash does not match")
expected_members = sorted(
    "rating_lstm/" + name for name in $source_files
)
with zipfile.ZipFile(io.BytesIO(archive)) as source_zip:
    members = sorted(source_zip.namelist())
    if members != expected_members:
        raise RuntimeError("The embedded source archive has an unexpected file set")
    for member in members:
        target = (WORK_ROOT / member).resolve()
        if not target.is_relative_to(WORK_ROOT.resolve()):
            raise RuntimeError("The embedded source archive path is unsafe")
    source_zip.extractall(WORK_ROOT)

config_path = WORK_ROOT / "rating_lstm" / "config.yaml"
if digest_file(config_path) != EXPECTED_CONFIG:
    raise RuntimeError("The embedded config hash does not match")

import numpy as np
import torch

if not torch.cuda.is_available() or torch.cuda.device_count() < 1:
    raise RuntimeError("A CUDA GPU is required; CPU fallback is disabled")
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
runtime = {
    "run_id": RUN_ID,
    "dataset_slug": DATASET_SLUG,
    "export_only": EXPORT_ONLY,
    "status": "RUNNING",
    "started_at_utc": datetime.now(timezone.utc).isoformat(),
    "source_sha256": EXPECTED_SOURCE,
    "config_sha256": EXPECTED_CONFIG,
    "split_files": EXPECTED_SPLITS,
    "python": platform.python_version(),
    "numpy": np.__version__,
    "torch": torch.__version__,
    "cuda": torch.version.cuda,
    "device": "cuda:0",
    "gpu_name": torch.cuda.get_device_name(0),
    "gpu_count_visible": torch.cuda.device_count(),
}
OUTPUT_ROOT.mkdir(parents=True, exist_ok=False)
write_manifest(runtime)
sys.path.insert(0, str(WORK_ROOT))
try:
    try:
        from rating_lstm.train import export_lstm, run_pipeline

        if EXPORT_ONLY:
            export_lstm(config_path, DATA_ROOT, OUTPUT_ROOT)
        else:
            run_pipeline(
                config_path=config_path,
                data_dir_override=DATA_ROOT,
                output_root_override=OUTPUT_ROOT,
            )
    except BaseException as error:
        runtime["status"] = "ERROR"
        runtime["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        runtime["error_type"] = type(error).__name__
        runtime["error"] = str(error)
        runtime["output_files"] = output_hashes(OUTPUT_ROOT)
        write_manifest(runtime)
        traceback.print_exc()
        raise
    else:
        runtime["status"] = "COMPLETE"
        runtime["ended_at_utc"] = datetime.now(timezone.utc).isoformat()
        runtime["output_files"] = output_hashes(OUTPUT_ROOT)
        write_manifest(runtime)
finally:
    shutil.rmtree(WORK_ROOT / "rating_lstm", ignore_errors=True)
'''
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load_config(config_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with config_path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict) or not isinstance(config.get("kaggle"), dict):
        raise ValueError("Configuration must define a kaggle section")
    kaggle = config["kaggle"]
    required = {
        "owner",
        "accelerator",
        "cli_version",
        "runtime_seconds",
        "queue_limit_seconds",
        "dataset_ready_timeout_seconds",
        "poll_interval_seconds",
        "kernel_source_max_bytes",
        "quota_min_hours",
    }
    missing = required - set(kaggle)
    if missing:
        raise ValueError(f"Missing Kaggle settings: {sorted(missing)}")
    if not re.fullmatch(r"[a-z0-9-]+", str(kaggle["owner"])):
        raise ValueError("Kaggle owner must be a valid slug")
    for name in (
        "runtime_seconds",
        "queue_limit_seconds",
        "dataset_ready_timeout_seconds",
        "poll_interval_seconds",
        "kernel_source_max_bytes",
    ):
        if int(kaggle[name]) <= 0:
            raise ValueError(f"Kaggle setting {name} must be positive")
    quota_min_hours = float(kaggle["quota_min_hours"])
    if not math.isfinite(quota_min_hours) or quota_min_hours <= 0:
        raise ValueError("Kaggle quota_min_hours must be finite and positive")
    dataset = config.get("dataset")
    if not isinstance(dataset, dict) or dataset.get("category") != "Musical_Instruments":
        raise ValueError("Kaggle bundle is restricted to Musical_Instruments")
    configured_data_dir = dataset.get("data_dir")
    if not isinstance(configured_data_dir, str) or not configured_data_dir:
        raise ValueError("Configuration must name the approved published split directory")
    configured_data_path = Path(configured_data_dir)
    if not configured_data_path.is_absolute():
        configured_data_path = PROJECT / configured_data_path
    if configured_data_path.resolve() != DEFAULT_DATA_DIR.resolve():
        raise ValueError("Configuration data directory must match the approved published splits")
    input_hashes = dataset.get("input_sha256")
    if (
        not isinstance(input_hashes, dict)
        or set(input_hashes) != set(SPLITS)
        or any(not re.fullmatch(r"[0-9a-f]{64}", str(value)) for value in input_hashes.values())
    ):
        raise ValueError("Configuration must pin SHA-256 for the three approved splits")
    return config, kaggle


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _serialize_manifest(manifest: RunManifest) -> dict[str, Any]:
    return asdict(manifest)


def _save_manifest(manifest: RunManifest) -> None:
    runtime = Path(manifest.runtime_dir)
    path = runtime / "manifest.json"
    if path.exists():
        current = json.loads(path.read_text(encoding="utf-8"))
        if current.get("run_id") != manifest.run_id or current.get("owner") != manifest.owner:
            raise RuntimeError("Run manifest identity changed")
    _atomic_json(path, _serialize_manifest(manifest))


def _load_manifest(runtime: Path) -> RunManifest:
    runtime = runtime.resolve()
    base = PACKAGE.resolve()
    if not runtime.is_relative_to(base):
        raise ValueError("Run directory must be inside rating_lstm/")
    path = runtime / "manifest.json"
    value = json.loads(path.read_text(encoding="utf-8"))
    result_dir = Path(value.get("result_dir", "")).resolve()
    if not result_dir.is_relative_to((PACKAGE / "results" / "runs").resolve()):
        raise ValueError("Result directory must stay under rating_lstm/results/runs")
    manifest = RunManifest(**value)
    if Path(manifest.runtime_dir).resolve() != runtime:
        raise RuntimeError("Run manifest points to a different directory")
    return manifest


def _transition(manifest: RunManifest, state: RunState, detail: str) -> None:
    previous = RunState(manifest.state)
    allowed = {
        RunState.PREPARED: {RunState.DATASET_SUBMITTING},
        RunState.DATASET_SUBMITTING: {RunState.DATASET_READY, RunState.UNKNOWN},
        RunState.DATASET_READY: {RunState.KERNEL_SUBMITTING, RunState.UNKNOWN},
        RunState.KERNEL_SUBMITTING: {RunState.SUBMITTED, RunState.UNKNOWN},
        RunState.SUBMITTED: {
            RunState.QUEUED,
            RunState.RUNNING,
            RunState.COMPLETE,
            RunState.ERROR,
            RunState.UNKNOWN,
        },
        RunState.QUEUED: {
            RunState.QUEUED,
            RunState.RUNNING,
            RunState.COMPLETE,
            RunState.ERROR,
            RunState.QUEUE_TIMEOUT,
            RunState.UNKNOWN,
        },
        RunState.RUNNING: {
            RunState.RUNNING,
            RunState.COMPLETE,
            RunState.ERROR,
            RunState.RUN_TIMEOUT,
            RunState.UNKNOWN,
        },
        RunState.QUEUE_TIMEOUT: {
            RunState.QUEUED,
            RunState.RUNNING,
            RunState.COMPLETE,
            RunState.ERROR,
            RunState.UNKNOWN,
        },
        RunState.RUN_TIMEOUT: {RunState.RUNNING, RunState.COMPLETE, RunState.ERROR, RunState.UNKNOWN},
        RunState.UNKNOWN: {
            RunState.DATASET_READY,
            RunState.SUBMITTED,
            RunState.QUEUED,
            RunState.RUNNING,
            RunState.COMPLETE,
            RunState.ERROR,
            RunState.UNKNOWN,
        },
        RunState.COMPLETE: {RunState.COLLECTED, RunState.COMPLETE, RunState.UNKNOWN},
        RunState.ERROR: {RunState.COLLECTED, RunState.ERROR, RunState.UNKNOWN},
        RunState.COLLECTED: {RunState.COLLECTED},
    }
    if state not in allowed[previous]:
        raise RuntimeError(f"Invalid run transition {previous.value} -> {state.value}")
    manifest.state = state.value
    manifest.history.append({"at_utc": _utc_now(), "state": state.value, "detail": detail})
    _save_manifest(manifest)


def _build_source_archive(config_path: Path) -> bytes:
    if config_path.is_symlink() or config_path.resolve() != (PACKAGE / "config.yaml").resolve():
        raise ValueError("Only the package's approved config.yaml can be bundled")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in SOURCE_FILES:
            path = config_path if name == "config.yaml" else PACKAGE / name
            if path.is_symlink() or not path.is_file():
                raise FileNotFoundError(f"Required source file is missing or unsafe: {name}")
            info = zipfile.ZipInfo(f"rating_lstm/{name}", date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100600 << 16
            archive.writestr(info, path.read_bytes())
    return buffer.getvalue()


def _kernel_source(
    manifest_values: dict[str, Any], source_archive: bytes, source_names: tuple[str, ...]
) -> str:
    expected_splits = {
        row["name"]: {"size_bytes": row["size_bytes"], "sha256": row["sha256"]}
        for row in manifest_values["splits"]
    }
    values = {
        "run_id": repr(manifest_values["run_id"]),
        "dataset_slug": repr(manifest_values["dataset_slug"]),
        "export_only": repr(manifest_values["export_only"]),
        "split_hashes": json.dumps(expected_splits, sort_keys=True),
        "source_sha256": repr(manifest_values["source_sha256"]),
        "config_sha256": repr(manifest_values["config_sha256"]),
        "source_archive": base64.b64encode(source_archive).decode("ascii"),
        "source_files": json.dumps(list(source_names)),
    }
    return KERNEL_TEMPLATE.substitute(values)


def prepare(
    runtime_root: Path = DEFAULT_RUNTIME_ROOT,
    config_path: Path = PACKAGE / "config.yaml",
    *,
    export_only: bool = False,
) -> Path:
    data_dir = DEFAULT_DATA_DIR.resolve()
    split_names = EXPORT_SPLITS if export_only else SPLITS
    runtime_root = runtime_root.resolve()
    if config_path.is_symlink() or config_path.resolve() != (PACKAGE / "config.yaml").resolve():
        raise ValueError("Only the package's approved config.yaml can be bundled")
    config, settings = _load_config(config_path)
    expected_hashes = config["dataset"]["input_sha256"]
    if runtime_root != DEFAULT_RUNTIME_ROOT.resolve() and not runtime_root.is_relative_to(PACKAGE.resolve()):
        raise ValueError("Runtime staging must stay inside rating_lstm/")
    runtime_root.mkdir(parents=True, exist_ok=True, mode=0o700)
    sources: list[Path] = []
    for name in split_names:
        source = data_dir / name
        if source.is_symlink() or not source.is_file() or source.resolve().parent != data_dir:
            raise ValueError(f"Split path is missing or unsafe: {name}")
        if _sha256_file(source) != expected_hashes[name]:
            raise ValueError(f"Published split hash does not match the approved input: {name}")
        sources.append(source)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    runtime = runtime_root / run_id
    runtime.mkdir(parents=True, exist_ok=False, mode=0o700)
    dataset_dir = runtime / "dataset"
    kernel_dir = runtime / "kernel"
    dataset_dir.mkdir(mode=0o700)
    kernel_dir.mkdir(mode=0o700)
    split_files: list[SplitFile] = []
    for name, source in zip(split_names, sources, strict=True):
        target = dataset_dir / name
        shutil.copyfile(source, target)
        target.chmod(0o600)
        source_hash = _sha256_file(source)
        if target.stat().st_size != source.stat().st_size or _sha256_file(target) != source_hash:
            raise RuntimeError(f"Split copy verification failed: {name}")
        split_files.append(SplitFile(name, target.stat().st_size, source_hash))
    source_archive = _build_source_archive(config_path)
    source_path = runtime / "source.zip"
    source_path.write_bytes(source_archive)
    source_path.chmod(0o600)
    config_hash = _sha256_file(config_path)
    slug_suffix = run_id.replace("T", "").replace("-", "")[-16:].lower()
    dataset_slug = f"mi-rating-input-{slug_suffix}"
    kernel_slug = f"mi-rating-lstm-{slug_suffix}"
    result_dir = PACKAGE / "results" / "runs" / f"kaggle-{run_id}"
    if result_dir.exists():
        raise FileExistsError(result_dir)
    manifest = RunManifest(
        schema_version=1,
        run_id=run_id,
        owner=str(settings["owner"]),
        state=RunState.PREPARED.value,
        dataset_slug=dataset_slug,
        kernel_slug=kernel_slug,
        kernel_version=None,
        runtime_dir=str(runtime),
        result_dir=str(result_dir),
        splits=[asdict(item) for item in split_files],
        source_sha256=_sha256_bytes(source_archive),
        config_sha256=config_hash,
        kernel_sha256="",
        accelerator=str(settings["accelerator"]),
        runtime_seconds=int(settings["runtime_seconds"]),
        queue_limit_seconds=int(settings["queue_limit_seconds"]),
        export_only=export_only,
    )
    manifest_values = _serialize_manifest(manifest)
    kernel = _kernel_source(manifest_values, source_archive, SOURCE_FILES)
    kernel_path = kernel_dir / "kernel.py"
    kernel_path.write_text(kernel, encoding="utf-8")
    kernel_path.chmod(0o600)
    max_kernel_bytes = int(settings["kernel_source_max_bytes"])
    if kernel_path.stat().st_size > max_kernel_bytes:
        raise ValueError(f"Generated kernel exceeds {max_kernel_bytes} bytes")
    manifest.kernel_sha256 = _sha256_file(kernel_path)
    metadata_path = kernel_dir / "kernel-metadata.json"
    metadata_path.write_text(
        json.dumps(_kernel_metadata(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (dataset_dir / "dataset-metadata.json").write_text(
        json.dumps(_dataset_metadata(manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    _save_manifest(manifest)
    return runtime


def _run_cli(arguments: list[str], timeout: int) -> str:
    try:
        result = subprocess.run(
            [*CLI, *arguments],
            check=True,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError("Kaggle CLI call timed out; remote state may be unknown") from error
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Kaggle CLI call failed with exit status {error.returncode}") from error
    return result.stdout.strip()


def _require_cli_version(expected: str) -> None:
    version = _run_cli(["--version"], timeout=30)
    if version != f"Kaggle CLI {expected}":
        raise RuntimeError(f"Kaggle CLI {expected} is required")


def _kernel_metadata(manifest: RunManifest) -> dict[str, Any]:
    suffix = manifest.run_id.replace("T", "").replace("-", "")[-16:].lower()
    return {
        "id": f"{manifest.owner}/{manifest.kernel_slug}",
        "title": f"MI Rating LSTM {suffix}",
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "true",
        "enable_tpu": "false",
        "machine_shape": manifest.accelerator,
        "accelerator": manifest.accelerator,
        "enable_internet": "false",
        "dataset_sources": [f"{manifest.owner}/{manifest.dataset_slug}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def _dataset_metadata(manifest: RunManifest) -> dict[str, Any]:
    suffix = manifest.run_id.replace("T", "").replace("-", "")[-16:].lower()
    return {
        "id": f"{manifest.owner}/{manifest.dataset_slug}",
        "title": f"Amazon MI Rating Input {suffix}",
        "isPrivate": True,
        "licenses": [{"name": "unknown"}],
    }


def _verify_dataset_ready(manifest: RunManifest, timeout_seconds: int, poll_interval_seconds: int) -> None:
    dataset_ref = f"{manifest.owner}/{manifest.dataset_slug}"
    deadline = time.monotonic() + timeout_seconds
    expected_files = {row["name"]: row["size_bytes"] for row in manifest.splits}
    while True:
        try:
            status = json.loads(
                _run_cli(["datasets", "status", dataset_ref, "--format", "json"], timeout=60)
            )
        except (RuntimeError, json.JSONDecodeError) as error:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Kaggle input dataset status stayed unavailable") from error
            time.sleep(min(poll_interval_seconds, remaining))
            continue
        if status.get("status") in {"failed", "error"}:
            raise RuntimeError("Kaggle reported that the input dataset failed to publish")
        if status.get("status") == "ready":
            version = int(status.get("current_version_number", 0))
            if version > 1:
                raise RuntimeError("A new unique input dataset unexpectedly has multiple versions")
            if version == 1:
                try:
                    files = json.loads(
                        _run_cli(["datasets", "files", dataset_ref, "--format", "json"], timeout=60)
                    )
                except (RuntimeError, json.JSONDecodeError):
                    files = None
                actual_files = {
                    row["name"]: int(row["size"])
                    for row in files or []
                    if isinstance(row, dict) and "name" in row and "size" in row
                }
                if files is not None and actual_files == expected_files and len(files) == len(expected_files):
                    break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Kaggle input dataset did not become ready with the exact files in time")
        time.sleep(min(poll_interval_seconds, remaining))

    metadata_dir = Path(manifest.runtime_dir) / f"dataset-verification-{uuid.uuid4().hex[:8]}"
    metadata_dir.mkdir(mode=0o700, exist_ok=False)
    _run_cli(["datasets", "metadata", dataset_ref, "-p", str(metadata_dir)], timeout=300)
    metadata_path = metadata_dir / "dataset-metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise RuntimeError("Remote dataset metadata could not be verified")
    info = json.loads(metadata_path.read_text(encoding="utf-8")).get("info", {})
    if (
        info.get("ownerUser") != manifest.owner
        or info.get("datasetSlug") != manifest.dataset_slug
        or info.get("isPrivate") is not True
        or info.get("licenses") != [{"name": "unknown"}]
    ):
        raise RuntimeError("Remote input dataset privacy or identity verification failed")
def _validate_prepared(manifest: RunManifest) -> tuple[Path, Path]:
    runtime = Path(manifest.runtime_dir).resolve()
    kernel_dir = runtime / "kernel"
    dataset_dir = runtime / "dataset"
    config_path = PACKAGE / "config.yaml"
    config, settings = _load_config(config_path)
    if _sha256_file(config_path) != manifest.config_sha256:
        raise RuntimeError("Prepared config is stale")
    if (
        manifest.owner != settings["owner"]
        or manifest.accelerator != settings["accelerator"]
        or manifest.runtime_seconds != int(settings["runtime_seconds"])
        or manifest.queue_limit_seconds != int(settings["queue_limit_seconds"])
    ):
        raise RuntimeError("Prepared Kaggle settings are stale")
    if type(manifest.export_only) is not bool:
        raise RuntimeError("Prepared run mode is invalid")
    split_names = EXPORT_SPLITS if manifest.export_only else SPLITS
    pinned_hashes = {name: config["dataset"]["input_sha256"][name] for name in split_names}
    if {row["name"]: row["sha256"] for row in manifest.splits} != pinned_hashes:
        raise RuntimeError("Prepared split hashes do not match the approved inputs")
    source_archive = _build_source_archive(config_path)
    if _sha256_bytes(source_archive) != manifest.source_sha256:
        raise RuntimeError("Prepared source archive is stale")
    current_kernel = _kernel_source(_serialize_manifest(manifest), source_archive, SOURCE_FILES)
    if _sha256_bytes(current_kernel.encode("utf-8")) != manifest.kernel_sha256:
        raise RuntimeError("Prepared kernel source is stale")
    expected_dataset_names = set(split_names) | {"dataset-metadata.json"}
    actual_dataset_names = {path.name for path in dataset_dir.iterdir()}
    if actual_dataset_names != expected_dataset_names:
        raise RuntimeError("Dataset staging does not match the exact allowlist")
    if {path.name for path in kernel_dir.iterdir()} != {"kernel.py", "kernel-metadata.json"}:
        raise RuntimeError("Kernel staging does not match the exact allowlist")
    if [row["name"] for row in manifest.splits] != list(split_names):
        raise RuntimeError("Run manifest split order is invalid")
    source_path = runtime / "source.zip"
    if source_path.is_symlink() or not source_path.is_file() or _sha256_file(source_path) != manifest.source_sha256:
        raise RuntimeError("Staged source archive hash changed")
    for row in manifest.splits:
        path = dataset_dir / row["name"]
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("Staged split is missing or unsafe")
        if path.stat().st_size != row["size_bytes"] or _sha256_file(path) != row["sha256"]:
            raise RuntimeError("Staged split hash changed")
    if _sha256_file(kernel_dir / "kernel.py") != manifest.kernel_sha256:
        raise RuntimeError("Generated kernel hash changed")
    kernel_metadata = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
    if kernel_metadata != _kernel_metadata(manifest):
        raise RuntimeError("Kernel metadata violates the private GPU execution policy")
    dataset_metadata = json.loads((dataset_dir / "dataset-metadata.json").read_text(encoding="utf-8"))
    if dataset_metadata != _dataset_metadata(manifest):
        raise RuntimeError("Dataset metadata does not match its private-input specification")
    return kernel_dir, dataset_dir


def _parse_push_version(output: str, manifest: RunManifest) -> int:
    matches = re.findall(
        r"^Kernel version (\d+) successfully pushed\.\s+Please check progress at (\S+)$",
        output,
        re.MULTILINE,
    )
    if len(matches) != 1:
        raise RuntimeError("Kaggle push receipt is ambiguous; submission state is unknown")
    version = int(matches[0][0])
    if version != 1:
        raise RuntimeError("A new unique kernel was expected to start at version 1")
    receipt_url = urlsplit(matches[0][1])
    path_parts = [part for part in receipt_url.path.split("/") if part]
    expected = [manifest.owner, manifest.kernel_slug]
    if (
        receipt_url.scheme != "https"
        or receipt_url.hostname not in {"www.kaggle.com", "kaggle.com"}
        or not any(path_parts[index : index + 2] == expected for index in range(len(path_parts) - 1))
    ):
        raise RuntimeError("Kaggle push receipt points to an unexpected kernel")
    return version


def _parse_status(output: str, kernel_ref: str) -> str:
    matches = re.findall(
        rf"^{re.escape(kernel_ref)} has status \"KernelWorkerStatus\.([A-Z_]+)\"$",
        output,
        re.MULTILINE,
    )
    if len(matches) != 1:
        raise RuntimeError("Kaggle status receipt is ambiguous")
    return matches[0]


def _status(manifest: RunManifest) -> str:
    return _parse_status(
        _run_cli(["kernels", "status", manifest.kernel_ref], timeout=60),
        manifest.kernel_ref,
    )


def _verify_remote_kernel(manifest: RunManifest, kernel_dir: Path) -> None:
    runtime = Path(manifest.runtime_dir)
    pull_dir = runtime / f"kernel-verification-{uuid.uuid4().hex[:8]}"
    pull_dir.mkdir(mode=0o700, exist_ok=False)
    _run_cli(
        ["kernels", "pull", manifest.kernel_ref, "-p", str(pull_dir), "-m"],
        timeout=300,
    )
    metadata_path = pull_dir / "kernel-metadata.json"
    if metadata_path.is_symlink() or not metadata_path.is_file():
        raise RuntimeError("Remote kernel metadata could not be verified")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    expected_dataset = f"{manifest.owner}/{manifest.dataset_slug}"
    if (
        metadata.get("id") != f"{manifest.owner}/{manifest.kernel_slug}"
        or metadata.get("is_private") is not True
        or metadata.get("enable_gpu") is not True
        or metadata.get("enable_tpu") is not False
        or metadata.get("enable_internet") is not False
        or metadata.get("machine_shape") != manifest.accelerator
        or metadata.get("dataset_sources") != [expected_dataset]
        or metadata.get("competition_sources") != []
        or metadata.get("kernel_sources") != []
        or metadata.get("model_sources") != []
    ):
        raise RuntimeError("Remote kernel policy or dataset attachment did not match the approved metadata")
    code_name = metadata.get("code_file")
    if not isinstance(code_name, str) or Path(code_name).is_absolute() or ".." in Path(code_name).parts:
        raise RuntimeError("Remote kernel source path is unsafe")
    remote_code = (pull_dir / code_name).resolve()
    if (
        not remote_code.is_relative_to(pull_dir.resolve())
        or remote_code.is_symlink()
        or not remote_code.is_file()
        or _sha256_file(remote_code) != manifest.kernel_sha256
    ):
        raise RuntimeError("Remote kernel source does not match the prepared run")
    if _sha256_file(kernel_dir / "kernel.py") != manifest.kernel_sha256:
        raise RuntimeError("Prepared kernel source changed during submission")


def _remote_manifest(download: Path, manifest: RunManifest) -> tuple[Path, dict[str, Any]]:
    for candidate in download.rglob("*"):
        if candidate.is_symlink():
            raise RuntimeError("Remote output contains a symbolic link")
    candidates = list(download.rglob("run_manifest.json"))
    if len(candidates) != 1:
        raise RuntimeError("Remote output must contain exactly one run manifest")
    path = candidates[0]
    root = path.parent.resolve()
    value = json.loads(path.read_text(encoding="utf-8"))
    expected_splits = {
        row["name"]: {"size_bytes": row["size_bytes"], "sha256": row["sha256"]}
        for row in manifest.splits
    }
    if (
        value.get("run_id") != manifest.run_id
        or value.get("source_sha256") != manifest.source_sha256
        or value.get("config_sha256") != manifest.config_sha256
        or value.get("split_files") != expected_splits
        or value.get("export_only", False) is not manifest.export_only
    ):
        raise RuntimeError("Remote output provenance does not match the prepared run")
    output_files = value.get("output_files")
    if not isinstance(output_files, dict):
        raise RuntimeError("Remote output manifest is missing file hashes")
    actual_files = {
        item.relative_to(root).as_posix()
        for item in root.rglob("*")
        if item.is_file() and item.name != "run_manifest.json"
    }
    if actual_files != set(output_files):
        raise RuntimeError("Remote output file set does not match its manifest")
    required_files = REQUIRED_EXPORT_FILES if manifest.export_only else REQUIRED_RESULT_FILES
    if value.get("status") == "COMPLETE" and set(output_files) != required_files:
        raise RuntimeError("Completed run is missing required experiment outputs")
    for relative, expected_hash in output_files.items():
        relative_path = Path(relative)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            raise RuntimeError("Remote output manifest contains an unsafe path")
        candidate = (root / relative_path).resolve()
        if not candidate.is_relative_to(root) or candidate.is_symlink() or not candidate.is_file():
            raise RuntimeError("Remote output contains an unsafe path")
        if _sha256_file(candidate) != expected_hash:
            raise RuntimeError("Remote output hash mismatch")
    return root, value


def _collect_outputs(manifest: RunManifest, expected_status: str) -> Path:
    runtime = Path(manifest.runtime_dir)
    download = runtime / f"download-{uuid.uuid4().hex[:8]}"
    download.mkdir(mode=0o700, exist_ok=False)
    try:
        _run_cli(["kernels", "output", manifest.kernel_ref, "-p", str(download), "-q"], timeout=300)
        source_root, remote = _remote_manifest(download, manifest)
        if remote.get("status") != expected_status:
            raise RuntimeError("Remote output status mismatch")
        if expected_status == "COMPLETE":
            if remote.get("device") != "cuda:0" or not remote.get("gpu_name"):
                raise RuntimeError("Completed run did not record an actual CUDA device")
            destination = Path(manifest.result_dir)
            if destination.exists():
                raise FileExistsError(destination)
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_name(f".{destination.name}.collect-{uuid.uuid4().hex[:8]}")
            shutil.copytree(source_root, temporary, symlinks=False)
            copied_root, copied_manifest = _remote_manifest(temporary, manifest)
            if copied_root != temporary.resolve() or copied_manifest != remote:
                raise RuntimeError("Copied result verification failed")
            if manifest.export_only:
                (temporary / "rating_lstm.pt").chmod(0o600)
            _atomic_json(
                temporary / "collection_manifest.json",
                {
                    "run_id": manifest.run_id,
                    "kernel_ref": manifest.kernel_ref,
                    "kernel_sha256": manifest.kernel_sha256,
                    "source_sha256": manifest.source_sha256,
                    "config_sha256": manifest.config_sha256,
                    "collected_at_utc": _utc_now(),
                },
            )
            if destination.exists():
                raise FileExistsError(destination)
            os.rename(temporary, destination)
            manifest.outputs_collected = True
            _transition(manifest, RunState.COLLECTED, "verified outputs copied to a new result directory")
            return destination
        manifest.outputs_collected = True
        _transition(manifest, RunState.ERROR, "failed kernel outputs preserved in the private run directory")
        return source_root
    except Exception:
        _transition(manifest, RunState.UNKNOWN, "output collection failed or was ambiguous")
        raise


def _update_from_status(manifest: RunManifest, status: str) -> str:
    state_map = {
        "QUEUED": RunState.QUEUED,
        "RUNNING": RunState.RUNNING,
        "COMPLETE": RunState.COMPLETE,
        "ERROR": RunState.ERROR,
    }
    if status == "CANCEL_ACKNOWLEDGED":
        _transition(manifest, RunState.UNKNOWN, "Kaggle acknowledged cancellation; queued work may still resume")
        return status
    target = state_map.get(status)
    if target is None:
        _transition(manifest, RunState.UNKNOWN, "Kaggle returned an unsupported status")
        raise RuntimeError(f"Unsupported Kaggle status {status}")
    if manifest.state in (RunState.QUEUE_TIMEOUT.value, RunState.RUN_TIMEOUT.value) and target in (
        RunState.QUEUED,
        RunState.RUNNING,
    ):
        _transition(manifest, RunState.UNKNOWN, "kernel remained active after a local timeout; inspect manually")
        return status
    if target != RunState(manifest.state):
        _transition(manifest, target, f"Kaggle reported {status}")
    if target in (RunState.COMPLETE, RunState.ERROR):
        _collect_outputs(manifest, status)
    return status


def launch(runtime: Path, quota_remaining_hours: float) -> Path | None:
    if not math.isfinite(quota_remaining_hours):
        raise ValueError("A finite current quota attestation is required")
    manifest = _load_manifest(runtime)
    _, settings = _load_config(PACKAGE / "config.yaml")
    required_hours = max(manifest.runtime_seconds / 3600, float(settings["quota_min_hours"]))
    if quota_remaining_hours < required_hours:
        raise ValueError(f"At least {required_hours:g} current weekly GPU hours are required")
    if manifest.state not in (RunState.PREPARED.value, RunState.DATASET_READY.value):
        raise RuntimeError(f"This run is one-shot and cannot launch from {manifest.state}")
    kernel_dir, dataset_dir = _validate_prepared(manifest)
    _require_cli_version(str(settings["cli_version"]))
    manifest.quota_confirmed_hours = quota_remaining_hours
    if manifest.state == RunState.PREPARED.value:
        _transition(manifest, RunState.DATASET_SUBMITTING, "private dataset upload reserved")
        try:
            _run_cli(["datasets", "create", "-p", str(dataset_dir), "--keep-tabular", "-q"], timeout=600)
        except Exception:
            _transition(manifest, RunState.UNKNOWN, "dataset creation response was ambiguous; do not retry upload")
            raise
    try:
        _verify_dataset_ready(
            manifest,
            int(settings["dataset_ready_timeout_seconds"]),
            int(settings["poll_interval_seconds"]),
        )
    except Exception:
        _transition(manifest, RunState.UNKNOWN, "dataset readiness verification failed; do not retry upload")
        raise
    if manifest.state != RunState.DATASET_READY.value:
        _transition(manifest, RunState.DATASET_READY, "private dataset version 1 is ready with exact files verified")
    _transition(manifest, RunState.KERNEL_SUBMITTING, "single kernel submission reserved")
    try:
        output = _run_cli(
            [
                "kernels",
                "push",
                "-p",
                str(kernel_dir),
                "-t",
                str(manifest.runtime_seconds),
                "--accelerator",
                manifest.accelerator,
            ],
            timeout=600,
        )
        manifest.kernel_version = _parse_push_version(output, manifest)
    except Exception:
        _transition(manifest, RunState.UNKNOWN, "kernel submission response was ambiguous; do not retry")
        raise
    _transition(manifest, RunState.SUBMITTED, "Kaggle acknowledged kernel version")
    try:
        _verify_remote_kernel(manifest, kernel_dir)
    except Exception:
        _transition(manifest, RunState.UNKNOWN, "remote kernel policy or dataset attachment verification failed")
        raise
    return _poll(manifest, int(settings["poll_interval_seconds"]))


def _elapsed_from_history(manifest: RunManifest, state: RunState) -> float | None:
    record = next(
        (item for item in reversed(manifest.history) if item.get("state") == state.value),
        None,
    )
    if record is None:
        return None
    try:
        started = datetime.fromisoformat(record["at_utc"])
    except (KeyError, ValueError):
        return None
    return max(0.0, (datetime.now(timezone.utc) - started).total_seconds())


def _poll(manifest: RunManifest, poll_interval_seconds: int) -> Path | None:
    queue_elapsed = _elapsed_from_history(manifest, RunState.KERNEL_SUBMITTING) or 0.0
    queue_deadline = time.monotonic() + max(0.0, manifest.queue_limit_seconds - queue_elapsed)
    running_elapsed = _elapsed_from_history(manifest, RunState.RUNNING)
    run_deadline = (
        time.monotonic() + max(0.0, manifest.runtime_seconds - running_elapsed)
        if running_elapsed is not None
        else None
    )
    while True:
        try:
            status = _status(manifest)
        except Exception:
            _transition(manifest, RunState.UNKNOWN, "kernel status response was ambiguous; do not resubmit")
            raise
        now = time.monotonic()
        if status == "QUEUED":
            if run_deadline is not None:
                _transition(manifest, RunState.UNKNOWN, "kernel returned to queue after running")
                raise RuntimeError("Kaggle kernel returned to QUEUED")
            if manifest.state != RunState.QUEUED.value:
                _transition(manifest, RunState.QUEUED, "Kaggle kernel is queued")
            remaining = queue_deadline - now
            if remaining <= 0:
                _transition(manifest, RunState.QUEUE_TIMEOUT, "30-minute queue limit reached; cancel manually")
                raise TimeoutError("Kaggle kernel stayed queued; cancel it in Kaggle UI and do not resubmit")
            time.sleep(min(poll_interval_seconds, remaining))
            continue
        if status == "RUNNING":
            if run_deadline is None:
                run_deadline = now + manifest.runtime_seconds
            if manifest.state != RunState.RUNNING.value:
                _transition(manifest, RunState.RUNNING, "Kaggle kernel is running")
            remaining = run_deadline - now
            if remaining <= 0:
                _transition(manifest, RunState.RUN_TIMEOUT, "60-minute runtime limit reached")
                raise TimeoutError("Kaggle kernel exceeded its runtime limit; inspect status and do not resubmit")
            time.sleep(min(poll_interval_seconds, remaining))
            continue
        _update_from_status(manifest, status)
        return Path(manifest.result_dir) if manifest.state == RunState.COLLECTED.value else None


def recover(runtime: Path) -> str:
    manifest = _load_manifest(runtime)
    if manifest.state == RunState.COLLECTED.value or (
        manifest.state == RunState.ERROR.value and manifest.outputs_collected
    ):
        return manifest.state
    timed_out = manifest.state in (RunState.QUEUE_TIMEOUT.value, RunState.RUN_TIMEOUT.value)
    if manifest.kernel_version is None:
        submission_reserved = any(
            item.get("state") == RunState.KERNEL_SUBMITTING.value
            for item in manifest.history
        )
        dataset_reserved = any(
            item.get("state") == RunState.DATASET_SUBMITTING.value
            for item in manifest.history
        )
        if (
            manifest.state == RunState.UNKNOWN.value
            and dataset_reserved
            and not submission_reserved
        ):
            _, settings = _load_config(PACKAGE / "config.yaml")
            _verify_dataset_ready(
                manifest,
                int(settings["dataset_ready_timeout_seconds"]),
                int(settings["poll_interval_seconds"]),
            )
            _transition(
                manifest,
                RunState.DATASET_READY,
                "recovered private dataset version 1 after a transient readiness lookup failure",
            )
            return manifest.state
        if manifest.state not in (RunState.KERNEL_SUBMITTING.value, RunState.UNKNOWN.value) or not submission_reserved:
            raise RuntimeError("No kernel version was acknowledged; inspect Kaggle manually and do not resubmit")
        kernel_ref = f"{manifest.owner}/{manifest.kernel_slug}/1"
        status = _parse_status(
            _run_cli(["kernels", "status", kernel_ref], timeout=60),
            kernel_ref,
        )
        manifest.kernel_version = 1
        manifest.history.append(
            {
                "at_utc": _utc_now(),
                "state": manifest.state,
                "detail": "pinned kernel version 1 verified after an ambiguous push receipt",
            }
        )
        _save_manifest(manifest)
    else:
        status = _status(manifest)
    _update_from_status(manifest, status)
    if status in ("QUEUED", "RUNNING") and not timed_out:
        _, settings = _load_config(PACKAGE / "config.yaml")
        _poll(manifest, int(settings["poll_interval_seconds"]))
    return manifest.state


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and run one private Kaggle rating-LSTM job")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--runtime-root", type=Path, default=DEFAULT_RUNTIME_ROOT)
    prepare_parser.add_argument("--config", type=Path, default=PACKAGE / "config.yaml")
    prepare_parser.add_argument("--export-only", action="store_true")
    launch_parser = subparsers.add_parser("launch")
    launch_parser.add_argument("runtime", type=Path)
    launch_parser.add_argument("--quota-remaining-hours", type=float, required=True)
    recover_parser = subparsers.add_parser("recover")
    recover_parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        print(prepare(args.runtime_root, args.config, export_only=args.export_only))
    elif args.command == "launch":
        result = launch(args.runtime, args.quota_remaining_hours)
        if result:
            print(result)
    else:
        print(recover(args.runtime))


if __name__ == "__main__":
    main()
