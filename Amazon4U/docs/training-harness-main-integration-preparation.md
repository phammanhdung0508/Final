# H-REF main integration, preparation only

> **Document status: historical** (labelled 2026-10-30). The text below is unchanged and kept as evidence; it is not current guidance. Current: [`training-harness.md`](training-harness.md) and [`training-harness-device-transition.md`](training-harness-device-transition.md). See the [docs index](README.md).

## Decision and present authority

Pi-only preparation is complete. **Integration and test execution are NOT AUTHORIZED.**
The user approved inspection/hash comparison and an integration/verification proposal,
not transfer, implementation, probes, Worker/SDK calls or tests. Exact discussion and
metadata-only evidence:
`../data/reports/training-harness-main-integration-preparation-v1/`.
Machine-readable proposal: `../configs/training-harness-main-integration-preparation.json`.

H-REF remains **ACCEPT/task_only in isolation** under its unchanged independent Pi
record: `../data/reports/training-harness-h-ref-v1/pi-final-acceptance-v1/review.json`.
Deployment is **NOT_AUTHORIZED**. This preparation is not main-integration ACCEPT.

## Independently checked starting point

- Main HEAD: `5d0d8e176e8c0d1781bf480065a2fd994dc3644f`. This existing HEAD differs
  from the historical acceptance-monitoring HEAD; Pi made no commit or Git write.
- All **322 pinned isolated files** still match the accepted artifact; all **26 inherited
  Python source/test modules** match their main counterparts byte-for-byte.
- All six transfer destinations below are absent, including the API document. No
  overwrite, merge, API adaptation, dependency revision or old-main document archive is
  needed at the inspected state.
- Static AST inspection finds **389 main test methods**, **412 in isolation**, exactly
  **23 additive H methods**. These are static inventories, NOT new passing test results.
- Sixteen shared non-code files differ: governance/status docs, two lifecycle/preparation
  JSON files and legacy-runner instruction overlays. Complete diff and hashes are in
  `inspection.json` and `main-context-drift.diff`. They must NOT be replaced from the
  older isolated tree. Frozen protocol snapshots/manifests and scientific configurations
  match. Lifecycle scientific/authorization guard values are unchanged.
- `test_protocol_lifecycle.py` actually reads main configuration and frozen snapshots;
  this is why new full main verification is required despite matching Python files.
  H source-closure fixtures use independently supplied synthetic bytes, not host file
  acquisition. Moving files does not authenticate deployed source origin.

No implementation compatibility defect was found. A Worker is not currently needed.
Environment/runtime readiness is not newly established: no framework import, capability
probe or workload ran. Fresh source/native/test safety review remains an execution gate.

## Exact proposed transfer

Copy only these six files, from
`.worktrees/training-harness-implementation-v1/Amazon4U/` into the same main-relative
paths, with the SHA-256 values pinned in the companion configuration:

1. `scripts/training_data.py`
2. `scripts/training_harness.py`
3. `scripts/training_entrypoint.py`
4. `tests/test_training_data.py`
5. `tests/test_training_harness.py`
6. `docs/training-harness.md`

Keep the source tree and every old report/cache/failed receipt audit-only and intact.
Prevalidate all sources, target absence and protected state before exclusive creation;
verify every transferred hash. Partial transfer or collision means STOP and preserve
facts, not overwrite, rollback, automatic cleanup or source correction.

The copied API document retains its historical SDK-proposal status paragraphs. Do not
rewrite accepted bytes to present a new result. A separate current-main status document
must distinguish that provenance from the later accepted/integrated state.

## Proposed future execution sequence, requires separate approval

1. Record fresh integration authority and exact permitted paths. Recheck this HEAD,
   artifact, dependency/configuration hashes and destination absence. Unexpected drift
   requires assessment, not silent adaptation. Preserve unrelated user state.
2. Prepare a **new main-specific verification wrapper** under
   `data/reports/training-harness-main-integration-v1/`. Reuse byte-identical reviewed
   `OwnedCache` and its nine mock-only checks. Review the actual new wrapper and full
   selected source/tests/callers/native paths before executing anything.
3. One mock-only infrastructure invocation (nine checks), then **one unchanged full
   main baseline: 389 tests**, with fresh private scratch/cache and complete receipts.
   Baseline must pass before any H transfer. This adds no H-specific Adam work.
4. Mechanically transfer exactly the six files. No Worker or implementation changes.
5. **One full main post-transfer regression: 412 tests**, all 389 inherited IDs, 34 D3
   methods, 35 ledgers/3564 expanded cases and 23 additive H methods retained/passing.
6. Pi independently reviews complete results, final exact bytes, owner-safe cleanup,
   scope/preservation and every applicable original H criterion and report disposition.
   Only then record a separate main-integration decision. A green child without a
   passing supervisor/preservation/required-empty scratch is not acceptance.

Both main commands retain the existing full `unittest` discovery/verbosity/success and
zero-skip predicate, run from main with the existing `.venv/bin/python -B`, and use only
stage-specific fresh scratch/cache configuration. Exact proposed child argv, supervisor
entrypoints and output paths are in the configuration. No subset, smoke/import probe,
compileall, diagnostics, profiler, thread/environment retuning, test rewrite or retry.

Old verifiers MUST NOT be rerun, patched or redirected: they bind isolated paths,
old HEAD and already-consumed one-shot directories. Their failed/passing receipts stay
historical. The new wrapper must snapshot current main, not import the old snapshot
helper and silently alter its plan. Copying the cache primitive does not, by itself,
verify new wrapper routing/preservation logic. These implementation/preflight gates are
pending, not disguised as work already completed during preparation.

## Proposed budgets and cleanup contract

- Exactly **two new full main runs**, each <=240 seconds, peak child RSS <=2 GiB,
  complete stdout/stderr <=8 MiB each, fresh scratch <=64 MiB and empty afterward.
- One separately counted mock-only invocation, <=60 seconds/2 GiB/8 MiB per stream.
  Only stdlib and the declared cache helper are imported; no target scientific/runtime
  modules or framework imports, real cache mkdir/rmdir or workload subsets.
- Original tiny fixture limits remain: <=8 users/12 products/8 metadata nodes per type,
  CPU float32/64 dimensions, <=2 MiB per file/decoded object, <=8 MiB concurrent fixture
  data/128 files, <=4 actual epochs/Adam steps per numeric trajectory, <=128 new H steps
  per full suite and the unchanged <=256 whole-H cap. Current source static bound is
  36 successful H Adam steps for the integrated suite; previous inferred 72 would become
  108 on that completed path, not a newly instrumented global count.
- Parent creates distinct fresh 0700 scratch roots and `inductor-cache`; only child-scoped
  TMPDIR/TORCHINDUCTOR_CACHE_DIR/PYTHONDONTWRITEBYTECODE are set. No parent/global tuning.
  Record creator/manager/consumer PIDs and held directory dev/inode/UID/mode.
- After child settlement, remove only the exact verified **owned empty cache**, retain
  empty scratch root. Foreign/replaced/nonempty entries cause FAIL and preservation,
  never recursive deletion or adoption of an old cache. Apply success/failure cleanup.
- Preservation hashing: <=128 MiB/file, <=512 MiB aggregate, <=60 seconds/file and
  <=300 seconds/snapshot. Outer supervisor ceiling is 900 seconds per stage to include
  before/after metadata work; it does not extend the 240-second child deadline.
  The proposal explicitly includes root tracked/nonignored files, recursive nested-repo
  HEAD/index/status/content sentinels, accepted/retired ignored artifacts and reports,
  existing output/cache directories and new verifier/control files. Exact roots and
  active-stage-only output exclusions are in the configuration. No sibling writes.
  Interrupted/unstable/over-budget snapshots block acceptance, not silent exclusions.
  Undeclared ignored paths are not exhaustively monitored. Monitoring is not an OS
  sandbox, exhaustive transient-write record, hostile-same UID atomic-unlink guarantee or
  total-process-tree RAM accounting.

Historical counters stay **SDK 4/native 1/full-H4**; original full-run allowance remaining
is zero. Proposed main runs are a separately authorized addition, not a reset. If both
start, cumulative H-associated full discoveries become six. Reserved slots are not
consumed runs. Any failure, timeout, unsafe path or stale evidence stops the sequence;
no automatic rerun, extra Worker/SDK, correction or rollback.

## Approval boundary

The proposal covers Pi's limited new verification-wrapper adaptation, byte-identical
cache helper/check copies, one mock-only invocation, two full runs, exact six-file
transfer, new integration records/status doc/config and narrow current-status pointers
in AGENTS/README/roadmap. It does NOT cover changes to accepted implementation/tests,
old evidence, existing scientific configurations or native extension/controller.
New substantive compatibility/code work requires a separately scoped native assignment.

Pi's future main review is independent, not reopening or replacing native task
`3606687c-beba-4d3f-bd24-03ae5238da37`. Its ESCALATE/failed original verification remain
unchanged. Preserve original report text/order; fulfill assigned Pi duties with new main
facts, never relabel them outside scope. No unresolved assigned gate may receive ACCEPT.

Main-integration acceptance would be **task_only_CPU_reference**, not production/GPU/O
readiness. O-OFFLINE, production initialization/physical source collection, GPU-READY,
Musical_Instruments -> Toys_and_Games -> Electronics profiling, comparative/final-test
execution and deployment remain separate. No stage, commit, push, release or rollback.

**Next decision requested:** approve this bounded Pi-only main-integration phase and
its fresh verification infrastructure/budgets. Until then, no execution or transfer.
