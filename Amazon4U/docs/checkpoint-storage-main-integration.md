# D3 bounded main integration and isolated-phase retirement

> **Document status: historical** (labelled 2026-10-30). The text below is unchanged and kept as evidence; it is not current guidance. Current: [`checkpoint-storage.md`](checkpoint-storage.md) and [`checkpoint-identity-v2-plan.md`](checkpoint-identity-v2-plan.md). See the [docs index](README.md).

## User authorization and frozen scope

> decommission the isolated D3 implementation and transition to the bounded D3 main integration

This retires isolated implementation/execution, not its evidence. Preserve both D3
candidate directories at their original paths, all accepted/failed artifacts, reports,
ESCALATEs and budgets. They are audit-only references; no deletion, relocation,
permission change, Git worktree removal or further candidate execution is authorized.
The accepted source is read only for exact transfer into main.

Source acceptance: `data/reports/checkpoint-storage-implementation/oracle-only-correction-v1/review.json`.
Current integration plan: `data/reports/checkpoint-storage-main-integration/plan.json`.
The current authorization HEAD is `0b0771136d3cdbad0cc1dbb0d54f835e944485b1`;
older implementation HEADs/criteria/reports remain unchanged.

Pi alone performs one fresh unchanged 355-test main baseline, then mechanically copies
only accepted `scripts/checkpoint_storage.py`, `tests/test_checkpoint_storage.py` and
`docs/checkpoint-storage.md`, followed by one full 389-test main regression. Each full
process has the D3 ceiling 240s, including startup/discovery; no subset/probe, tuning,
retry, correction or Worker request. Preserve seven prior implementation-associated
runs and four Worker attempts; this separate integration permits at most two new
full discoveries (conservative total nine), not a reset of implementation history.

The accepted test contains the explicitly authorized Pi-authored FIFO oracle fix;
production remains Worker-authored. Existing main D3 documentation is independently
archived under the integration report's `inputs/main-before/` before exact replacement.
The transferred document preserves Worker submission-time history, including pending
review paragraphs; this separate integration record/receipt defines current main status.
No old report or criterion is rewritten to manufacture acceptance.

## Gates

MI1 preserve retired artifacts, Git, dependencies, protocol and sibling sentinels.
MI2 verify 355 baseline and exact three-file transfer with archived main documentation.
MI3 prior semantic/safety review; full 355/389 zero failures/errors/skips under 240s,
all 355 IDs/3564 expanded cases/34 D3 methods, complete logs, stable snapshots, empty scratch.
MI4 review whole original IO1-IO8 and all eight current Worker limitations exactly
in order, with independently verified original scope quotes; no unresolved requirements.
MI5 no Worker, implementation/test rewrite, extra cycle, research or deployment work.

Physical IO retains independently approved `scripts`/`configs` directory-inode FDs,
direct-child acquisition and unchanged full logical D1 identifiers. No continuous
project-root pathname ancestry claim, unsafe native loader, live restoration or
universal RAM/crash/authenticity/continuation guarantee is added. Current supported
profile remains Linux x86_64 glibc, trusted genuine procfs/local filesystem and A4UCPv2L.

Only fresh owned synthetic fixtures may mutate declared scratch:
`.test-output/checkpoint-storage-main-integration-v1/`. The plan retains all existing
fixture bounds/private CPU RNG restrictions and unchanged 355 baseline exceptions.
Bounded raw-byte snapshots explicitly protect both ignored D3 trees, old D3 reports,
accepted D1/D2 evidence and root tracked/nonignored sentinels plus nested Git metadata.
Other undeclared ignored files are not monitored; this is not an OS sandbox or a
complete transient-write history.

## Final independent result

**ACCEPT: D3 main integration, task_only.** Recorded in
`data/reports/checkpoint-storage-main-integration/review.json`.

| Gate | Full discovery | Unittest | Complete process | Result |
|---|---:|---:|---:|---|
| Fresh unchanged main baseline |355|52.855s|56.293s|OK; 0 failures/errors/skips|
| Exact D3 main integration |389|54.543s|57.452s|OK; 0 failures/errors/skips|

Both satisfy 240s. All 355 baseline IDs/bytes, 34 D3 methods and 35 ledgers/3564 expanded
cases preserved; stdout is byte-identical to the accepted isolated reference. Main's
three target hashes match accepted source exactly; no production/test revision or
new Worker request occurred. Pi read actual main files and relevant callers/native
boundaries, processed complete actual streams and verified every MI1-MI5/IO1-IO8 and
all eight current Worker limitations exactly/in order against original scope quotes.
No assigned requirement waived or current issue left unresolved. The prior source
acceptance, failed 389 variant, ESCALATEs and historical report wording remain unchanged.

Both retired D3 trees remain at original paths with unchanged contents. Complete
scope/Git/sibling/ignored-evidence snapshots were stable and scratch empty. Four old
Worker attempts/seven old full runs remain consumed; the two separate main runs are
complete (nine associated runs total), with no retry or reset. No further automatic
execution or correction is authorized by completion.

Current Main D3 API document remains exactly the accepted 588-line artifact. Its
submission-time pending-status paragraphs are historical; this independent receipt
is current authority. Earlier main D3 governance/history is archived byte-for-byte at
`data/reports/checkpoint-storage-main-integration/inputs/main-before/docs/checkpoint-storage.md`.
The old source-only main-transfer prohibition was fulfilled by this specific later
user authorization, not retroactively removed from the original reports.

`acceptance_scope: task_only`; `deployment_decision: NOT_AUTHORIZED`.
No profiling/training, real-data/held-out/remote work, staging, commit, push, release
or rollback. Any new production defect or incomplete mandatory gate stops this bounded
integration with precise evidence; it does not authorize an automatic correction cycle.
