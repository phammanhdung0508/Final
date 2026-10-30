# D2 main integration, separately authorized

> **Document status: historical** (labelled 2026-10-30). The text below is unchanged and kept as evidence; it is not current guidance. Current: [`checkpoint-storage.md`](checkpoint-storage.md) and [`checkpoint-identity-v2-plan.md`](checkpoint-identity-v2-plan.md). See the [docs index](README.md).

The user explicitly requested **"please proceed with D2 main integration"** after
whole-D2 task-only acceptance. This authorizes Pi's mechanical byte-identical transfer
of the accepted source, tests and documentation, a fresh main baseline and full
integration regression, and scoped status/evidence updates. No implementation rewrite,
Worker call, main commit/push, D3, profiling, training or deployment is authorized.

Prospective exact criteria, hashes, command/cwd/scratch and limits are pinned in
`data/reports/checkpoint-payload-main-integration/plan.json`. Source authority remains
`data/reports/checkpoint-payload-a04-d01-correction/review.json`; it and the complete
ignored accepted source/evidence are explicitly monitored despite `.worktrees/` and
report ignore rules. Main HEAD at authorization is
`47175c47ddca4410fdb33c5cebc6989c47296975`, not a historical dependency HEAD.

## Scope and gates

- Copy only `scripts/checkpoint_payload.py`, `tests/test_checkpoint_payload.py` and
  `docs/checkpoint-payload.md` at their exact accepted SHA 256s. Preserve the prior
  main document byte-for-byte in report inputs; source/test destinations are absent.
- Compare existing script/test dependencies to the accepted source; preserve all 249
  baseline tests and accepted D1/model/protocol bytes. Read/screen inherited fixtures
  before execution. The unchanged accepted baseline's synthetic differentiability
  and import-order subprocess tests remain its explicit exception; no new such work.
- Run one exact full main baseline and one exact full integration discovery, each
  at the unchanged 120-second limit. No subsets, import probes, compileall, source
  fixes, timeout extensions or automatic retries. Expected counts 249 then 355;
  integration must preserve baseline IDs and reconcile 35 expanded ledgers/3564 cases.
- Declare only fresh `.test-output/checkpoint-payload-main-integration-v1/` temporary
  outputs; require empty before/after, disable bytecode, retain complete streams and
  every result. Capture stable bounded snapshots of root tracked/nonignored sentinels,
  nested Git metadata, and explicitly selected ignored source/evidence. This is not
  an OS sandbox or comprehensive transient-write/ignored/nested-content monitoring.
- Preserve historical decisions, reports, budgets and existing sibling changes. Stop
  and record ESCALATE if a mandatory gate fails; no automatic rollback or retuning.

Source-stage limitations remain historical boundaries, not exemptions from this new
assignment: main transfer and main integration verification are now explicitly required.
D2 still validates already-decoded quiescent CPU states, not safe decoding, live resume,
physical-origin/trajectory proof or a production memory/float 64-host profile.

Status at submission: **authorized, not yet integrated or accepted**.
Acceptance scope is **task_only** for main integration; deployment **NOT_AUTHORIZED**.

## Final independent integration decision

**ACCEPT, D2 main integration, task_only.**
Deployment decision: **NOT_AUTHORIZED**. Separate recorded decision:
[`review.json`](../data/reports/checkpoint-payload-main-integration/review.json).
The submission status above is preserved as historical, not current status.

- Main baseline: 249 tests, zero failures/errors/skips, 10.705s unittest/18.409s process.
- Main integration: 355 tests, zero failures/errors/skips,**54.139s unittest/56.643s
  process**, within the unchanged 120-second ceiling. One baseline and one integration
  full discovery; no failures, retries, source changes, subsets or extra executions.
- All 249 baseline test IDs/files are preserved. The 35 expanded ledgers contain
  **3564 declared/3564 successful cases**, zero unresolved. Integration stdout is
  byte-identical to the accepted isolated run. No performance improvement is inferred
  from timing variation.
- The exact accepted three files were transferred without modification. The prior
  main documentation is retained at
  `data/reports/checkpoint-payload-main-integration/inputs/main-before/docs/checkpoint-payload.md`,
  also represented in `documentation-transfer.diff`. Historical reports remain unchanged.
- Stable pre/post snapshots preserve tracked/nonignored sentinels, nested Git metadata,
  all explicitly selected ignored source/evidence, original main HEAD/index and unrelated
  changes. Scratch is empty. Bounded monitoring is not an exhaustive OS action audit.

Integrated artifact SHA 256s:

- `scripts/checkpoint_payload.py`: `6bc4d2f0456553982c94238a17d4af7cdcc7d5646ed6cb609a73aa9804863844`
- `tests/test_checkpoint_payload.py`: `41f704422ad639cbbd0552bb02569fa64417f2aadef9332c1d6357d587b6074b`
- `docs/checkpoint-payload.md`: `f8c5f2b03b6afb9e3e55fc524abb3980792d90283fdfd747840f3f3ba92080ba`

The original six source-report limitations remain verbatim historical statements.
The source-stage "main transfer not supplied" statement is **not** used to waive the
new assignment: main transfer and main verification are now completed separately.
Decoded-memory/CPU/quiescent validation, mutable owned results, trusted acquisition,
initialization archival, consistency-not-origin proof, and no production memory or
positive float 64-host certification remain the documented D2 boundaries. Safe decoding,
secure filesystem publication and serialization integration belong to unstarted D3.

No D3 implementation, profiling/training, held-out evaluation, deployment, commit,
push, release or rollback was performed. Further work needs its appropriate authority.

