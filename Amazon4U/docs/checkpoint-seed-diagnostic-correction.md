# Oversized-seed diagnostic: explicitly authorized correction

> **Document status: historical** (labelled 2026-10-30). The text below is unchanged and kept as evidence; it is not current guidance. Current: [`checkpoint-storage.md`](checkpoint-storage.md) and [`checkpoint-identity-v2-plan.md`](checkpoint-identity-v2-plan.md). See the [docs index](README.md).

## Authorization and prospective scope

Status: user-authorized, not implemented or accepted. The user expressly approved:

> Yes, I authorize a new narrowly scoped correction task, preserving its ESCALATE/history, with independent review and the original full-suite benchmark

Preserve task `1df92bbc-9a7a-4c17-b199-6f1794b7b84b`, its revision 2/max 2 budget, locked artifact/specification/report, and all historical decisions. Latest same-task review-only decision is ESCALATE (`agy-evidence-8866c2a9-99a3-4e25-b530-df6f45cb61f3`), despite 248 passing tests. The four original reported limitations are independently verified scope boundaries, not this new correctness blocker. Earlier review missed the offending diagnostic; do not erase that history.

The assigned fix is the existing `worker_derivation.base_seed` versus `determinism.seed` mismatch diagnostic: raw decimal formatting can raise native `ValueError` before constructing `CheckpointValidationError` for an unsupported oversized integer. Use the existing safe diagnostic representation, not a new integer validity cap, broad exception wrapper, schema change or interpreter-limit modification. Add otherwise-valid positive-worker regressions covering BOTH mismatch directions through the public fingerprint/builder/from_dict paths and both actual/expected validation roles, asserting the intended domain family AND base-seed/seed consistency diagnostic. Keep all 248 existing tests and unchanged valid literal hashes. Native-supported exact integer roundtrips and actual serialization-error translation remain required.

Set up a fresh clean isolated repository at `Amazon4U/.worktrees/checkpoint-seed-diagnostic-correction-review` from the same accepted HEAD `fd15dc3b5fe665f45d8787ba779b9e9541690bde`. This administrative clone neither commits nor changes the source repository. Freeze copies of the predecessor's three exact candidate files, original specification/report, current static finding and recorded review as protected references inside the new Amazon4U project. Worker copies those files into the same three allowed implementation paths, then makes only the focused code/test/documentation correction. Original rejected reference directories remain protected. No original clone, main implementation, historical record, Git metadata or sibling implementation changes are authorized.

Declare an initial Worker plus at most TWO consolidated corrective revisions prospectively. This is new explicit user authorization, not a reset/reopening of the old exhausted task and not another checkpoint deliverable. Exactly three checkpoint deliverables remain; payload/state validation and secure exclusive IO/validation-only integration are not assigned here.

## Verification and boundaries

Use the EXACT original executable, arguments and script from the preserved specification, including its existing absolute `fixture-scratch` literal; no command amendment. Verify that scratch is initially empty. Fresh CLI runtime: `data/reports/checkpoint-seed-diagnostic-correction-setup/worker-runtime`. The existing empty scratch container is declared explicitly; test-created temporary contents must be fresh and cleaned, never overwrite pre-existing artifacts. Keep source/Git protected during tests. Record a clean 204-test clone baseline, Worker executions, failures/repeats and independent Pi benchmark in the setup report directory.

The sole permitted candidate/test execution is that synchronous full suite, 120-second ceiling. No subset tests, smoke imports, probes, compileall, candidate-derived oracle, detached execution or interpreter conversion-limit changes. Static AST/literal/hash review is permitted. New tests use bounded standard-library in-memory metadata only; no new tensors, optimizer steps, resource/worker launches, real data/source acquisition, training, profiling, CUDA/GPU/Kaggle, held-out evaluation, subagents, payload IO or live restoration. No staging/commits/pushes. Preserve original source-provenance 2MiB contract, fixture bounds, original strict schemas, UTF8 serialization, valid hashes, trusted-expectation and caller-evidence boundaries.

Pi must inspect diff-first but not diff-only; read complete changed functions and relevant callers/dependencies/tests/docs; verify every original criterion and the focused correction independently; use fresh approved benchmark and preservation inspection; then record ACCEPT or ESCALATE. Known limitations require exact ordered independent scope assessments. Task-only acceptance does not authorize transfer to main, later deliverables, training or deployment. No deployment policy: deployment remains NOT_AUTHORIZED.

## Recorded independent result

**ACCEPT**: new task `8a86cfbb-437b-4873-bc45-1e44da1d4b04`, revision 0/max 2; Worker `97d5f81e-b128-48fa-b443-63af57f7ecc5`. No corrective revision needed. Decision `agy-evidence-5a2fc59d-465d-4fa3-b53b-6b81628a5236`; acceptance_scope **task_only**, deployment_decision **NOT_AUTHORIZED**.

- Sole source delta: both values in the active seed-mismatch diagnostic use existing `_safe_repr`, preserving scalar validity rules and successful hashing. Test addition covers 2 directions x5public paths/validator roles, requiring the intended domain family and consistency diagnostic. One precise documentation paragraph added. No schema, architecture or scientific-default change.
- Clean clone baseline204OK11.833s/16071ms; actual Worker log249OK13.538s; Pi exact original benchmark249OK12.915s/17331ms, exit 0/completed/untruncated. Full stdout/stderr and original specification independently checksum-verified/materialized. Benchmark `agy-evidence-1733ff6d-dd69-4043-8378-c50843ef9fe8`. No failed/repeated suite executions.
- Pi read complete actual source, documentation, changed test and all relevant helper/caller/fixture functions; computed independent predecessor diffs because the 3 candidate files are untracked. All 44 predecessor contract methods are AST-identical; 204 baseline tests retained. Independently extracted literal settings/composite preimages and SHA unchanged. All 7 declared criteria verified and all 4 exact ordered Worker limitations independently assessed against original scope quotations; no assigned requirement waived.
- Fresh inspection `agy-evidence-4f9bd858-1127-42d1-9807-bb830ec78517`:3 allowed files, unauthorized[], Git unchanged, 149 combined protected/sentinel files 86954805 bytes complete. Own stable bounded streamed SHA comparison also matches 149 mirrored files: 19 protected ignored references plus 130 outside sentinels, 173909610 total bytes read. Benchmark source/Git side effects empty; scratch empty. Captured actions are navigation, not complete sandbox/action-audit proof.
- Old task full record remains SHA`73666d88694fc18768ee4a1f05fff55a31bb72d3eaf1ee6a6053f04597ec9384`, still ESCALATE at 2/2. Original 3 candidate hashes and old HEAD/index/status unchanged. Old reviews/reports/specifications and all rejected drafts remain preserved. New acceptance does not retrospectively accept the old task.
- Administrative evidence materialization initially used a nonexistent section prefix and confused compact root JSON hash versus pretty section hash; corrected checks pass. Independent preservation initially compared 19 ignored references to the 149 combined reference/sentinel count, then correctly streamed all 130 sentinels too. These retained review bookkeeping errors were NOT candidate executions, test failures or implementation changes.

Selected source/test/doc SHA256, respectively:

- `6c91bab8229be89453e9b485f3f8df758bfa91e2611296b68c61c5cbe5bb5b2c`
- `72c874a40f8686e5ab1a914cb9427ec0f9470c127221960195cf8d465532c468`
- `c84d28069e5877154534c32e2f67ca40d36544c0bf3027ab6f4021d57dce0601`

Evidence: `data/reports/checkpoint-seed-diagnostic-correction-setup/`. This accepts the explicitly scoped correction artifact in isolation, not main integration/full milestone completion. No main source transfer, subsequent deliverable, training/profiling/GPU/Kaggle/held-out execution, deployment, staging, commit or push performed or authorized.
