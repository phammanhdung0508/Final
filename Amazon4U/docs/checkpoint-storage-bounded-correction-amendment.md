# D3 bounded correction amendment v1

> **Document status: historical** (labelled 2026-10-30). The text below is unchanged and kept as evidence; it is not current guidance. Current: [`checkpoint-storage.md`](checkpoint-storage.md) and [`checkpoint-identity-v2-plan.md`](checkpoint-identity-v2-plan.md). See the [docs index](README.md).

Status: **user-approved**, following the final D3 ESCALATE. Same substantive D3 deliverable and original IO1-IO8; no task replacement, budget reset, controller or race-condition research project.

Exact authority: `data/reports/checkpoint-storage-implementation/bounded-correction-amendment-v1/authority.txt`. Operative plan and Pi-verified baseline hashes are in that directory.

## Bounds and preservation

- Preserve both prior Worker responses, the entire ESCALATE history, original 120s results and approved 240s amendment. Two responses are already consumed.
- Authorize **one additional text-only Worker response**, 30 minutes/one generation/no retries, with **no further revision**. Total ceiling is three responses, not a fresh budget.
- Keep the initial candidate unchanged at `.worktrees/checkpoint-storage-implementation/Amazon4U`. A byte-identical isolated copy is the new baseline at `.worktrees/checkpoint-storage-bounded-correction-v1/Amazon4U`. Pi verified the three full baseline hashes before the implementation request; all 355 inherited bytes match the accepted dependencies. This is not a claim of a green D3 baseline or another baseline execution.
- The earlier unapplied revision is reference evidence only. Its malformed source hash is not silently repaired or treated as a valid old binding. The new Worker patch must bind to the exact independently verified baseline in `baseline-hashes.json`.
- Preserve verified codec/preflight, independent D1/D2 expectations/ownership, working model roundtrips and meaningful tests. Reuse necessary targeted prior corrections; do not rewrite D3 from scratch. Only the three original product paths may change in the new candidate.

## Required result and verification

The Worker must supply a concrete IO2 mechanism, its actual guarantees and evidence, or identify precisely which original clause cannot be met. No silent weakening or invented universal controller/sandbox requirement. Pi reviews the original IO1-IO8, particularly IO2/IO3/IO5/IO6/IO7, against complete source, native dependencies, callers, fixtures and actual results. Worker scope labels alone prove nothing.

Only **one full discovery** is permitted after complete semantic/safety review. Same interpreter and unchanged discovery/result/no-skip body, with only the isolated cwd and declared scratch path relocated as pinned in the amendment plan. The approved 240s ceiling and all existing physical/CPU/storage fixture bounds remain unchanged. Conservatively retain the prior five full-suite-associated runs; this run, if authorized by review, is sixth, not a reset. No subset, smoke/native probe, unsafe filesystem experiment, thread/environment change, profiling or controller work.

If IO2 is unresolved, the patch binding is invalid, mandatory review is unsafe/incomplete, or the sole full regression fails, record the specific blocker and stop **ESCALATE**. No iterative follow-up, Pi production/hash fix, additional request or repeated test run.

Any acceptance is **task_only**, never main transfer or research execution. Deployment **NOT_AUTHORIZED**; no training/profiling, held-out evaluation, commit/push/release/rollback.

## Execution outcome, incomplete completion, no patch

The one additional request was submitted with Pi-verified exact baseline hashes and
the frozen original IO1-IO8. The observed request hash/context, absent tools and
`tool_choice:none` were independently checked. HTTP 200 was recorded, but the SDK
finished with `stop_reason:error`, `INCOMPLETE_OR_BLOCKED`, and **0 response bytes**
after 371.113s. No implementation patch or technical feasibility report was returned.
The credential-safe client retained only a broad error category, not the underlying
error text; its precise cause is therefore unknown. HTTP 200 is not successful completion.

Independent snapshots confirm the original candidate, new baseline copy, all prior
reports/ESCALATE history, accepted dependencies, Git and sibling sentinels unchanged.
No patch was applied and no new test was run. The full-suite prerequisite was absent;
executing the unchanged known-failing candidate would not verify a correction.

**ESCALATE, acceptance_scope task_only, task_accepted false; deployment_decision
NOT_AUTHORIZED.** Decision: `data/reports/checkpoint-storage-implementation/bounded-correction-amendment-v1/review.json`.
Prior two requests remain consumed; this additional request is also used, with zero
usable technical responses in this amendment. No retry/follow-up or budget reset.
IO2 remains the earlier unresolved assigned gap. This request failure is **not**
evidence that IO2 is infeasible, nor a new Worker security finding. No controller,
authentication investigation, unsafe filesystem experiment or repetitive fix loop.
