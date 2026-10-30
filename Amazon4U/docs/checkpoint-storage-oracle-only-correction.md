# D3 Pi test-oracle-only correction and full regression

> **Document status: historical** (labelled 2026-10-30). The text below is unchanged and kept as evidence; it is not current guidance. Current: [`checkpoint-storage.md`](checkpoint-storage.md) and [`checkpoint-identity-v2-plan.md`](checkpoint-identity-v2-plan.md). See the [docs index](README.md).

User direction: "I recommend approving a test-oracle-only correction implemented by Pi, followed by a full regression; no additional Worker responses should be provided unless new production defects are discovered." This is recorded as the specific continuation requested after the failed 389-test run, not a reset or general implementation permission.

Exact authority/plan/baseline/diff: `data/reports/checkpoint-storage-implementation/oracle-only-correction-v1/`.

- **Pi authorship**, one method only: `CheckpointStorageTests.test_source_nonregular_leaves_refused_before_data_open` in the existing isolated candidate's `tests/test_checkpoint_storage.py`. Production source, candidate documentation, every other test method and all 355 accepted dependencies remain byte/AST identical as applicable. No Worker request or SDK change.
- For each logical source identifier, independently build singleton zero-byte expected provenance/request, prove an empty regular-file positive, then replace that sole target with a same-size FIFO. Readable/read tripwires now apply only to the target; assert the regular-file guard's security exception. Restore owned fixture bytes and recheck the original full-source control. This avoids both unrelated valid-file opens and accidental size-mismatch refusals. No production guard or assertion is weakened.
- Preserve the failed 389 run, all prior candidates/inputs/ESCALATEs, four used Worker request attempts and six conservative full-suite runs. Authorize **one additional full regression**, numbered seventh, not a new budget. Exact existing interpreter/full-discovery body/cwd/scratch/no-skip policy and 240s ceiling, all 355 plus every D3 test. No subset, smoke/native probe, unsafe filesystem experiment, thread/environment change or repeat.
- Pi reviews exact changed method, unchanged implementation/callers/native assumptions and complete selected execution/fixture paths before that run. Any new production defect or incomplete/failed/unsafe mandatory gate is reported precisely; no automatic new Worker, production fix or additional correction cycle.
- Full IO1-IO8 review remains mandatory before ACCEPT, including every current Worker limitation verbatim/in order with independently evidenced original scope quotes. Root-model approval, a test correction or a green footer alone is not acceptance.

Scope **task_only**, deployment **NOT_AUTHORIZED**. No main source/test transfer, training/profiling, held-out work, stage/commit/push/release/rollback.

## Final independent result, ACCEPT/task_only

Pi changed only the named method; the entire production module and candidate documentation,
all other test-method AST and all 355 accepted dependencies remain unchanged. The corrected
same-size regular/FIFO control passed for both prefixes without data-open/read tripwire
calls; the restored original full-source control also passed. No new Worker request.

The single authorized seventh full discovery completed **389 tests OK, 0 failures, 0 errors,
0 skips**, 53.292s unittest /55.890s process under 240s. All 355 baseline IDs/bytes and
35 ledgers/3564 expanded cases pass; stdout matches the accepted baseline exactly. Full raw
streams, stable scope/Git/ignored-evidence snapshots and empty scratch retained.

Pi independently reviewed every original IO1-IO8, unchanged full implementation/callers,
complete current tests/fixtures/native assumptions and the corrected oracle. All 8 current
Worker limitations are retained verbatim/in order and independently adjudicated with
exact original scope quotes; no assigned guarantee is waived. Both submission-time evidence
issues are closed for this authorized derivative, not by rewriting the Worker report or
retroactively accepting its failed 389-test variant. Earlier ESCALATEs/budgets remain intact.

Recorded **ACCEPT, acceptance_scope task_only**, selected isolated D3 artifact only:
`data/reports/checkpoint-storage-implementation/oracle-only-correction-v1/review.json`.
Production/API/limits are Worker-authored; the single oracle correction is explicitly
Pi-authored. Worker submission-status paragraphs in the unchanged candidate documentation
remain submission history; this independent receipt is the current acceptance authority.
Deployment **NOT_AUTHORIZED**. D3 main source/test transfer and its regression remain a
separate approval gate; profiling/training, held-out work and commit/push are not authorized.
