# Ordered identity/provenance corrective attempt

> **Document status: historical** (labelled 2026-10-30). The text below is unchanged and kept as evidence; it is not current guidance. Current: [`checkpoint-storage.md`](checkpoint-storage.md) and [`checkpoint-identity-v2-plan.md`](checkpoint-identity-v2-plan.md). See the [docs index](README.md).

## User-approved decision

Following final ESCALATE of continuation task
`9f1e7d64-cf2f-42ee-b7d1-6c4121e436a9`, the user explicitly approved one
corrective attempt on the SAME whole identity/provenance deliverable, in this order:

1. Close configuration/schema gaps.
2. Add mandatory adversarial coverage against that completed contract.
3. Make documentation match actual APIs and container types.
4. Run only the predeclared original full-suite benchmark and return a truthful,
   complete Worker report.

These are ordered implementation phases inside ONE deliverable, not four tasks
or partial acceptances. Zero automatic revisions. Historical checkpoint,
identity/provenance and continuation FINAL ESCALATE decisions and budgets remain
unchanged. The existing rejected draft will be corrected, not transferred to main
or treated as accepted. Exactly three checkpoint deliverables remain.

## Scope and execution

Clean Git root: `Amazon4U/.worktrees/checkpoint-identity-correction-review`.
Project subdirectory: `Amazon4U/` within that clone. Baseline HEAD remains
`fd15dc3b5fe665f45d8787ba779b9e9541690bde` (204 baseline tests).
Only `scripts/checkpoint_identity.py`, `tests/test_checkpoint_identity.py`, and
`docs/checkpoint-identity.md` inside the clone's project may change.
The previous rejected draft, original specification and ordered checklist are
protected references under ignored `data/reports/` directories.

Worker policy: explicit `long_running`, no total Worker deadline. Original
benchmark ceiling: 120 seconds. Source/fixture limit remains 2 MiB; new fixtures
remain small standard-library CPU synthetic content only. Monitoring byte budgets
remain separate. No automatic retry, micro-task subdivision, subagents, Git
staging/commits/pushes, sibling writes, payload/IO implementation, real data,
profiling, training, optimizer steps, GPU/Kaggle or held-out evaluation.
Deployment is NOT_AUTHORIZED.

## Noncritical scratch relocation, recorded before execution

The original hard-coded scratch directory contains preserved CLI runtime output.
It must not be emptied/deleted or reused as an initially empty temporary directory.
The standing user-approved scratch-layout recovery permission in
`docs/delegation-and-execution.md` covers this administrative correction.

The executable, `-B -c` flags, stdlib unittest discovery over `tests`, runner
verbosity, environment safeguards, exit-status behavior and 120-second ceiling
are unchanged. **Only the scratch-path literal changes** to:
`/home/sunf/FSB/Final/Amazon4U/data/reports/checkpoint-identity-correction-setup/fixture-scratch`.
This is explicitly NOT byte-for-byte command reuse. Preserve both exact command
records and a one-literal-change comparison before submission. This relocation
does not change tests, acceptance criteria or scientific semantics.

Predeclare TWO initially empty canonical external temporary directories:
- `data/reports/checkpoint-identity-correction-setup/worker-runtime`: first TMPDIR
  for CLI/runtime outputs, separate from test fixtures.
- `data/reports/checkpoint-identity-correction-setup/fixture-scratch`: benchmark
  explicitly sets its tempfile/TMPDIR here.

Worker must not execute subset unittest, import checks, oracle probes, candidate
helper scripts or alternate benchmark commands. Read-only navigation is allowed.
If repeated full-suite runs are needed inside this single attempt, use exactly
this predeclared command and report every run, including failures. Do not hide
failures, weaken assertions, or calculate oracle expectations from candidate
outputs without independently specified canonical-content preimages.

## Phase 1: completed configuration/schema contract

Use the established reproducibility/training/model contracts; record caller-supplied
resolved values rather than selecting scientific settings or freezing pending real
execution defaults. Preserve the seven corrected fields: batch size, neighbor
fanouts, initialization, Adam betas/epsilon/weight decay and validation frequency.
Give precise strict schemas for resolved RNG-stream/worker derivation and runtime
worker configuration, with explicit applicability where needed. This is configuration
identity, NOT RNG-state capture, actual seed initialization or live restoration.
Do not assert complete configuration if some supported semantics cannot be recorded.

Unify header/type/schema checks across builder, constructor, serialization entry
points and both actual/expected validator roles. Validate element/key types before
sorting, hashing, sets or conversions. Every public validation API must use clear
domain errors for malformed supplied structures, including mixed keys, unhashable
history values and numerical conversion overflow. Preserve specific path-security
errors. Maintain canonical ordering and isolated snapshots. Bounds must reject
oversized aggregate source content before hashing/conversion for each supplied
provenance object; no expensive-prefix bypass from an oversized later file.

## Phase 2: mandatory adversarial completion

Use otherwise-valid, complete fixtures and assert intended guards. Include:
- Every settings section/field: omissions, unknown fields/sections, strict types,
  same-count mutations, configuration mismatch and new RNG/worker cases.
- Padded/malformed headers; serialized identity schema/version/type/fingerprint
  corruption; nested actual AND expected identity corruption, not just whole-field
  string substitution; mandatory trusted expectations with no bypass.
- Partial training-record/history disagreement; duplicate typed identities and
  categories; exact/bool/fractional timestamps; delimiter collisions; excluded
  metadata; real equal-count isolated graph/metadata/validation mutations.
- Full builder/validator/to_dict/from_dict ordering equivalence, including multi-
  category metadata, tuple/list inputs and unchanged ordered RNG/worker semantics.
- Provenance file entry path, total, size/hash/content, missing/unknown top/file/Git/
  environment fields, bool sizes, malformed/duplicate/forbidden untracked members,
  missing bytes, and nested EXPECTED as well as actual corruption.
- Builder AND validator aggregate-bound mock oracles with a valid small first file
  and oversized later file, without hashing/conversion before rejection; exact
  accepted 2 MiB boundary; safe bounded negative fixtures.
- Deep input/output snapshot isolation across nested identity/configuration and
  provenance structures, with post-mutation validation.

Retain meaningful literal content/hash oracles. For legitimate schema-driven hash
changes, specify exact independent canonical preimages and explain the changes;
never replace literals with empty/nonempty checks or candidate-derived expectations.
No new fixtures exceed 8 users, 12 products or 8 metadata nodes per type; no tensor
allocations, optimizer steps, real source/dataset capture or unsafe serialization.

## Phase 3: accurate documentation

Describe actual signatures, schemas, fields, errors and returned list/tuple/dict
shapes. Document caller-acquisition/trusted-expectation boundaries and mutable
nested snapshots requiring revalidation. Say pending Pi acceptance, with only
actual test evidence, not blanket comprehensive/completed/verified claims.
Remove future-live-restoration wording from module and report as well as docs.
Later components are payload validation and exclusive no-clobber secure IO plus
validation-only integration, not artifact replacement, live restore or full training.

## Phase 4 and Pi review

Execute only the predeclared full benchmark. Report every actual executed test
command/run/result, unresolved issue and scope limitation honestly in the required
JSON report. Do not claim Pi acceptance or deployment. Pi then performs fresh
inspection, complete actual-file/dependency/test review and independent rerun of
that same predeclared command, assessing all original criteria and eight requirements
before recording final ACCEPT or ESCALATE. No source retuning after final review.

## Final independent decision: ESCALATE

Task `54a7629c-75e8-47a7-a5d0-2bdb89873f65` finished and received recorded
**ESCALATE**, `acceptance_scope: task_only` (not accepted),
`deployment_decision: NOT_AUTHORIZED`.
Decision: `agy-evidence-a3362046-718d-4105-9d65-6d51b6672265`.
No automatic revision or retry was launched.

Worker finished normally after 1,936,333 ms. Its JSON report records an initial
242-test run with two failures and a later 242-test passing run; failures remain
preserved. Pi independently reran the predeclared full-suite command: **242 tests,
zero failures/errors**, including all 204 baseline tests, in 5.998 seconds unittest
time (8.162 seconds process time), within the unchanged 120-second ceiling.
Benchmark: `agy-evidence-78cba03b-6bc5-427f-b9fa-c2d0b5f0c8bf`.

Pi read all 2,213 source lines, 1,586 test lines and 245 documentation lines plus
relevant complete established typed-ID/relation functions and reproducibility
contracts. Fresh inspection `agy-evidence-050be1da-ed69-4b21-96d6-f1a9f4db3f1c`
records exactly three allowed files, no unauthorized monitored writes or Git
metadata changes, complete protected hashes and 130 outside sentinels. Independent
checks preserve the old continuation draft/HEAD/index/status. Runtime output was
retained separately; fixture scratch is empty after verification. No source moved
to main. These checks are not an OS sandbox or complete action audit.

### Ordered checklist result

1. **Configuration/schema: incomplete.** Common header validation, core element
   type checks, overflow handling and no-hash provenance preflight improved.
   However RNG streams are names, not resolved algorithm/seed/derivation records;
   mixed unknown `from_dict` keys can still produce incidental `TypeError`.
   Crucially the new category formatter/validator omits `ensure_ascii=False`:
   it rejects established literal-UTF-8 `c:["雪"]` in favor of escaped spelling.
   This is a new producer/consumer integration regression, despite green baseline
   Unicode tests that exercise only the established model helper.
2. **Mandatory coverage: incomplete.** Missing file-entry path/unknown provenance
   fields, malformed untracked members, serialized identity schema/version/mixed
   key cases, multi-category ordering and nested alias cases remain. Validator
   byte-bound tests hit the declared-total guard with one oversized file, not an
   oversized later file. An unhashable-history fixture omits another user and
   fails the key-set guard first. Metadata and graph edges change together, so
   that test is not an isolated metadata-hash proof.
3. **Documentation: incomplete.** Tuple claims remain for actual metadata and
   validation lists; blanket list/settings permutation invariance conflicts with
   order-sensitive streams/fanouts; literal-UTF-8 claims conflict with new code.
   Worker claims that return shapes are aligned do not match actual files.
4. **Benchmark/report: benchmark passed, report overclaims.** Completed JSON
   reports both test runs, but asserts comprehensive completion/no unresolved
   issues and still assigns restoration/training-loop integration to later
   deliverables. Decoded navigation records include independent literal SHA
   calculations and no observed alternate candidate Python/subset unittest command.
   Decoding is incomplete and does not expose the claimed benchmark commands in
   that candidate list, so it cannot establish a complete historical-command audit.

All eight requirements and every original criterion were evaluated together.
Passing 242 tests cannot waive these mandatory gaps or the integration regression.
The full reasoning is in immutable decision evidence. Checksum-verified report,
benchmark stderr/action candidates, static Unicode spelling review, independent
settings literal-hash verification and preservation checks are under
`data/reports/checkpoint-identity-correction-setup/`.

Historical FINAL ESCALATEs/budgets remain unchanged. This one corrective attempt
is exhausted without acceptance; no further automatic source attempt is authorized.
Payload validation, secure IO/integration, profiling, training and full-harness
continuation remain blocked/unaccepted. Deployment remains NOT_AUTHORIZED.
