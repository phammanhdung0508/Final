# Implementation and execution agreement

> **Document status: current** (labelled 2026-10-30). Still in use. See the [docs index](README.md).

## Current authority

The user approved removing mandatory Pi-agy delegation from Amazon4U. The
[current implementation policy](worker-delegation-policy.md) and
`../configs/worker-delegation-policy.json` govern this directory and
`multiautoresearch`.

The default is one coding agent with end-to-end responsibility for diagnosis,
implementation, related tests, and local verification. Pi may implement directly.
Mandatory agy handoffs, a planner/Worker split, and the prospective `2 + 2 + 2`
recovery process are retired. Delegation and second-model review are optional,
subject to authorization and any original independent-review requirement.

This approval changes work allocation, not scientific scope or execution authority.
The previous agreement is preserved in
`../data/reports/mandatory-delegation-retirement-v1/before/delegation-and-execution.md`.
Historical plans, task reports, decisions, counters, and evidence remain unchanged.
Earlier role assignments and stage snapshots are not current launch permissions.

## Direct implementation

1. Identify the authorized deliverable, original requirements, protected artifacts,
   and applicable verification limits.
2. Keep one consolidated list of unresolved requirements.
3. Trace defects to their cause and fix related code and tests together.
4. Review the actual changed code, relevant callers, dependencies, and tests.
5. Run the applicable authorized checks and read their complete results.
6. Report changes, actual verification, unresolved requirements, acceptance scope,
   and the separate deployment decision.

An existing unmet criterion remains unmet until verified. A passing regression
alone does not prove every requirement. Preserve required independent review and
label self-review honestly. Direct work does not require a delegation task or a
native Worker acceptance receipt.

Do not create a new corrective task merely to transfer the same unresolved work
between agents. This does not permit reopening terminal tasks, evading exhausted
budgets, changing frozen criteria, or continuing a stopped candidate without the
required authorization.

## Optional delegated work

When delegation is useful and authorized, define one coherent assignment with
explicit paths, requirements, commands, outputs, budgets, and review gates.
Consolidate findings before requesting a correction. A Worker must not expand its
scope, install undeclared dependencies, or launch other workloads without approval.

Pi independently inspects actual changed files, relevant dependencies and tests,
and complete results. Diff-first is not diff-only. The delegation extension's
original inspection, benchmark, limitation, revision, history, and deployment gates
remain mandatory for tasks submitted through it. Worker claims do not establish
correctness, scope, or acceptance. Incomplete mandatory evaluation blocks acceptance.

SDK generation is not native agy delegation. Every SDK request still needs explicit
user approval under the [implementation policy](worker-delegation-policy.md).
Optional delegation creates no new call budget or automatic fallback permission.

## Recovery and authorization

Within existing authority, handle noncritical setup and verification issues
without repeated approval questions. Preserve prior evidence, record the cause and
remaining requirements, and verify each correction. This discretion does not
expand paths, resource ceilings, test allocations, or research permissions.

Stop at exhausted budgets, explicit task holds, critical safety issues, or missing
execution authority. Explain the actual boundary and the decision needed. The
retired delegation loop is not a reason to require new administrative tasks, but
its historical failures and consumed allocations remain recorded.

Changes to scientific semantics, leakage rules, test use, data integrity, security,
project scope, or material cost limits still require the applicable approval.
Neither direct implementation nor optional delegation grants those permissions.

## Experiment and deployment boundaries

The intended research goal remains implementation, regression verification, and
bounded Musical_Instruments profiling before the other approved categories.
Profiling still requires its bounded plan, prerequisites, and execution approval.
No remote job, GPU run, real-data training, credential lookup, or held-out evaluation
is authorized by this workflow change.

Reuse `multiautoresearch` orchestration where appropriate, not its inherited LM or
Movie4U methodology. BPR models trained from scratch are not fine-tuning. Legacy
agent prompts, promotion commands, and autonomous workflows are reference only for
Amazon4U. They do not authorize agent fan-out or execution.

Task acceptance never implies deployment approval. Preserve predeclared held-out
and deployment gates. Do not retune after held-out exposure. Deployment remains
`NOT_AUTHORIZED` without the applicable policy and approval.

No agent stages, commits, pushes, releases, deletes preserved evidence, or changes
Git history without explicit user authorization. Consult
[protocol-lifecycle.md](protocol-lifecycle.md) for scientific lifecycle gates and
[implementation-roadmap.md](implementation-roadmap.md) for milestone evidence.
