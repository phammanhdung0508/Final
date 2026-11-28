# Agent instructions for Amazon4U

Amazon4U compares KG-only and KG + GNN methods for **top-K Amazon product
recommendation**, with Popularity and LightGCN baselines under shared evaluation rules.
Scope: this directory and all descendants. The workspace root `AGENTS.md` also applies.
Amazon4U is independent of Movie4U. Do not copy MovieLens split rules, candidate rules or
ID assumptions here, and do not change sibling projects unless explicitly asked.

Agreed data scope: the **full downloaded splits** for Electronics, Toys_and_Games and
Musical_Instruments, each evaluated on its own (`configs/dataset-scope.json`). Work on
Musical_Instruments first. No interaction subsampling or evaluation-user sampling.
Fixtures are for correctness only.

Earlier status, phase history and the long-form rules this file used to hold are in
`docs/agents-history.md`. They grant no current authority.

## Current state and standing holds

Keep this section short and edit it in place. Record phase results in
`docs/implementation-roadmap.md`, the phase's own document and its
`data/reports/*/review.json`, not here.

- Protocol `amazon4u-protocol-v3.2.0` (frozen 2026-11-27). It retires the old KG-only and
  the v2.2.0 KG + GNN (`docs/retire-v2-amendment.md`). New runs never compare against
  them, rerun them or load the v2 scripts listed in `configs/retire-v2-amendment.json`.
  `tests/test_kg_ppr.py` `RetiredV2` enforces this. v3.1.0 added CatalogCoverage@5 and @20
  as report-only metrics (`docs/coverage-amendment.md`). Both build on v3.0.0, which
  brought the new KG-only and KG + GNN and a fixed graph
  (`docs/protocol-v3-amendment-proposal.md`, `configs/protocol-v3-plan.json`).
- The v2.2.0 Musical_Instruments test split was used up and is not reused. v3 runs on
  Musical_Instruments validation first. Electronics is tested only if the agreed gate
  passes. Lifecycle state: `IMPLEMENTATION_REGRESSION_VERIFICATION`
  (`docs/protocol-lifecycle.md`, `configs/protocol-lifecycle.json`).
- v3 plan progress. The round 8 graph is built and SHACL-checked
  (`docs/kg-v3-graph-build.md`). Step 3, the new KG-only, is done (`docs/kg-only-ppr.md`).
  It drops series and accessory links and scores validation NDCG@10 0.0326 (all ratings)
  and 0.0330 (ratings 4 or more). The v2.2.0 LightGCN validation runs are reused under v3.
  All six reproduce exactly on CPU (`docs/lightgcn-reuse-check.md`, mean NDCG@10 0.0313
  and 0.0317). KG-only minus LightGCN NDCG@10 is +0.0013 in both conditions, interval above
  zero (`docs/pre-step4-checks.md`). Step 4, KG + GNN training, is not approved.
- The main suite has 974 tests.
- These still need explicit approval: live Kaggle or GPU jobs, real-data training,
  profiling, comparative or final-test runs, held-out evaluation, new execution budgets,
  and any change to frozen science or criteria. A state or version change, graph build,
  audit or accepted milestone is not permission to train.
- Kaggle is the intended GPU backend, not a standing permission. The external
  `/home/sunf/my-project/kaggle-cli/` is a read-only reference.
- Deployment is `NOT_AUTHORIZED`. Do not stage, commit or push unless asked.
- Keep every historical report, failed attempt, consumed budget and terminal decision.
  Never reopen, reset or relabel a stopped task to continue it.

## How we work

**One agent owns the task.** The coding agent diagnoses, implements, tests and verifies.
Delegation and second-model review are optional, under their original gates.
Self-review is not independent review (`docs/worker-delegation-policy.md`).

**Fix minor issues without asking.** User-approved on 2026-10-24.

- Do without asking: in-scope setup and verification recoveries, small fixes inside an
  approved task, rerunning an approved check within its limits, and documentation
  corrections that do not change a decision.
- Ask first: new budgets or higher limits, protocol or acceptance changes, real-data,
  GPU, Kaggle, profiling or held-out work, deleting or rewriting evidence, new
  dependencies, cross-project or shared-root changes, and stage, commit, push or deploy.
- Record each autonomous fix in the relevant document or report.

**Use a worktree for code.** New or changed code and tests go in an isolated worktree,
not the main checkout (user correction, 2026-10-24). Docs and configs that only record
decisions may stay in main. Create one with `scripts/new_worktree.sh <name>`. A nested
`AGENTS.md` inside `.worktrees/` has no authority. Edit agent instructions only in the
main checkout. Archive finished worktrees with `scripts/archive_worktree.py`
(`docs/worktree-archive.md`).

**Record every decision.** Write agreed choices into the relevant `docs/` file and config
before running work they govern. Say what was decided, why, its scope and its status:
proposed, agreed, implemented or superseded. Keep user-approved decisions apart from
agent recommendations and open questions. When a decision changes, keep the old one's
context. Before finishing a task, check that new decisions and changes are documented,
and report open choices.

**Enforce corrections in code where possible.** When the user corrects a repeated
mistake, add a row here and enforce it at the highest level that works.

| Rule | Enforced by |
|---|---|
| Never edit byte-frozen documents (protocol baselines, checkpoint-payload prefix), including prose cleanup | `scripts/scan_unslop.py` refuses them; `tests/test_protocol_lifecycle.py` and `tests/test_checkpoint_payload.py` (V02) fail on any byte change |
| Implementation work happens in a worktree, not in main | This file only; no check can see where an agent writes before commit |
| A Kaggle run that stays `QUEUED` is given up after a queue limit, canceled on the website and repeated under a new run number; never wait out the booking (`docs/kaggle-stuck-queue.md`) | `queue_limit` in `amazon4u_profile.launch`; `tests/test_amazon4u_time_training.py` queue tests |
| New v3 runs never load the retired v2 scripts | `tests/test_kg_ppr.py` `RetiredV2` |

## Versions and frozen snapshots

- Protocol version, lifecycle state and execution revision are separate identifiers.
- Never edit frozen snapshots under `configs/protocols/`. Add amendments with approval,
  rationale, changed rules and held-out exposure. Freeze new versions with
  `scripts/protocol_snapshot.py`.
- Major bumps change split, scope, relevance, candidates or core comparisons. Minor bumps
  add or change methods. Patches only clarify.
- Run artifacts carry protocol and execution identifiers, hashes, authorization and full
  code, data and config provenance.

## Where the rules live

Read the relevant source before changing the pipeline. These hold the full rules.

- `README.md`: structure, dependencies and reproduction commands.
- `docs/evaluation-protocol.md` and `configs/evaluation-metrics.json`: metrics, ranking,
  reporting and the bootstrap.
- `docs/candidates-and-cold-start.md`: candidates, history filters and fallback.
- `docs/training-semantics.md` and `configs/training-semantics.json`: sampling, the
  Block 2 training recipe and endpoint regularization.
- `docs/learning-rate-tuning-amendment.md`: learning-rate tuning over 0.0005, 0.001
  and 0.002.
- `docs/reproducibility-and-uncertainty.md` and `configs/reproducibility.json`: seeds,
  provenance and resumption.
- `docs/models-and-baselines.md` and `configs/model-suite.json`: core models and claim
  limits.
- `configs/protocol-v3-plan.json`: the v3 KG-only (personalized PageRank) and KG + GNN
  (`no_matrices` design), each with a no-facts control.
- `docs/heterogeneous-encoder.md`: the encoder operator and target-edge masking.
- `docs/lightgcn-protocol.md`: core LightGCN Option B and its exception to masking.
- `docs/kg-schema.md`, `docs/kg-v3-graph-build.md` and `docs/kg-input-audit.md`: graph
  schema, the v3 graph and input findings.
- `docs/research-questions.md`: the research questions.

Keep documentation, configuration, code and tests consistent. Do not resolve protocol
ambiguities silently.

## Data and graph rules

- Raw data in `data/raw/` is immutable. Never re-split or move a held-out target.
- Join interactions and products on `parent_asin`. Users use `user_id`. The benchmark CSVs
  hold ratings and timestamps, not review text.
- Keep each category's graph separate. No cross-category histories or embeddings.
- Graphs use training users and products only. Missing metadata never justifies made-up
  edges or silently dropped items. Fail on duplicate training pairs or metadata IDs.
- Use bounded-memory, chunked or disk-backed processing. DuckDB audits cap memory at
  512 MB. Explain the cost before loading a full dataset into RAM or downloading more.
- Builders never overwrite outputs. Write to a new `--output` and validate it.

## Leakage safeguards

- Graphs, profiles, statistics, vocabularies and learned encoders come from training data
  only. Never expose held-out labels.
- Validation selects hyperparameters and checkpoints. Test never selects anything. The
  selected model is frozen for test, with no train plus validation refit.
- KG + GNN masks the batch's positive edges, forward, reverse and duplicate, at every hop
  before or during sampling. Core LightGCN is the approved exception: a fixed training
  graph without batch masks. Held-out edges are forbidden in both.
- Excluded fields: `average_rating`, `rating_number`, bestseller ranks, `bought_together`,
  full details dictionaries and review-derived aggregates. Any other field needs an
  audited allowlist change.
- Validation IDs are used only to remove candidates, never as model input.

## Evaluation rules

- Two feedback conditions: all ratings (primary) and ratings 4 or more (sensitivity).
  Low ratings and unseen items are not verified negatives.
- Full candidate ranking with no sampled negatives. Validation filters each user's
  training items. Test filters training and validation items.
- Primary metric NDCG@10. Secondary HitRate@10 and CatalogCoverage@10. Report-only: NDCG
  and HitRate at 5 and 20, CatalogCoverage at 5 and 20.
- Sort by score descending, then `parent_asin` ascending. Reject non-finite scores. Never
  pad short lists or drop scoring failures silently.
- Report each category and condition separately, on the same eligible users across
  methods. Report fallback, exclusion and shortage counts.
- Seeds 42, 2026 and 3407. Paired bootstrap: 10,000 shared resamples, seed 12345, 95%
  percentile intervals. The contrast list is in `configs/retire-v2-amendment.json`.
- No hidden population changes, seed replacement or retries for a better result.

## Development and verification

Save tooling in `scripts/`, policies in `configs/` and `docs/`, tests in `tests/`, graphs
in `data/processed/`, reports in `data/reports/` and visualizations in
`data/visualizations/`.

From `Amazon4U/`:

```sh
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m compileall -q scripts tests
```

When data or graph logic changes, also run the affected full-data audits:

```sh
.venv/bin/python scripts/audit_kg_inputs.py
.venv/bin/python scripts/audit_candidates.py
.venv/bin/python scripts/validate_kg_splits.py
```

Install dependencies with `.venv/bin/python -m pip install -r requirements.txt`.

Keep changes small and tested. Do not commit raw data, large generated graphs, virtual
environments or caches. Check ignore rules with `git check-ignore` before assuming a
report is tracked. Leave unrelated user changes untouched.
