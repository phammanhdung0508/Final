# Plan: Time-weighted KG + GNN (labelled variant, Musical_Instruments, validation)

Status: **agreed** 2026-11-14. Option A was chosen by the user ("Option A is more reasonable
to me"), then the plan was approved: "I approve it. All ratings only - 5 runs. if the result
look promising we will consider both rating conditions - 10 runs. before any GPU run I want
you to look back on your work using skill 'interrogate' and 'tdd'". The corrected 9-hour GPU
cap, the commit and the 5 Kaggle runs were approved the same day: "ok, do so 1. 2. and 3." This is step 2 of
`docs/time-signal-plan.md`.

## Question

Step 1 showed that purchase time clearly helps the saved models without retraining
(`docs/time-signal-plan.md`, "Step 1 results"). Does New KG + GNN learn more from time when
time is part of the model during training?

## What step 1 tells us before any run

- The closest step 1 setting is 1g, a recency-weighted profile on the saved model. It raised
  New KG + GNN from 0.03063 to 0.03218 (about +5%, clear).
- The large gain came from 1h, which blends in the "bought by the same shoppers" counter:
  0.03865 at weight 0.3 (about +26%, clear). The KG has no direct product-to-product link,
  so this plan does not train that signal into the model.
- A trained model is only worth keeping if it beats the free blend, 0.03865.

Guess, not measured: the gain will be closer to 1g than to 1h.

## What changes in the model

New KG + GNN (`no_matrices` design, `scripts/graph_variants.py`) gives each user the plain
mean of the products they rated. The variant replaces that mean with a weighted mean:

- Weight = 0.5 to the power of the number of the user's distinct later purchase times. This
  is 1a from step 1. It was fixed before step 1 ran and is not chosen from its results.
  Items bought at the same moment share a weight.
- Only the user side changes, meaning messages from products to the user who rated them.
  Products, categories and brands still use plain means.
- Everything else is the same as New KG + GNN: graph KG-v2 + C, facts manifest, recipe,
  masking, endpoint penalty, batch sizes and evaluator.
- New design name: `no_matrices_time`. Existing designs do not change.

### Masking rule

Training hides each batch's target links. The weights are then recomputed over the links
that stay visible. Otherwise a weight below 1 on the newest visible item would show that a
later purchase exists. At validation, weights use the user's whole training history, as the
step 1 scorers did. Validation items are never used.

### Built-in safety properties (tested before any GPU run)

1. **Rate 1 gives New KG + GNN.** With rate 1, every weight is 1, and the forward pass
   matches the `no_matrices` model up to float rounding (tested to 1e-6).
2. **Masking recomputes weights.** A test hides the newest link and checks that the next
   link gets weight 1.
3. **Tie order.** Items bought at the same time get the same weight in any input order.
4. Masking, endpoint penalty and supervision checks pass unchanged. The design adds no
   parameters, so it adds nothing to the optimizer.

## Runs (validation only)

The same layout as the New KG + GNN batch, all-ratings condition only:

| Stage | Runs | Settings |
|---|---|---|
| Learning-rate tuning | 3 | 0.0005, 0.001, 0.002, seed 42 |
| Final seeds | 2 | chosen rate, seeds 2026 and 3407 |

5 runs. The learning rate is chosen by validation NDCG@10, as before.

**Cost (estimate, corrected 2026-11-14).** The first estimate used the average of all 20
no-matrices runs, 0.54 hours, but the 10 no-facts runs are much faster. The 5 matching runs
(extended graph, all ratings, `nomatrix-training-v1` runs 1, 2, 3, 13 and 14) took 3,694,
2,260, 1,743, 2,855 and 4,362 s of runner time: 14,914 s, about 4.1 hours. The weights add
little work. Estimate: **about 4 to 5 GPU hours**.

**Cap (corrected after review).** Each launch books a full 10,800 s run, as the no-matrices
runs did, and is refused if the booking plus the time already charged passes the cap. A
collected run is charged its runner time plus 300 s of session overhead
(`SESSION_OVERHEAD_SECONDS`), so the slowest matching run, 4,362 s, is charged 4,662 s. A
4-hour cap would refuse run 3. The cap must admit run 5 after four runs that slow:
4 x 4,662 + 10,800 = 29,448 s. Cap requested: **9 GPU hours (32,400 s)**. All four reviewers
found that the first correction, 8 hours, left out the overhead
(`tests/test_amazon4u_time_training.py` now checks this through the real ledger).

**Optional, needs its own yes.** Add the ratings 4+ condition (5 more runs, cap 8 GPU hours
in total). Step 1 did not test ratings 4+, so there is no step 1 bar for it.

## How it is judged (fixed before any number exists)

Seed-averaged per-user NDCG@10 on validation. Paired bootstrap with 10,000 resamples, seed
12345 and 95% percentile intervals. "Clear" means the interval is above zero.

| Contrast | What it answers |
|---|---|
| Time model minus New KG + GNN | Does training with time help? |
| Time model minus New KG + GNN + 0.3 x 1a counter (step 1 best, 0.03865) | Does training beat the free blend? |
| Time model minus LightGCN | Does the KG model now beat LightGCN? |

Also reported, without bootstrap:

- The time model + 0.3 x 1a counter, using the step 1 scorer. The weight 0.3 was the best
  of three in step 1, so this row is labelled as chosen on validation.
- HitRate@10 for every row.

**Reading rule.** The variant is worth keeping only if the second contrast is clear. If
only the first is clear, the result is "time helps the KG model, but not more than a
counter does".

## Limits (stated now)

- **Validation only.** The Musical_Instruments test split is used up. Any result is
  exploratory, not a final claim. Confirming it would need a new frozen plan, for example on
  Toys_and_Games, which is a separate decision.
- This is a labelled variant. The frozen encoder (`docs/heterogeneous-encoder.md`) uses
  within-relation means. This plan amends nothing frozen, and no result changes the v2.2.0
  results.
- Same-day product links (1d) are not in this plan. A link created by the shopper's own
  purchases would need new masking rules.

## Code (worktree, after approval)

1. `scripts/graph_variants.py`: add the `time` option to `Design` and the design
   `no_matrices_time`. Compute the weights per batch after masking.
2. Tests for safety properties 1 to 4. Existing tests stay unchanged.
3. A local CPU smoke run on a small fixture.
4. Run tooling: reuse the attention batch launcher with the new design.
5. MLflow importer: a new profile, so the batch appears in the dashboard as
   **Time KG + GNN**.

## Progress

- 2026-11-14. Code in worktree `time-gnn` (branch `time-gnn`, uncommitted):
  `scripts/graph_variants.py` (`no_matrices_time`, `recency_weights`, purchase times on the
  graph), `scripts/graph_check_run.py` (times attached only for the time design),
  `multiautoresearch/adapters/amazon4u_time_training.py` (launcher), the MLflow import profile
  and dashboard checker, `docs/mlflow-dashboard-plan.md` row. Tests:
  `tests/test_time_variant.py`, `tests/test_amazon4u_time_training.py`, two new tests in
  `tests/test_mlflow_import.py`. Each test failed first, or a deliberate break of the code
  showed it catches the mistake (weights not recomputed after masking, weights not applied,
  plain count as divisor, newest and oldest swapped).
- Safety properties 1 to 4 are tested. Hiding the newest, a middle, a time-tied purchase, or
  purchases of several users gives exactly the model of a graph without them. A hand-written
  forward pass on a 3-shopper graph matches the model to 1e-6.
- Speed. The first weight code took 2.6 s per call on CPU at the real size (about 400,000
  links). One integer key per (user, time) instead of a two-column `unique` brought it to
  0.2 s on CPU. GPU time is not measured; run 1's epoch times will show it.
- Review (interrogate; Opus, Fable, Sonnet, Haiku; read-only). No defect in the weights,
  masking, alignment, leakage or kernel plumbing. Fixed:
  1. Cap (all four). The ledger charges runner time plus 300 s per run; the cap is now
     9 hours and its test uses the real ledger.
  2. Dashboard (all four). The checker now expects `time-training-v1` runs 1 to 5 when the
     folder exists; importer and checker tests added.
  3. Launcher (Haiku). The approval now also checks the bundle's cap and run count.
  4. Masking test (Fable, Haiku). More hiding cases, listed above.
- Open, for the user:
  - No pre-approved replacement if a tuning run fails (Fable). Final runs need all three
    tuning runs, so a failed run would need a new approval, as attention run 1 did.
  - No local GPU. Per the reviewers' reading, the new operations are deterministic on CUDA;
    if not, run 1 fails within minutes.
  - The code and this plan must be committed before bundles are built, so each bundle
    cites committed sources.

- 2026-11-14 13:34 UTC. Run 1 was sent to Kaggle and waited in Kaggle's queue for about
  2 hours without starting. The user then canceled it on purpose ("I stop it on purpose").
  Kaggle reported `CANCEL_ACKNOWLEDGED`, no training ran, and the driver stopped. Run 1 stays
  recorded as failed (`data/reports/time-training-v1/runs/run-1.failure.json`). Its 10,800 s
  booking still counts against the cap until a decision is made. Runs 2 to 5 were not sent.

- 2026-11-14 15:30 UTC. Kaggle showed run 1 as queued again after the cancel. The user
  confirmed a full 30-hour weekly GPU quota and nothing else running, so the queue is not
  the cause. This matches attention run 1, which stayed queued about 20 hours and never
  started. Prepared (agent recommendation, not yet approved): run 6 repeats run 1's settings
  under a new kernel, as attention run 11 did. Run 1's 10,800 s booking stays charged, so
  the cap rises from 9 to 12 hours (43,200 s): 10,800 + 4 x 4,662 + 10,800 = 40,248 s.
  Expected real use is still about 4 to 5 hours. The dashboard checker now expects runs 2 to
  6. If run 1's old kernel ever starts, its outputs are not collected.

- 2026-11-14. Recorded the stuck-queue issue and its fix in `docs/kaggle-stuck-queue.md`, at
  the user's request. The time launcher now gives up a run still queued after 30 minutes
  (`QUEUE_LIMIT_SECONDS`) instead of waiting out the 3-hour booking. Tested first: the old
  launcher waited the whole booking (`poll_deadline_exceeded`).

- 2026-11-14 16:22 UTC. Run 6 was still queued at the 30-minute limit and was given up. A
  tiny CPU test kernel ran at once while a GPU test kernel stayed queued
  (`data/reports/kaggle-queue-probe-v1/result.md`). The user stopped for the day.
- 2026-11-15. Run 6 had started on Kaggle after it was given up and completed. The user:
  "run `amazon4u-time-train-run-6-fdb9f561` already done. review it and start the rest of
  runs." `recover` now accepts a queue-stage failure, so run 6 is collected with the
  launch's checks and no new push. The code change gives runs 2 to 5 new sources, so they
  run under `approval-3.json` (same cap and plan).

- 2026-11-15 05:21 UTC. Runs 2 to 5 collected; every run's CPU re-score reproduced its
  recorded validation metrics exactly. Runs: 1 stuck (never trained), 6 = repeat of 1.

## Result (validation, all ratings, exploratory)

Picked by the fixed rule: tuning run 6 (learning rate 0.0005, best of 0.0005 / 0.001 / 0.002,
NDCG@10 0.03046 / 0.02982 / 0.02845) and final runs 4 and 5 at 0.0005. Each saved model was
rescored again through the step 1 scorer path and reproduced exactly. Seed-averaged; paired
bootstrap 10,000 resamples, seed 12345 (`data/reports/time-training-v1/evaluation.json`,
script `evaluate.py` beside it).

| Model | NDCG@10 | HitRate@10 |
|---|---|---|
| Time KG + GNN | 0.03050 | 0.05725 |
| New KG + GNN | 0.03063 | 0.05694 |
| LightGCN | 0.03131 | 0.05841 |
| New KG + GNN + 0.3 x 1a counter (step 1, free blend) | 0.03865 | 0.07009 |
| Time KG + GNN + 0.3 x 1a counter (weight chosen in step 1; no bootstrap) | 0.03875 | 0.07024 |

| Contrast (NDCG@10) | Difference | 95% interval | Clear |
|---|---|---|---|
| Time KG + GNN minus New KG + GNN | -0.00013 | -0.00059 to +0.00033 | no |
| Time KG + GNN minus the free blend | -0.00815 | -0.00896 to -0.00737 | no (clearly worse) |
| Time KG + GNN minus LightGCN | -0.00081 | -0.00155 to -0.00008 | no (worse, interval below zero) |

**Verdict (agent, against the fixed reading rule).** Training with time does not help: the
time model ties New KG + GNN and stays below LightGCN. It is far below the untrained free
blend, so the variant is not worth keeping. Most of step 1's gain comes from the
"bought by the same shoppers" counter, which a weighted user mean cannot learn. Per the
user's rule, the ratings 4+ runs are not proposed, since the result is not promising.
Validation only; no test run; frozen v2.2.0 results unchanged.

## Why it did not help (exploratory follow-up, 2026-11-15)

The user asked to check two of the agent's guesses. Both checks use saved per-user scores
only (`data/reports/time-training-v1/why.py`, `why.json`); no training, no GPU, validation
only. Paired bootstrap 10,000 resamples, seed 12345, per row; four group intervals, unadjusted.

Short histories (guess 3). Time KG + GNN minus New KG + GNN, NDCG@10, by training purchases:

| Purchases | Shoppers | Difference | 95% interval |
|---|---|---|---|
| 3 | 16,952 | -0.00052 | -0.00139 to +0.00036 |
| 4-5 | 17,266 | -0.00057 | -0.00143 to +0.00029 |
| 6-9 | 13,287 | -0.00033 | -0.00126 to +0.00062 |
| 10+ | 9,872 | **+0.00157** | **+0.00049 to +0.00267** |

**Supported.** Time weighting clearly helps shoppers with 10 or more purchases (about +8%)
and does nothing clear for shorter histories. Those make up 83% of shoppers, so the overall
result is a tie.

Training undoes recency (guess 1). The 1g recency profile, applied after training:

| Saved model | Unchanged | With 1g | Gain | 95% interval |
|---|---|---|---|---|
| New KG + GNN | 0.03063 | 0.03218 | +0.00155 | +0.00095 to +0.00216 |
| Time KG + GNN | 0.03050 | 0.03086 | +0.00036 | -0.00016 to +0.00089 |

**Not supported.** The gain from adding recency afterwards mostly disappears on the time
model, so training did learn recency instead of undoing it. The agent's guess was wrong.

Reading: the time model uses recency as designed, but recency only matters for the few
shoppers with long histories. The 10+ win is one of four unadjusted group intervals, so it
is a lead, not a result.

## Order of approvals

| Call | Decision |
|---|---|
| Option A (time-weighted user mean) | **Chosen 2026-11-14** |
| Approve this plan | **Approved 2026-11-14** |
| All ratings only (5 runs) or both conditions (10 runs) | **All ratings only, 5 runs** (2026-11-14). Both conditions only if the result looks promising |
| Review with interrogate and tdd before any GPU run | Required by the user (2026-11-14) |
| GPU cap 9 hours (corrected from 4, then from 8 after review) | **Approved 2026-11-14**: "ok, do so 1. 2. and 3." |
| Commit the worktree and the plan docs | **Approved 2026-11-14** (same answer) |
| Run 6 (repeat of run 1), the queue limit and a 12-hour cap | **Approved 2026-11-14**: "ok commit the worktree and runs 6, 2, 3, 4 and 5, one at a time. (12-hour cap)" |
| Live Kaggle runs 1 to 5, one at a time | **Approved 2026-11-14** (same answer). Runs 1 to 3, then 4 and 5 at the best tuning rate |
| Merge into main | Not yet asked |
