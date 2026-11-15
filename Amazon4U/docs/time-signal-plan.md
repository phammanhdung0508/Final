# Plan: does purchase time help? (Musical_Instruments, validation only)

> **Document status: current** (written 2026-11-14). See [docs index](README.md).

Status: **step 1 approved 2026-11-14** (user: "ok, first can start with Step 1. No-training
checks ... for me", followed by an independent review and tests). Steps 2 and 3 are not
approved. They need their own plans and approvals, including GPU time. The checks listed
under "What we already measured" ran before this plan and read only the train and
validation splits.

## Why we are asking

Every model in the project (LightGCN, KG + GNN, New KG + GNN, Attention KG + GNN) treats a
shopper's history as an unordered bag of products. None of them knows **when** a product
was bought. All of them land near 0.031 validation NDCG@10.

A four-model review (2026-11-13) found no data or code bug. It showed that a simple
untrained "bought by the same shoppers" counter scores 0.032, the same as the trained
models. So the models reach about what a bag of past products can tell us.

A quick check then gave the counter one piece of time information: the latest purchase
counts 1, the one before 1/2, then 1/4, and so on. That raised it to **0.0356**, about 14%
above LightGCN, with no training.

## What we already measured (validation, 57,377 shoppers)

| Method, no training | NDCG@10 | HitRate@10 |
|---|---|---|
| Popularity | 0.0157 | 0.030 |
| Bought together, whole history counts equally | 0.0320 | 0.058 |
| Bought together, latest purchase only | 0.0314 | 0.055 |
| **Bought together, recent purchases count more** | **0.0356** | 0.063 |
| Bought after (order only) | 0.0290 | 0.050 |
| LightGCN (trained, for comparison) | 0.0313 | 0.058 |

How big the effect is:

| Measure | Result |
|---|---|
| Real next purchase found only when recent counts more | 819 shoppers (1.4%) |
| Found only when the whole history counts equally | 500 shoppers (0.9%) |
| Net gain | 319 shoppers (0.6%) |
| Missed by both | 92.8% |
| Next purchase is a type (level-2 category) never bought before | 23.5% |
| Next type matches the latest purchase, not the usual one | 9.1% |
| Next type matches the usual one, not the latest | 13.1% |

**Reading.** Time is a real but small signal. It helps a few hundred shoppers a lot and
most shoppers not at all. Some shoppers follow their newest interest and more return to
their usual one, so a fixed "newest wins" rule is not always right.

Scripts (scratchpad, not yet in the repo): `seqcheck/seq.py`, `seqcheck/share.py`,
`seqcheck/example.py`. Step 1 moves them into `scripts/` with tests.

## The question

Does knowing **when** a shopper bought each product improve top-10 recommendations, and
does the KG (category and brand) help more once time is used?

This is exploratory and on validation only. It does not reopen the final test. The test
split stays used up and is never read. The frozen results in
[`final-test-results.md`](final-test-results.md) do not change.

## How the five ideas map to the steps

An earlier discussion listed five ways to use timestamps. Each one has a place in the plan.

| Idea | Where it runs |
|---|---|
| 1. Recent purchases count more | Step 1A, variants 1a and 1b |
| 2. Count by days, not by position | Step 1A, variant 1c |
| 3. Products bought on the same day are linked | Step 1A, variant 1d |
| 4. Add time to the existing models | Step 1B as a preview without training, then step 2 with training |
| 5. A model that reads purchases in order (SASRec) | Step 3 |
| Extra: category of the latest purchase | Step 1A, variant 1e |
| Extra: recent popularity | Step 1A, variant 1f |

The order goes from cheap to expensive. Ideas 1 to 3 need no models at all. The preview of
idea 4 uses the saved models as they are. Only steps 2 and 3 train anything.

## Steps

Each step ends with a result table and a stop-or-continue decision by the user.

### Step 1. No-training checks (CPU, minutes, about one day of work)

Step 1 has two parts. Part A asks whether time helps at all. Part B asks whether time helps
**our** models. The full list of settings is fixed here, before any of them runs.

All settings use the all-ratings condition, the same 57,377 validation users, the same
history filter and the same tie rule as the project evaluator.

#### Step 1A. Counters (ideas 1 to 3, plus two extras)

These are untrained "bought by the same shoppers" counters with different time weights.

| # | Variant | What it tests |
|---|---|---|
| 1a | Recent counts more, by position, halving each step (already run: 0.0356) | reference |
| 1b | Same as 1a, with weight 0.7 and 0.3 per step instead of 0.5 | Does the halving rate matter? |
| 1c | Recent counts more **by days**: the weight halves every 30, 180 or 365 days | Does real time beat position? |
| 1d | **Same-day link:** products one shopper bought on the same day get an extra link (x2, x5) | Do bundles carry signal? |
| 1e | **Category boost:** 1a, plus 10% of each user's top score added to products in the same level-2 category as the latest purchase | a first, cheap test of KG plus time |
| 1f | Popularity over the last 12 months of training instead of all time | Do trends matter? |

Part A has 10 settings.

#### Step 1B. Time on the saved models (a preview of idea 4)

Part B loads the saved LightGCN and New KG + GNN models and changes only how a shopper's
score is built at scoring time. Nothing is retrained and no saved file changes. Each model
uses the 3 seeds of its picked learning rate from the earlier runs:

- LightGCN: `training-mi-v1` runs 2, 13 and 14.
- New KG + GNN: the picked learning rate and both final runs in `nomatrix-training-v1`.

| # | Variant | What it tests |
|---|---|---|
| 1g | Replace the shopper's learned vector with a weighted average of the vectors of the products they bought, recent ones weighted more (halving each step, as in 1a) | Does a recency-weighted profile beat the learned one? |
| 1h | Keep the model's score and add the 1a counter score with weight 0.1, 0.3 or 0.5. Both scores are scaled per shopper to the range 0 to 1 before mixing. | Does time add something the model is missing? |

Part B has 8 settings: 1g and the three 1h weights, for each of the two models.

#### How step 1 is judged

Step 1 has 18 settings in all. Picking the best of 18 on the same validation set flatters
the winner a little, so the step reports all 18, not only the best.

The step reports NDCG@10 and HitRate@10 for every setting. For each model in part B, each
user's NDCG@10 is averaged over the 3 seeds first. A paired bootstrap (10,000 resamples,
seed 12345, 95% percentile intervals) then makes these comparisons:

- The best part A counter against 1a and against LightGCN.
- Each part B setting against the same model unchanged.

"Clear" means the 95% interval is above zero. Unadjusted intervals are descriptive only.

**Output.** The step writes `data/reports/time-signal-check-v1/` (results JSON and run log)
and adds a results section to this doc. The scripts and tests go into `scripts/` and
`tests/` through a worktree.

**Stop rule.** Step 2 is worth planning only if a part B setting clearly improves New KG +
GNN. If no setting does, we stop and record the measured gain from time on this data. Steps 2
and 3 then do not get GPU hours.

### Step 2. Train New KG + GNN with time (idea 4; needs its own plan, approval and GPU)

Step 2 runs only if part B shows a clear gain for New KG + GNN. It gives the model a recency
weight on each shopper's purchase links, using the best weighting from step 1. Training uses
the same recipe, seeds and learning-rate grid as the earlier runs. The new model is compared
with New KG + GNN, LightGCN, the best part B setting and the best part A counter.

Step 2 answers the project's own question: does the KG model improve once it can see time?
The rough cost is 10 runs and about 8 to 10 GPU hours, based on the attention batch.

2026-11-14: the user chose option A (a time-weighted user mean). The proposed plan is
`docs/time-gnn-plan.md`. It supersedes the cost line above.

### Step 3. A model that reads purchases in order (idea 5; optional, needs approval)

Step 3 runs only if step 2 still leaves a gap to the best step-1 setting. SASRec reads a
shopper's purchases in order, like the words of a sentence. It could learn when the newest
purchase matters and when the usual interest matters. The variant to test is SASRec plus
each product's category and brand. Step 3 needs new model code. It needs new packages only if
the current environment is not enough.

## Step 1 progress

- 2026-11-14. Code in worktree `time-signal-check`: `scripts/time_signal.py` (scorers),
  `scripts/time_signal_check.py` (driver) and tests in `tests/test_time_signal.py` and
  `tests/test_time_signal_check.py`.
- Run 1 was stopped by the agent after 3 part A settings (log kept as
  `data/reports/time-signal-check-v1/run-1-stopped.log`). Its 1a value, 0.03562, matched the
  earlier check. It was stopped because the review below found a flaw in its part B control.
- Independent review (Opus, Fable, Sonnet, Haiku, read-only) found no scoring or leakage bug.
  Fable matched 8 settings against its own brute-force code on real data, with a largest
  difference of 3e-14. The changes made from the review, each covered by a test that failed
  first or by a deliberate break of the code that a test caught:
  1. Part B control (Opus and Sonnet). The unchanged model is now scored on the same path as
     1g and 1h, and that score must equal the model's recorded validation metrics exactly.
  2. Run choice (Haiku and Opus). The driver now picks the best tuning learning rate itself
     and checks the dataset and graph-facts manifests and 3 different seeds. It picks
     LightGCN runs 2, 13 and 14 and New KG + GNN runs 1, 13 and 14, as before.
  3. Comparison with 1a (Fable). The plan's "best part A counter against 1a" now uses the
     best counter **other than 1a**. If 1a itself were best, the old rule compared 1a with
     itself. "Best counter against LightGCN" still uses the best of all 10.
  4. Tests for the candidate-only top score in 1e, row order with several shoppers, the UTC
     day boundary, negative scores in 1h scaling and one toy run through the evaluator.
- Notes for reading the results:
  - **1f** uses the 12 months before the last training purchase (September 2023). Only
    about 11% of validation targets fall after that window starts, and the median target is
    from late 2019. A weak 1f does not show that trends are unimportant (Fable).
  - **1g and 1h** score in float64. The unchanged control uses the evaluator's float32. Exact
    ties could order differently, which has a negligible effect (Fable).
  - **1e** takes the top score among the user's candidates (history excluded).
- Run 2 started after these changes. The system stopped it for low memory (about 7 GB of
  RAM) after 2 LightGCN models. No JSON was written. Its log is kept as `run-2.log`; both
  models matched run 3 below exactly.
- Run 3 scored 256 shoppers per batch instead of 1,024 and saved each finished part to
  `run-3-parts/`, so a stop repeats only the unfinished part. It finished every part, then
  crashed while writing the JSON: a loop variable reused the name of the output path. After
  the rename, a resume reloaded the 16 saved parts and wrote
  `data/reports/time-signal-check-v1/run-3.json` (logs `run-3.log` and `run-3-resume.log`).

## Step 1 results (validation, 57,377 shoppers, all-ratings condition)

Every saved model reproduced its recorded validation metrics before it was used. Part B
numbers are averages over 3 seeds. "Clear" means the 95% paired bootstrap interval (10,000
resamples, seed 12345) is above zero.

Part A, untrained counters:

| Setting | NDCG@10 |
|---|---|
| 1d same-day link x2 | 0.03736 |
| 1e category boost 0.1 | 0.03640 |
| 1d same-day link x5 | 0.03613 |
| 1c half-life 30 days | 0.03563 |
| 1a recent by position, rate 0.5 (reference) | 0.03562 |
| 1c half-life 180 days | 0.03535 |
| 1b rate 0.3 | 0.03520 |
| 1b rate 0.7 | 0.03503 |
| 1c half-life 365 days | 0.03460 |
| 1f popularity, last 12 months | 0.00686 |

Part B, saved models:

| Setting | LightGCN NDCG@10 | LightGCN HitRate@10 | New KG + GNN NDCG@10 | New KG + GNN HitRate@10 |
|---|---|---|---|---|
| unchanged | 0.03131 | 0.05841 | 0.03063 | 0.05694 |
| 1g recency-weighted profile | 0.03288 | 0.06196 | 0.03218 | 0.06025 |
| 1h model + 0.1 x 1a counter | 0.03447 | 0.06390 | 0.03617 | 0.06598 |
| 1h model + 0.3 x 1a counter | 0.03782 | 0.06913 | 0.03865 | 0.07009 |
| 1h model + 0.5 x 1a counter | 0.03859 | 0.06999 | 0.03842 | 0.06952 |

Contrasts fixed by the plan (NDCG@10 difference, 95% interval):

| Contrast | Difference | Interval | Clear |
|---|---|---|---|
| 1d x2 minus 1a | +0.00173 | +0.00131 to +0.00218 | yes |
| 1d x2 minus LightGCN unchanged | +0.00605 | +0.00497 to +0.00713 | yes |
| LightGCN 1g minus unchanged | +0.00157 | +0.00093 to +0.00222 | yes |
| LightGCN 1h 0.1 minus unchanged | +0.00316 | +0.00287 to +0.00347 | yes |
| LightGCN 1h 0.3 minus unchanged | +0.00651 | +0.00593 to +0.00712 | yes |
| LightGCN 1h 0.5 minus unchanged | +0.00728 | +0.00656 to +0.00802 | yes |
| New KG + GNN 1g minus unchanged | +0.00155 | +0.00095 to +0.00216 | yes |
| New KG + GNN 1h 0.1 minus unchanged | +0.00554 | +0.00507 to +0.00601 | yes |
| New KG + GNN 1h 0.3 minus unchanged | +0.00802 | +0.00725 to +0.00880 | yes |
| New KG + GNN 1h 0.5 minus unchanged | +0.00779 | +0.00693 to +0.00869 | yes |

What the results say:

- Purchase time clearly helps both saved models without retraining. The best blend raises
  LightGCN by about 23% and New KG + GNN by about 26%.
- Most of the gain comes from the time counter. With it, New KG + GNN (0.03865) and LightGCN
  (0.03859) are about equal, and the best blend is about 0.0013 above the 1d counter alone.
  That last difference was not bootstrapped. Step 1 shows that time helps; it does not show
  that the KG adds to it.
- Among counters, same-day pairs (1d x2) help most and a shorter memory beats a longer one.
  1d was chosen as best after seeing all 10 counters, so its lead needs confirming.
- 1f is weak, as the note above expected.
- Stop rule: part B clearly improves New KG + GNN, so step 2 may be planned. Step 2 is not
  approved.

## What this plan does not change

- The protocol, the frozen metrics and the final test results stay as they are.
- The plan adds no research question. Time is a feature studied under the existing main
  question, labelled exploratory.
- Step 1 reads no test split and uses no Kaggle and no GPU.
- Nothing is committed unless the user asks.

## Open choices for the user

1. Approve step 1 as written, or change the list of settings before it runs.
2. Decide whether step 2 needs a clear part B gain (interval above zero) for New KG + GNN.
   This plan says yes.
