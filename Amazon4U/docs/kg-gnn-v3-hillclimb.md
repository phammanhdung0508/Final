# KG + GNN hill-climb on validation (plan, 2026-11-30)

> **Status: running.** The user asked to find the current KG + GNN's weakness and improve its
> score, and waived approval for this work: "no need for my approve. One thing i only care is
> can you find currnt KG+GNN weakness and improve it. I expect to see KG+GNN's score improve"
> (2026-11-30). Validation only. The test split is never loaded. This is development of a
> candidate design. It does not replace the KG + GNN of record, which needs a protocol
> amendment (`AGENTS.md`).

## Weakness this targets

From `docs/kg-gnn-v3-negatives-plan.md` (CPU checks on saved models):

- The GNN relies on the fact tables. Zeroing them drops NDCG@10 from 0.0313 to 0.0008.
- A GNN trained without facts scores the same (0.0307), so in training the facts stand in
  for something the free per-product ID vectors can learn on their own.
- Most of the score's popularity slope (66% to 82%) sits in each product's layer-0 state,
  which starts from its free ID vector.

So the free product ID vector is the leading suspect. It lets the model memorize each
product, popular ones above all, instead of building it from its facts and buyers.

## Metric, target and stop rule (agent decision under the user's grant)

- **Metric:** validation NDCG@10, all ratings, `kg_v3`, learning rate 0.0005, `no_matrices`.
  Baseline is step 4: seed 42 0.0313, three-seed mean 0.0310 (seeds 42, 2026 and 3407).
- **Screening:** one run at seed 42 per hypothesis. A hypothesis advances only if it reaches
  at least 0.0318 (0.0313 plus 0.0005, above the step 4 seed spread of 0.0007).
- **Confirmation:** an advancing design gets seeds 2026 and 3407 and its `no_metadata` twin at
  three seeds, so both the score and the facts' effect are measured.
- **Target:** three-seed mean at least 0.0320, each seed above its step 4 twin. Stretch:
  KG-only's 0.0326.
- **Floor:** at least three hypotheses screened before stopping without a win.
- **Budget:** 43,200 GPU-seconds for the whole hill-climb, chosen by the agent. The user can
  change it.
- Failed and stuck runs stay recorded. A run stuck in the queue is repeated under a spare run
  number (`docs/kaggle-stuck-queue.md`).

## Hypotheses, in order

| Id | Design | Mechanism |
|---|---|---|
| H1 | `no_product_ids`: product ID vectors fixed at zero, not trained | A product must be built from its buyers and facts, so the facts can no longer be replaced by a memorized ID |
| H2 | `product_id_dropout`: each product's ID vector zeroed with probability 0.5 per batch in training, kept at scoring | Keeps the ID's capacity for popular products, but forces the model to score products from facts too |
| H3 | `three_layers`: a third propagation layer | Reaches user, product, fact, product paths, the walk KG-only gains from |

Already tried and not repeated: learned matrices, no ReLU, layer mean, attention, time
weighting, learning rates 0.001 and 0.002, popularity-weighted negatives and the fact
penalty.

Decisions and results go in `data/reports/kg-gnn-v3-hillclimb-v1/decision.tsv`, one row per
attempt.

## Round 1 results (2026-11-30)

All three screening runs completed (seed 42, all stopped by patience). Runs 2 and 3 were stuck
in Kaggle's queue for about an hour each and were recovered. None reached the 0.0318 bar.

| Id | Design | NDCG@10 | HitRate@10 | Coverage@10 | Selected epoch | Verdict |
|---|---|---|---|---|---|---|
| baseline | `no_matrices` (step 4 run 1) | 0.0313 | 0.0580 | 0.192 | 53 | |
| H1 | `no_product_ids` | 0.0211 | 0.0415 | 0.299 | 88 | reverted |
| H2 | `product_id_dropout` 0.5 | 0.0299 | 0.0560 | 0.166 | 53 | reverted |
| H3 | `three_layers` | 0.0303 | 0.0565 | 0.138 | 22 | reverted |

H1 shows the product ID vectors carry real signal the facts and buyers cannot rebuild, so
"the IDs only crowd out the facts" is wrong. Taken with the two training fixes, five changes
built on "the GNN under-uses the facts" have failed. Next round tests that premise directly.

## Is low coverage the cause? (2026-11-30)

The user suggested the issue is that KG + GNN covers only 10-19% of products. CPU check
`data/reports/kg-gnn-v3-hillclimb-v1/coverage_check.py`: step 4 run 1's saved model re-scored
with score - beta x log(1 + training buyers). Beta 0 reproduced the recorded result exactly.

| Beta | 0 | 0.25 | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|---|---|
| CatalogCoverage@10 | 0.19 | 0.30 | 0.46 | 0.79 | 0.71 | 0.32 |
| NDCG@10 | 0.0313 | 0.0299 | 0.0267 | 0.0153 | 0.0031 | 0.0022 |

Widening the GNN's lists lowers its score at every step. At KG-only's coverage (about 0.8),
it scores 0.015, against 0.0326 for KG-only. Low coverage is a symptom: the GNN's ranking
of less popular products is poor, so showing more of them loses hits. Fixing coverage needs
a better ranking of those products, not wider lists.

## Scoring by closeness to past purchases (2026-11-30)

CPU check `data/reports/kg-gnn-v3-hillclimb-v1/item_scoring_check.py`. Same learned product
vectors, new scoring rule: a candidate's score is its similarity to the shopper's training
products. `user_vector` reproduced each recorded result exactly.

| Rule | `kg_v3` (step 4 run 1) NDCG@10 / coverage | `no_metadata` (run 7) NDCG@10 / coverage |
|---|---|---|
| user vector (as trained) | 0.0313 / 0.19 | 0.0306 / 0.27 |
| mean dot product to past products | 0.0317 / 0.08 | 0.0310 / 0.08 |
| mean cosine to past products | 0.0150 / 0.71 | 0.0206 / 0.47 |
| mean of top-3 cosines | 0.0150 / 0.75 | 0.0212 / 0.47 |

- The dot-product rule gains +0.0004. That is below the 0.0318 bar, and coverage falls to
  0.08, because a vector's length tracks popularity.
- Cosine removes length. Coverage rises to 0.71, but the score halves. So the directions of
  the learned vectors say little about which products a shopper buys next.
- With cosine, the facts make it worse (0.0150 against 0.0206). The facts pull products of
  the same brand, category or family together, and that closeness does not predict the next
  purchase. KG-only's walk works over the graph's links themselves and does not have this
  problem.

Conclusion: a scoring change alone cannot fix it, because the vectors were trained for
user-vector scoring. The remaining route is to train the GNN with this item-to-item scoring
from the start (GPU).

## Round 2: score by each past purchase (plan, 2026-11-30)

The user approved: "Ok, go ahead with it. LGTM!" (2026-11-30). Round 2 attacks the design
itself. It drops the single user vector, and a candidate is scored by its closeness to each
of the shopper's training products. The GNN still builds every product vector from buyers
and facts.

A plain sum of closeness reduces to one vector again, since the mean of h_i . h_j equals
(mean h_i) . h_j. So both versions weight the closest past purchases more:

| Id | Design | Score of candidate j for shopper u, history H (training positives, minus j) |
|---|---|---|
| H4 | `item_attention` | sum over i in H of a_ij (h_i . h_j), with a_ij = softmax over i of ((h_i M) . h_j), M a learned 64 x 64 matrix |
| H5 | `item_softmax` | tau x log(mean over i in H of exp(h_i . h_j / tau)), tau = 1, no extra parameters |

- **Leakage.** In training, the positive being predicted is removed from the shopper's
  history, and the GNN keeps masking the batch's positive edges as now. Negatives are never
  in the history.
- **Validation.** Validation uses the full training history and no validation product.
- **Shoppers with no history left.** If removing the positive leaves the history empty,
  the training pair is skipped and counted. In validation, every shopper has at least one
  training product.

Four screening runs at seed 42: H4 and H5, each on `kg_v3` and `no_metadata`, so the facts'
effect is measured too, plus spares. The bar and the target are as in round 1: 0.0318 to
advance, and a three-seed mean of 0.0320 to accept. Budget: the remaining 34,000
GPU-seconds of the 43,200 cap.

Round 2 launch (2026-11-30): plan batch 2, digest `faf909e7...`, source `fe834c53...`,
approval `approval-batch-2.json`. Round 1's digest is unchanged, and its bundles are still
accepted. The suite passes (1,064 tests). Every training shopper has at least two positive
products (measured on the training split), so no training pair loses its whole history.
The ledger had used 10,092 s, leaving 33,108 s of the 43,200 cap.

## Round 2 results (2026-12-01)

All four runs completed (seed 42, stopped by patience). Runs 7, 9 and 10 were stuck in
Kaggle's queue for 1 to 3 hours each and were recovered. No training pair lost its whole
history (0 empty history pairs in every run). None reached the 0.0318 bar.

| Id | Design | Graph | NDCG@10 | HitRate@10 | Coverage@10 | Selected epoch | Seconds |
|---|---|---|---|---|---|---|---|
| baseline | `no_matrices` user vector | `kg_v3` | 0.0313 | 0.0580 | 0.192 | 53 | |
| H4 | `item_attention` | `kg_v3` (run 7) | 0.0256 | 0.0494 | 0.139 | 33 | 2,205 |
| H4 | `item_attention` | `no_metadata` (run 8) | 0.0256 | 0.0488 | 0.067 | 43 | 1,819 |
| H5 | `item_softmax` | `kg_v3` (run 9) | 0.0256 | 0.0488 | 0.137 | 40 | 2,476 |
| H5 | `item_softmax` | `no_metadata` (run 10) | 0.0267 | 0.0505 | 0.115 | 54 | 2,026 |

- Training with item-to-item scoring from the start scores about 0.006 below the single
  user vector. Both versions land at the same level.
- The facts still do not help. With attention they change nothing. With the soft maximum
  they lower the score by 0.0011.
- Round 2 used 8,526 GPU-seconds.

## Round 3: buyers at full weight (2026-12-01)

A four-model review (`data/reports/kg-gnn-v3-hillclimb-v1/research/verdict.md`) found that
a product's update divides the sum of its per-relation means by the number of active
relations. With facts, the buyers' message gets a mean weight of 0.252 (measured on step 4
run 1). Without facts, it gets 1. So the facts replace purchase evidence instead of adding
to it.

The user approved: "I'm ok for changing the training method for both KG+GNN and LightGCN.
First try Fix 1, build it next. Then run it with and without facts on two seeds."
(2026-12-01). The training-method change (Fix 2) is approved for later. It will apply the
same loss to KG + GNN and LightGCN.

- **Design.** `buyers_full_weight`: z = h + (buyers' mean) + (sum of the fact relations'
  means) / (number of active fact relations). This is one switch off `no_matrices`.
- **Runs.** Plan batch 3, digest `14c31bd8...`, source `1d61ebbc...`,
  `approval-batch-3.json`. Runs 15 and 16 run on `kg_v3` at seeds 42 and 2026. Runs 17
  and 18 are their spares.
- **No-facts side.** On `no_metadata` the design computes exactly `no_matrices`: there are
  no fact relations. `tests/test_round3_buyers_weight.py` checks that the outputs, the
  losses and the trained parameters are identical. So the no-facts twins are step 4 runs 7
  (seed 42, 0.0306) and 17 (seed 2026, 0.0309), and no GPU time is spent repeating them.
- **Bar.** Each seed must beat its step 4 `kg_v3` twin (0.0313 and 0.0310) and its no-facts
  twin. Seed 42 must reach at least 0.0318. The suite passes (1,070 tests).

### Round 3 results (2026-12-01)

Both runs started at once and completed (stopped by patience).

| Seed | `buyers_full_weight` `kg_v3` | step 4 `kg_v3` | No facts (step 4) | Coverage@10 | Selected epoch |
|---|---|---|---|---|---|
| 42 (run 15) | 0.0314 | 0.0313 | 0.0306 | 0.289 (was 0.192) | 43 |
| 2026 (run 16) | 0.0317 | 0.0310 | 0.0309 | 0.182 | 31 |
| Mean | 0.0316 | 0.0312 | 0.0308 | | |

- It is the first design that beats both its `kg_v3` twin and its no-facts twin at every
  seed tested. The facts now add +0.0008 on average, against +0.0005 before.
- Seed 42 misses the 0.0318 screening bar, and the two-seed mean, 0.0316, is below the
  0.0320 target. So it does not meet the acceptance rule on its own.
- Decision: keep `buyers_full_weight` as the base design for Fix 2 (the training-loss
  change), because it is never worse and it repairs a wiring flaw the review measured.

## Round 4: a softmax training loss for KG + GNN and LightGCN (plan, 2026-12-01)

The user approved changing the training method for both models: "I'm ok for changing the
training method for both KG+GNN and LightGCN" (2026-12-01), then "go ahead". All four
reviewers named the shared loss as the likely cap. Every learned model is trained with BPR
and one uniform negative per positive, and every one lands near 0.031.

- **Loss** (`scripts/vectorized_models.py`, `RankingLoss`, `LOSSES`, `ranking_loss`). Each
  positive is ranked against every negative in its batch at once: 1,023 others for KG +
  GNN, 2,047 for LightGCN. The negatives are the trainer's uniform draws, unchanged. A
  negative the user rated in training is masked out. The 1e-5 endpoint penalty is kept.
  - `softmax_dot`: the dot product, temperature 1. Vector length can still carry
    popularity.
  - `softmax_cos`: unit vectors, temperature 0.1, the usual setting in the literature
    (SimGCL, SimpleX, sampled softmax). Scoring then uses unit vectors too.
  - No popularity-weighted negatives. Without a logQ correction they already failed (0.023).
- **Base design.** KG + GNN uses `buyers_full_weight` (round 3). LightGCN keeps its own
  recipe: batch 2048, learning rate 0.001, purchases only, trained by
  `graph_check_run` (`LIGHTGCN_DESIGN`) with the same graph and initial draws as
  `checkpoint_real_data.build`.
- **Screening.** Plan batch 4, seed 42. Run 19 is KG + GNN with `softmax_dot`. Run 20 is KG +
  GNN with `softmax_cos`. Run 21 is LightGCN with `softmax_dot`. Run 22 is LightGCN with
  `softmax_cos`. Runs 23 to 26 are their spares.
- **Fair comparison.** A KG + GNN gain counts only against LightGCN trained with the same
  loss. The BPR results stay on record as the protocol recipe.
- **Next.** The best loss gets seed 2026 for KG + GNN, its no-facts twin and LightGCN.
- **Launch (2026-12-01).** Plan digest `985a1dbe...`, `approval-batch-4.json`. Run 19 was
  launched at 10:43. Run 20 was refused at 10:43:49. Two `kg_v3` bookings at once
  (2 x 10,800 s) plus the 35,671 s already booked would pass the 43,200 s cap. The cap was
  not raised. Runs 20, 21 and 22 launch one at a time after run 19 is collected
  (`run-batch-round4-serial.sh`). The refused attempt's log, `launch-run-20.out`, is kept.
- **Run 19 (KG + GNN, `softmax_dot`, seed 42).** NDCG@10 0.0346, HitRate@10 0.0637,
  CatalogCoverage@10 0.297. It peaked at epoch 15 and stopped by patience at 25 (1,271 s).
  The saved model was reloaded on CPU and re-scored validation. It reproduced the recorded
  metrics exactly (`data/reports/kg-gnn-v3-hillclimb-v1/rescore-run-19.txt`). It is the
  first KG + GNN above KG-only (0.0326). It counts only against LightGCN trained with the
  same loss (run 21).
- **Run 20 (KG + GNN, `softmax_cos`).** NDCG@10 0.0156, coverage 0.991. With unit vectors,
  length can no longer carry popularity, and the ranking loses it, as the earlier
  item-scoring CPU check found. Dropped.
- **Run 21 (LightGCN, `softmax_dot`, seed 42).** NDCG@10 0.0326, HitRate@10 0.0603,
  coverage 0.172. It peaked at epoch 18 (738 s). The loss lifts LightGCN by +0.0013 (from
  0.0313). It lifts KG + GNN by +0.0032 (from 0.0314). With the same loss, KG + GNN leads
  LightGCN by +0.0020 at seed 42.
- **Confirmation, plan batch 5** (digest `e36de41f...`, `approval-batch-5.json`).
  `softmax_dot` only. Runs 27 and 28 are KG + GNN on `kg_v3` at seeds 2026 and 3407. Runs
  29 and 30 are LightGCN at seeds 2026 and 3407. Runs 31 to 33 are the no-facts twin
  (`buyers_full_weight` on `no_metadata`) at seeds 42, 2026 and 3407. Runs 34 to 40 are
  spares. They launch one at a time (`run-batch-round5.sh`), largest bookings first. At about
  36,300 s booked, the last run may hit the 43,200 s cap. If it does, it is refused, and the
  refusal is recorded, not worked around.
- **Run 22 (LightGCN, `softmax_cos`).** NDCG@10 0.0243, coverage 0.993. The cosine loss
  hurts both models, and LightGCN less than KG + GNN. Dropped for both.

### Round 4 confirmation results (2026-12-01)

`softmax_dot`, validation NDCG@10, all ratings:

| Seed | KG + GNN `buyers_full_weight` `kg_v3` | LightGCN | KG + GNN lead | KG + GNN with BPR (step 4) |
|---|---|---|---|---|
| 42 | 0.0346 (run 19) | 0.0326 (run 21) | +0.0020 | 0.0313 |
| 2026 | 0.0345 (run 27) | 0.0331 (run 29) | +0.0014 | 0.0310 |
| 3407 | 0.0344 (run 28) | 0.0340 (run 30) | +0.0004 | 0.0306 |
| Mean | 0.0345 | 0.0332 | +0.0013 | 0.0310 |

- KG + GNN meets the hill-climb target: a three-seed mean of at least 0.0320, with each
  seed above its step 4 twin.
- With the same loss, KG + GNN leads LightGCN at every seed, but the lead shrinks from
  +0.0020 to +0.0004. No paired bootstrap has been run.
- The no-facts twin (runs 31 to 33) was refused at 13:44:55. The ledger held 35,750 s, and
  one `no_metadata` booking of 7,470 s would pass the 43,200 s cap by 20 s. The cap was not
  raised. The facts' share of the gain is not measured yet.
- **Cap raised for the no-facts twin.** The user approved: "yes, i still have plenty quota.
  so you can run three no-facts tests" (2026-12-01). Plan batch 6, cap 51,000 s,
  `approval-batch-6.json`. Runs 41 to 43 repeat refused runs 31 to 33 (seeds 42, 2026 and
  3407). Runs 44 to 46 are spares. They launch one at a time (`run-batch-6.sh`).

### No-facts twin results (2026-12-01)

`softmax_dot`, `buyers_full_weight`, validation NDCG@10 (coverage@10):

| Seed | KG + GNN `kg_v3` | No facts (`no_metadata`) | Facts add | LightGCN |
|---|---|---|---|---|
| 42 | 0.0346 (0.30) | 0.0335 (0.16), run 41 | +0.0011 | 0.0326 (0.17) |
| 2026 | 0.0345 (0.26) | 0.0331 (0.13), run 42 | +0.0014 | 0.0331 (0.17) |
| 3407 | 0.0344 (0.23) | 0.0329 (0.16), run 43 | +0.0015 | 0.0340 (0.21) |
| Mean | 0.0345 | 0.0332 | +0.0013 | 0.0332 |

- With the new loss, the facts help at every seed (+0.0011 to +0.0015). They also widen the
  lists (coverage 0.26 against 0.15). With BPR they added +0.0003 to +0.0007.
- The no-facts GNN ties LightGCN (both 0.0332). So the lead over LightGCN comes from the
  facts.
- Runs 41 and 42 were stuck in Kaggle's queue for about 35 and 40 minutes, and both were
  recovered.
- The ledger stands at 39,082 s of the raised 51,000 s cap.
- Not yet done: a paired bootstrap of the contrasts, a CPU re-score of the confirmation runs
  (only run 19 is re-scored), and any change to the KG + GNN of record, which needs a
  protocol amendment (`AGENTS.md`).
