# Two fixes for the KG + GNN popularity bias: a diagnostic (plan, 2026-11-29)

> **Status: approved (9 runs, 3 seeds, plus run 10 repeating run 4), running since 2026-11-29 18:40.** A diagnostic, not a model of record. Validation only.
> The test split is never loaded. Follows `docs/kg-gnn-v3-why.md`.

## Question

`docs/kg-gnn-v3-why.md` found that KG + GNN ranks almost only popular products
(CatalogCoverage@10 0.10 to 0.19, against 0.81 for KG-only), and that the facts help it
by about 23% once popular products are taken out of the ranking. The leading guess was
that uniform negatives teach the model to score low-buyer products low, because they
appear in training mostly as negatives.

If that is the cause, sampling negatives in proportion to popularity should (a) widen
the GNN's lists and (b) let the facts show in the full ranking, so KG + GNN minus its
no-facts twin grows past the +0.0003 of step 4.

## Approval

The agent proposed: "Retrain one seed with a fix for reason 1 or reason 2 and see
whether the score goes up. That needs GPU time and your approval." The user replied
"Approval." on 2026-11-29. The agent first read that as reason 1 only, one seed and two
runs. The user then asked "Can we do both? reason 2 tested and 3 seeds?" and, after the
agent gave the 9 runs and a 43,200 s cap, replied "yes" (2026-11-29). The two-run reading
is superseded.

## Runs

All ratings, learning rate 0.0005, `no_matrices`, seeds 42, 2026 and 3407. Each fix is
tested on its own, never both together. One batch, cap 43,200 GPU-seconds. The agent's
estimate is about 22,000 s, from step 4's run times; the cap covers each run's full booking
until it is collected.

| Runs | Graph | Fix | Booking each |
|---|---|---|---|
| 1-3 | `kg_v3` | Reason 1: popularity-weighted negatives | 10,800 s |
| 4-6 | `no_metadata` | Reason 1: popularity-weighted negatives | 7,470 s |
| 7-9 | `kg_v3` | Reason 2: penalty on the fact tables | 10,800 s |

Everything else is as in step 4. The step 4 twins, which are the same apart from the fix,
are runs 1, 13 and 14 (`kg_v3`) and 7, 17 and 18 (`no_metadata`).

**Reason 1, negatives.** Each training positive still gets one negative from the user's
eligible pool (warm products the user has not rated). Product *i* is drawn with weight
`round(1000 * buyers_i ** 0.75)`, where `buyers_i` is its condition-positive training
buyers. The 0.75 power is the usual choice for popularity-weighted negatives. It is fixed
here, not tuned. Draws use the run's private negative stream, so the run is reproducible.

**Reason 2, fact penalty.** Each batch adds `0.0015 x` the mean squared row norm over every
fact table (category, brand, attribute, family). The strength was set once, not tuned. In
step 4 run 1's saved model, the mean squared fact-row norm is 2.54 and the loss at the
selected epoch is 0.0526, so the penalty would be about 7% of the loss. The no-facts graph
has no fact tables, so reason 2 needs no no-facts runs. Its comparison is step 4's no-facts
runs.

## Readout (validation, all ratings)

- NDCG@10, HitRate@10 and CatalogCoverage@10 against the step 4 twins.
- Facts effect with reason 1: runs 1-3 minus runs 4-6, against step 4's +0.0003.
- Each fix against its step 4 twins: runs 1-3 and 7-9 against step 4 runs 1, 13 and 14.
- The paired bootstrap follows the protocol: 10,000 resamples, seed 12345.
- The low-buyer ranking from `docs/kg-gnn-v3-why.md` check 1, on every saved model.
- A diagnostic, not a result of record. Any change to the
  KG + GNN of record needs its own plan and approval.

## Implementation and launch (2026-11-29)

Branch `step4-negatives` (worktree `.worktrees/step4-negatives`, from `c9ca468`, not yet
committed):

- `scripts/vector_trainer.py`: `negative_weights`, an exact weighted draw over each user's
  eligible pool, using one draw from the run's negative stream mapped through prefix sums.
- `scripts/graph_variants.py`: `SchemaHeteroGNN(fact_penalty=...)`.
- `scripts/graph_check_run.py`: `--negatives`, `--fact-penalty`, and a refusal to combine them.
- `multiautoresearch/adapters/amazon4u_kg_gnn_v3_fixes.py`: the 9-run plan, approval, launch
  and recover.
- 25 new tests. The full suite passes with 1,020 tests. Uniform draws are byte-identical to
  `c9ca468` (a digest of the sampled triples matches the master code).

On the real counts, the weights add up to 172,357,041, well under the RNG's limit.
Products with fewer than 10 buyers make up 60% of uniform negatives, 30% of weighted
negatives and 20% of positives.

Bundles, approval and ledger are in `data/reports/kg-gnn-v3-negatives-v1/`, with plan
digest `8f9a716a...` and source bundle `278690fe...`, built from the uncommitted worktree. The
approval binds the source digest, so any later code change is refused at launch.
`run-batch.sh` runs two lanes. A run given up in the queue gets a recover watcher, and any
other failure stops new launches.

## Queue problems (2026-11-29)

- Run 1 was collected at 18:56.
- Runs 2 and 3 stayed `QUEUED` past the 30-minute limit, so each was given up and gets a
  recover watcher. Neither has trained yet.
- Run 4's push was refused: "Maximum batch GPU session count of 2 reached." Runs that are
  still queued count toward Kaggle's two-session limit, so `run-batch.sh` launched the next
  run too early. That was a script mistake. Run 4 never reached Kaggle. Its 7,470 s
  booking stays in the ledger.
- `run-batch-v2.sh` now makes a lane wait for its stuck run's watcher before launching the
  next run. `resume-after-stuck.sh` starts it for runs 5 to 9 once runs 2 and 3 are both
  recovered.
- The plan again had no spare run numbers (the `docs/kaggle-stuck-queue.md` lesson the agent
  missed in step 4), so run 4 could not be repeated without a plan change and the user's
  approval.

## Run 10 repeats run 4 (2026-11-29)

The user approved: "add run 10 to repeat run 4". Run 10 has run 4's spec (`no_metadata`,
reason 1, seed 42). The cap stays 43,200 GPU-seconds, and run 4's booking still counts
toward it.

- The adapter adds `RUNS[10] = RUNS[4]`, which changes the plan digest to `3d840bdd...`.
  Runs 1 to 9 keep their old bundles and `approval.json`, and both still match.
- Run 10's bundle has source digest `0d1baa42...`. Its packed files are byte-identical to
  run 4's, except for `tests/test_amazon4u_kg_gnn_v3_fixes.py`.
- `approval-run-10.json` binds the new plan and source digests and quotes the user. A dry
  check passed: the adapter accepts it for run 10, and refuses run 10 under the old
  approval.
- `resume-after-stuck-v2.sh` replaces `resume-after-stuck.sh`, which was stopped before it
  launched anything. Once runs 2 and 3 are recovered, it runs `run-batch-v3.sh` for runs 5
  to 10.

## Results and why both fixes failed (2026-11-30)

All 9 runs that ran completed (runs 1-3 and 5-10). Validation NDCG@10, all ratings, mean of
three seeds:

| Group | NDCG@10 | Step 4 twin |
|---|---|---|
| Reason 1 (popularity negatives), `kg_v3` (runs 1, 2, 3) | 0.0228 | 0.0310 |
| Reason 1, `no_metadata` (runs 10, 5, 6) | 0.0269 | 0.0307 |
| Reason 2 (fact penalty), `kg_v3` (runs 7, 8, 9) | 0.0310 | 0.0310 |

The user asked why. Four read-only reviewers (Opus, Fable, Sonnet, Haiku) worked from the
saved results and code, with scripts and outputs in `data/reports/kg-gnn-v3-fixes-why-v1/`.
No model was loaded and the test split was not read. Findings at least three of them
measured, rechecked by the agent where noted:

- **No bug in reason 1.** The weighted draw matches a brute-force sampler on 120k to 400k
  real-data draws (four reviewers). Weights line up with the trainer's items, because both
  come from the same `vg.products`. The weight sum is 172,357,041.
- **Reason 1 widened the lists, as predicted.** The narrower selected lists come from
  selecting an earlier epoch. At the same epoch, coverage is 4 to 5 times step 4's (agent
  recheck, run 1 against step 4 run 1: epoch 7 0.084 against 0.017, epoch 15 0.224 against
  0.042). The readout above compares selected epochs, which reads the coverage direction
  backwards.
- **The NDCG loss is real.** NDCG peaks at epochs 7 to 11, then falls while the loss keeps
  falling, and step 4 keeps climbing (agent recheck: epoch 15 0.0216 against 0.0280). Early
  stopping picks the peak but does not cause the low level. Hits fall in every buyer group,
  the tail included. Run 1 against step 4 run 1, 200+ / 50-199 / 10-49 / 1-9 buyers:
  1,696 / 637 / 108 / 11 against 2,126 / 877 / 306 / 19.
- **Likely mechanism (inferred).** Positives follow buyers. Weighted negatives follow
  buyers^0.75, so BPR can barely use popularity, which supplies most validation hits. The
  validation targets are not more popular than the training positives (13.4% against 13.6%
  on products with 200+ buyers). The tail failure looks like missing signal, not
  negative sampling.
- **Facts turn harmful under reason 1.** `kg_v3` is below `no_metadata` at every epoch from
  epoch 5 on, by about -0.003 to -0.004. The loss falls on popular targets, so the facts
  spend top-10 slots on mid-tail products. Mechanism untested.
- **The fact penalty was paid but aimed at the wrong place.** Its share of the loss grows
  from 0.1% at epoch 1 to 5% at epoch 53. The agent's earlier "0.1% at every epoch" was
  wrong. NDCG matches the twin within 0.0003 at every epoch. In `no_matrices`, each fact
  node's layer-0 output is its own row plus the mean of its member products' free ID
  vectors, and the penalty touches only the row (agent recheck of
  `graph_variants.py forward`). The `.mean()` over 5,149 rows also makes the per-row pull
  tiny, and the 12 family rows get 0.2% of it.

What this means for `docs/kg-gnn-v3-why.md`:

- Cause 1 (uniform negatives bury low-buyer products) explains the narrow lists but not the
  NDCG gap.
- Cause 2 (fact tables as group popularity offsets) is not ruled out, because the penalty
  missed the path.
- Cause 3 (product ID vectors stand in for facts) is still untested.

Next checks proposed, agent recommendation, not agreed: CPU only, on the saved models, which
needs free memory and the user's OK.

- Zero the fact rows, then separately drop the fact edges, and re-score run 7 and step 4 run 1.
- Split product vectors into ID, purchase and fact parts against popularity.

## CPU checks on the saved models (2026-11-30)

The user approved both proposed checks ("ok, run the two checks"). Script:
`data/reports/kg-gnn-v3-fixes-why-v1/lead/fact_paths.py`, with one JSON per model beside it.
Validation only, CPU, test split not loaded. Every model first reproduced its recorded
validation result exactly. In check 2, the parts add up to the model's product vectors.

**Check 1, which fact path matters.** NDCG@10 after each change:

| Model | As trained | Fact rows zeroed | Product -> fact edges cut | All fact edges cut |
|---|---|---|---|---|
| Step 4 run 1 (`kg_v3`) | 0.0313 | 0.0008 | 0.0299 | 0.0067 |
| Fix run 7 (penalty) | 0.0313 | 0.0010 | 0.0299 | 0.0072 |
| Fix run 1 (reason 1) | 0.0231 | 0.0050 | 0.0226 | 0.0180 |

The fact signal travels through the fact tables' own vectors. The path through averaged
product vectors is worth only about 0.0014. This refutes the reviewers' "penalty misses the
path" explanation, which the agent had also accepted. The penalty hit the right tables.
It shrank them by about 25% and did not change the ranking (a measurement). Zeroing a table
is outside what the model saw in training, so the collapse is an upper bound on what the
model relies on, not a clean effect size.

**Check 2, where popularity sits.** Slope of the user-independent score (mean user vector .
product part) on log(1 + training buyers), and each part's share:

| Model | Slope | Layer-0 product state | Buyers' messages | Fact messages |
|---|---|---|---|---|
| Step 4 run 7 (`no_metadata`) | 1.45 | 66% | 34% | none |
| Step 4 run 1 (`kg_v3`) | 1.41 | 82% | 6% | 12% |
| Fix run 7 (penalty) | 1.40 | 82% | 6% | 13% |
| Fix run 1 (reason 1) | 0.28 | 75% | 6% | 19% |
| Fix run 10 (reason 1, no facts) | 0.36 | 65% | 35% | none |

- With or without facts, the score has the same popularity slope (1.41 against 1.45). Facts
  carry only 12% of it. Most of it sits in the product's layer-0 state, which mixes the
  product's own ID vector with first-hop messages. So the facts are not the main source of
  the popularity bias. That weakens cause 2.
- Reason 1 cut the popularity slope about 5 times (1.41 to 0.28), and NDCG fell from 0.0313
  to 0.0231. This confirms the reviewers' mechanism: popularity earns most of the hits, and
  removing it costs more than it gains.
- Inferred: the GNN uses the facts as the carrier for the same purchase and popularity
  pattern that a no-facts model learns with ID vectors. So taking the facts away from a
  trained model breaks it, while a model trained without facts does as well.
