# Plan: why does KG + GNN overfit after 5 epochs? (3-run check)

> **Document status: current** (labelled 2026-10-31). Still in use. See the [docs index](README.md).

Status: **approved 2026-10-31** ("ok, i approve"). GPU runs still need their own approval.
Earlier status: proposed 2026-10-31. The user agreed to test the cause found in
[`kg-gnn-gap-diagnosis.md`](kg-gnn-gap-diagnosis.md), on a few runs instead of a full
campaign: "ok, I agree to test. But instead run all 20 let test on several run to see how
result changes", then "ok provide me a plan". GPU runs need their own approval.

## Question

KG + GNN peaks at epochs 2 to 9 in all 20 research runs, while LightGCN peaks at 36 to
100. KG + GNN with no product facts sees the same data as LightGCN but scores 0.0190
against 0.0313 (validation, all ratings). Which part of the KG + GNN design causes the
early overfitting and the gap?

Suspects, from the diagnosis (inference, not yet tested): the learned matrices, the
ReLU, and using only the last layer. LightGCN removed exactly these from NGCF (He et al.,
SIGIR 2020, arXiv 2002.02126).

## Runs

Each run removes one more suspect from the **no-facts KG + GNN**. Nothing else changes.

| Run | Learned matrices | ReLU | Output |
|---|---|---|---|
| Baseline (research run 7, done) | yes | yes | last layer |
| A | **no** | yes | last layer |
| B | **no** | **no** | last layer |
| C | **no** | **no** | **mean of layers 0, 1 and 2** |

"No matrices" means each layer adds the node's own vector to the mean of its neighbours'
vectors, with no 64×64 matrix and no bias. In C the output is the average of the starting
embedding and both layers, as LightGCN does.

Fixed for all three, identical to research run 7:

- no-facts graph, all ratings, seed 42, learning rate 0.0005;
- the same starting user and product embeddings as run 7;
- BPR loss, the 1e-5 endpoint penalty, Adam, batch size 1024;
- hiding the batch's own purchases, 2 layers, mean over neighbours;
- validation every epoch, patience 10, at most 100 epochs;
- the model is saved, as in the research runs.

Why the no-facts model: the question is about the model design, so the KG is left out.
Why one seed and one condition: this is a check, not a result. More seeds come only if a
step clearly works.

## How it is judged (fixed before any number exists)

For each run, against run 7 (best epoch 5, NDCG@10 0.01905):

| Question | Measure | "Yes" means |
|---|---|---|
| Does it stop the early overfitting? | best epoch | 30 or later |
| Does it close the gap to LightGCN? | NDCG@10, and the share of the gap closed: (run − 0.0190) / (0.0313 − 0.0190) | paired bootstrap interval against run 7 above zero (1,000 resamples, seed 12345, as in the graph check) |

Reading the result:

- **The first step that says yes** is the main cause.
- **C says no to both:** the cause is something the check does not test (hiding the
  batch's purchases, 2 layers against 3, batch size, neighbour weighting). Stop and
  discuss before any more runs.
- One seed: a best-epoch shift from about 5 to 30 or more is clear; a small score change
  may be chance and is reported as such.

## What this check is not

- **Not a change to the test.** The frozen KG + GNN stays the model the research
  questions test. A, B and C are labelled diagnostic variants, validation only, and are
  never tested.
- **Not a new research question.** It explains the gap for the write-up and future work.
- A version that beats LightGCN would be future work, or a separate labelled model added
  by a protocol amendment before the test. It would not replace KG + GNN.

## Code (worktree, after approval)

1. `scripts/graph_variants.py`: `SchemaHeteroGNN` takes a design option with three
   switches (matrices, ReLU, layer mean). The default must give the current model bit for
   bit; a test compares parameters and one training step with the existing model.
2. The switch-off versions still draw the matrices from the seeded generator and then
   discard them, so the user and product embeddings start identical to run 7. A test
   checks this.
3. A small campaign module like `amazon4u_research_training.py`: 3 planned runs, own
   ledger in `data/reports/kg-gnn-overfit-check-v1/runs/`, own approval.
4. Local checks: full test suite; one CPU epoch of A, B and C on the synthetic data;
   kernels under 1 MB.

## Cost

Measured: the no-facts model takes about 31 s per epoch (run 7). The variants have fewer
operations, so per-epoch time should be similar or lower (guess).

| Case | Epochs per run | GPU time for 3 runs |
|---|---|---|
| Still stops early (about 15 epochs) | 15 | about 40 min |
| Fixed, trains like LightGCN | up to 100 | about 3 hours |

- **Cap: 22,410 s (6.2 hours).** The ledger books 7,470 s per run until it is collected,
  so the cap must hold 3 bookings even though actual use is far lower. This corrects the
  2-hour cap mentioned in chat, which could not book a single run.
- Collected runs count their actual time, as before.

## Order and approvals

| Step | Needs |
|---|---|
| 1. Approve this plan | user approval |
| 2. Code and local checks in a new worktree | covered by step 1 |
| 3. Launch runs A, B and C together, cap 22,410 s | explicit GPU approval |
| 4. Report results here, then decide next steps with the user | none |
| More seeds, the ≥ 4 condition, or any model change | separate approval |

## Progress

**Code (2026-10-31)**, in the `research-training` worktree, not committed. It builds on the
research training code, which is also not committed there yet.

- `scripts/graph_variants.py`: `Design` with three switches and four named designs
  (`frozen`, `no_matrices`, `no_matrices_no_relu`, `lightgcn_like`). The default is the
  frozen model. Without matrices, the matrices are still drawn from the seeded generator
  and discarded, so the embeddings start as in run 7.
- `scripts/graph_check_run.py`: `--design`, recorded in the spec when it is not `frozen`;
  stage `diagnostic`.
- `multiautoresearch/adapters/amazon4u_overfit_check.py`: the 3-run plan, approval and
  ledger.

**Local checks:**

- Full suite: 760 tests OK (6 new).
- The frozen design reproduces the default model's losses and parameters over 2 epochs.
- Every design starts from the frozen model's embeddings, drops exactly the matrices when
  asked, trains, and gives different outputs from the others.
- On synthetic data the run 3 kernel saves its model, and re-scoring it on CPU reproduces
  the recorded metrics exactly.
- Bundles for runs 1 to 3 are built in `data/reports/kg-gnn-overfit-check-v1/bundles/`.
  The kernels are about 682 KB, under Kaggle's 1 MB limit, and differ only in `--design`.

Next: GPU approval for runs 1 to 3 (A, B, C), cap 22,410 s.

**GPU approval and launch (2026-10-31).** After being asked for GPU approval for runs A,
B and C with the 22,410 s cap, the user wrote: "approve". Recorded in
`data/reports/kg-gnn-overfit-check-v1/approval.json`.

- Runs 1 (A) and 2 (B) were accepted by Kaggle.
- **Run 3 (C) was refused at submission:** "Maximum batch GPU session count of 2
  reached". The agent launched all three at once although the account allows two GPU
  sessions; the research training queue already ran two at a time for that reason. Run 3
  never ran. Its failure record is kept and it stays booked at 7,470 s.
- **Run 4 replaces run 3**: the same design (`lightgcn_like`), seed, data and settings.
  It launches when run 1 or 2 is collected, so at most two sessions run. Approval:
  `approval-run-4.json`, quoting the user's approval of C; it binds the new plan digest,
  which now lists run 3 as replaced. The cap is unchanged: once runs 1 and 2 count their
  actual time, run 4's booking fits under 22,410 s.
- This follows the graph check precedent (runs 5 and 6 replaced refused runs 1 and 2) and
  the standing autonomy to re-run an approved check within its existing limits.

**Run 4 launch.** The first attempt was refused by the local budget check before any push
("16008 s booked plus 7470 s exceeds 22410 s"), because the launcher waited for run 1 *or*
run 2 and run 1 still held its full booking. Nothing was sent to Kaggle; the log is kept as
`launch-run-4.budget-refused.out`. The launcher then waited for run 1 and run 4 ran.

## Result (2026-10-31, validation only, seed 42, all ratings)

Paired bootstrap of per-user validation NDCG@10 against research run 7 (the frozen
no-facts KG + GNN), 1,000 resamples, seed 12345. Raw numbers:
`data/reports/kg-gnn-overfit-check-v1/comparison.json`. Ledger: 11,714 of 22,410 s.

| Run | Design | NDCG@10 | Best epoch | Coverage | Difference vs run 7 (95% CI) | Gap to LightGCN closed |
|---|---|---|---|---|---|---|
| run 7 | frozen | 0.01905 | 5 | 1.1% | | |
| 1 (A) | no matrices | **0.03063** | **43** | 27.3% | +0.0116 [+0.0106, +0.0126] | 94% |
| 2 (B) | no matrices, no ReLU | 0.02862 | 17 | 66.3% | +0.0096 [+0.0086, +0.0106] | 78% |
| 4 (C) | no matrices, no ReLU, layer mean | 0.02829 | 26 | 50.8% | +0.0093 [+0.0083, +0.0102] | 75% |

Under the rule fixed before the runs:

- **A says yes to both questions.** Removing the learned matrices moves the best epoch
  from 5 to 43 and closes 94% of the gap to LightGCN (0.0313). The learned matrices are
  the main cause of the early overfitting and of most of the gap.
- **Removing the ReLU as well makes it worse** (B: epoch 17, 0.0286). The ReLU was not
  part of the problem; with no matrices it appears to help.
- **Averaging the layers does not recover it** (C: epoch 26, 0.0283). Using only the last
  layer was not the problem either.
- All three are clearly better than the frozen design (intervals far above zero).

Limits: one seed, one condition, no product facts. The diagnosis guessed rows 1 to 3
together; the data point to row 1 alone. Whether the facts still help a no-matrix
KG + GNN is not tested. Any use of these designs beyond this check needs a decision
with the user; the frozen KG + GNN remains the model in the test line-up.

## Option 2: train the no-matrices KG + GNN (agreed 2026-10-31)

The user chose option 2: "ok, agree with your option 2. you can proceed without plan for
this one (we already have)." Record: `configs/nomatrix-training-amendment.json`.

- **Question:** does the KG still help a KG + GNN about as strong as LightGCN? Beating
  LightGCN is a possible outcome, not the aim.
- **Models:** "KG + GNN (no matrices)" on the extended graph and on the no-facts graph,
  labelled as a design chosen after validation. The frozen KG + GNN is unchanged and stays
  in the test line-up.
- **Runs:** the research training rule. 12 tuning runs (3 learning rates × 2 graphs × 2
  conditions, seed 42), then 8 final runs (seeds 2026 and 3407 at each group's best rate).
- **Cost correction.** The agent first estimated 6 to 8 GPU-hours. Measured epoch times
  (28 s without facts, about 70 s with facts) and the longer training (best epoch 43 in
  run A) put it at about 17 GPU-hours, up to 29 if runs reach 100 epochs (guess). That
  does not fit in one week's Kaggle quota, so the user agreed to two batches: "ok, first
  run batch 1,".
  - Batch 1: the 12 tuning runs, about 10 GPU-hours. Reservation cap 64,800 s (18 h):
    the ledger books each in-flight run in full, so the last launches need about 36,000 s
    of actual use plus two 10,800 s bookings. 18 h is also the worst case if every run
    reaches 100 epochs.
  - Batch 2: the 8 final runs after the weekly quota resets, about 7 GPU-hours. It needs
    its own launch approval.
- **Bookings:** extended-graph runs book 10,800 s (3 h) so a 100-epoch run fits;
  no-facts runs keep 7,470 s. At most two runs at a time.
- Ledger: `data/reports/nomatrix-training-v1/runs/`.

**Batch 2 approval (2026-10-31).** While batch 1 was running, the user wrote: "Hey, Im
going out for several hours. So, when run 12 batch 1 done. Do me a favors, you can start
Batch 2 for me. quota left is 10 hours. which is engouh for Batch 2 to run. Im sure."

- Batch 2 (final runs 13 to 20) starts automatically only if all 12 batch 1 runs are
  collected and none failed. Otherwise it does not start.
- Cap 36,000 s (10 h), the quota the user reported. Each batch is now held to its own
  ledger count (`batch_ledger`), so batch 1's use does not count against batch 2.
- Estimate (guess): 4 extended-graph runs at about 4,000 s and 4 no-facts runs at about
  1,800 s, about 23,000 s (6.5 h). Extended-graph runs go first.

## Option 2 result (2026-10-31, validation only)

All 20 runs completed in two batches; every run saved its model. No run failed or was
retried. Ledgers: batch 1 23,113 of 64,800 s, batch 2 21,597 of 36,000 s (about 12.4
GPU-hours together). Every group picked learning rate 0.0005. Raw numbers:
`data/reports/nomatrix-training-v1/comparison.json`.

Validation NDCG@10, seeds 42 / 2026 / 3407:

| No-matrices KG + GNN | All ratings | Ratings ≥ 4 |
|---|---|---|
| With facts (extended graph) | 0.03070 / 0.03060 / 0.03059, mean **0.03063** | 0.03175 / 0.03191 / 0.03249, mean **0.03205** |
| Without facts | 0.03063 / 0.03088 / 0.03051, mean 0.03067 | 0.03084 / 0.03056 / 0.03099, mean 0.03080 |
| Facts effect (seed-averaged, paired bootstrap 95% CI) | −0.00004 [−0.00066, +0.00055], none | **+0.00125 [+0.00061, +0.00197]**, about +4% |
| LightGCN, mean of 3 seeds | 0.0313 | 0.0317 |
| Frozen KG + GNN, extended graph | 0.0210 | 0.0213 |

Reading (validation only):

- **All ratings:** the facts make no difference to the strong model. Both versions are
  about 2% below LightGCN.
- **Ratings ≥ 4:** the facts help, by more than chance (+4%), and the with-facts model is
  about 1% above LightGCN's mean. Whether that edge over LightGCN is real is not tested
  here: LightGCN's per-user scores were not saved.
- So the earlier "facts help about 10% to 14%" held for the weak frozen model. For a model
  about as strong as LightGCN, the facts help only in the ≥ 4 condition, and by less.
- Best epochs are 31 to 53; the early overfitting does not return with facts.

Limits: validation only, Musical_Instruments only; the design was chosen after seeing
validation results. Test results need the RQ freeze and the test run, each with its own
approval, and a decision on whether this variant joins the test line-up.

## RQ2 preview on validation (2026-11-02)

The user was not satisfied with the small overall effect of the facts and agreed to check
RQ2 on validation before freezing: "ok you can go with B, then A." CPU only, no training,
no test data. Every model was re-scored from its saved model or exact scorer and
reproduced its recorded validation NDCG@10. Learned models use per-user NDCG@10 averaged
over seeds 42, 2026 and 3407. Intervals: paired bootstrap, 1,000 resamples, seed 12345.
Records: `data/reports/rq2-validation-check-v1/` (results, script, logs). The first two
attempts stopped without results: a script bug, then a low-memory stop by the session.

Facts effect (same model with facts minus without), by training purchases:

| Purchases | Old KG + GNN, all | Old KG + GNN, ≥4 | New KG + GNN, all | New KG + GNN, ≥4 |
|---|---|---|---|---|
| 3 | +13%, real | +18%, real | −1%, unclear | **+6%, real** |
| 4–5 | +10%, real | +12%, real | −2%, unclear | +3%, unclear |
| 6–9 | +11%, real | +12%, real | +2%, unclear | +1%, unclear |
| 10+ | +3%, unclear | +11%, real | +3%, unclear | +4%, unclear |

"Real" means the 95% interval excludes zero. New KG + GNN against LightGCN: within ±6% in
every group, no interval excludes zero except all ratings overall (−2%). KG-only is below
Popularity in every group.

Reading (inference): the facts help short-history shoppers most, as RQ2 expects, clearly
for the old model and, with ratings ≥4, for the new one at 3 purchases. These are
validation results on models chosen with validation; the test answers RQ2.

## RQ1 and RQ3 preview on validation (2026-11-02)

The user agreed to write the RQ1 and RQ3 counting code and test it on validation ("Ok you
can start step 1"). CPU only, no test data. Counting rules: `scripts/rq_behaviour.py`
(definitions from `docs/research-questions.md`). On the training-data benchmark it
reproduces the agreed numbers exactly: 19.1% and 33.2% same type, 13,016 loyal shoppers,
22.2% next purchase from a past brand. Every model reproduced its recorded validation
metrics. Records: `data/reports/rq13-validation-check-v1/`. Shares are over each top-10;
learned models are averaged over 3 seeds.

| Model | Same type, all / ≥4 | Past brand, loyal 2+ (all) | Past brand, others (all) |
|---|---|---|---|
| Actual next purchase | 21.5% / 21.7% | 20.8% | 10.0% |
| Popularity | 9.2% / 9.7% | 9.6% | 4.8% |
| KG-only | 86.7% / 86.2% | 94.4% | 74.8% |
| LightGCN | 24.3% / 23.2% | 19.5% | 9.3% |
| KG + GNN | 19.7% / 20.4% | 15.9% | 7.7% |
| KG + GNN, no facts | 13.5% / 13.7% | 11.3% | 5.5% |
| New KG + GNN | 31.6% / 31.3% | 31.0% | 15.2% |
| New KG + GNN, no facts | 23.1% / 22.1% | 18.8% | 8.9% |

Reading (inference): the facts push both KG + GNN models toward the user's past types and
brands (+6 to +9 points same type, +5 to +12 points past brand). The new KG + GNN
overshoots the actual rates; KG-only recommends almost only past types and brands. Every
learned model recommends past brands about twice as often to loyal shoppers, as actual
shoppers do, including LightGCN, which has no KG. No intervals yet; the test adds them.
