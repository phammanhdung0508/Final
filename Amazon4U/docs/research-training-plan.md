# Plan: train the research KG + GNN models (Musical_Instruments)

> **Document status: current** (labelled 2026-10-30). Still in use. See the [docs index](README.md).

Status: **approved 2026-10-30.** The user asked: "ok provide me training plan", then
approved: "1. ok, the plan ok. 2. \"Can I combine last time's code into the main project\"
yes you can." The approval covers the plan, the 4 rule changes and the merge of
`kg-gnn-graph-check`. It does not cover GPU runs, which need their own approval naming
the runs and the cap.

## Why training is needed

The research questions ([`research-questions.md`](research-questions.md)) need two KG + GNN
models that do not exist as saved models yet:

| Model | Needed for | Why it must be trained |
|---|---|---|
| KG + GNN on the extended graph | every question; it is the research KG model | Graph-check runs 5 and 6 saved scores, not models |
| KG + GNN with no product facts | main question, part (a) | Graph-check runs 3 and 4 saved scores, not models |

The other models are ready and need no training:

| Model | State |
|---|---|
| Popularity | scored on CPU, no training |
| LightGCN | trained in the `training-mi-v1` campaign, 3 seeds, models saved |
| KG-only on the extended graph | scored on CPU, no training (validation 0.0067) |

The KG + GNN models on the basic graph (`training-mi-v1` runs 7 to 12 and 17 to 20) stay
saved as history. They are not part of the test line-up, because the extended graph
replaced the basic graph on 2026-10-30.

## The runs

The new models follow the same rules the other learned models followed
([`musical-instruments-training-settings.md`](musical-instruments-training-settings.md)):

1. **Tuning.** Try 3 learning rates (0.0005, 0.001, 0.002) with seed 42, in both conditions
   (all ratings, ratings of 4 or more).
2. **Pick.** For each model and condition, keep the learning rate with the best validation
   NDCG@10. Exact ties go to the earliest in 0.0005, 0.001, 0.002.
3. **Final.** Train the picked learning rate with seeds 2026 and 3407. The tuning run at
   the picked rate counts as seed 42.

Every run saves its best model (`final.a4ucp`), as the `training-mi-v1` runs did.

| Part | Runs |
|---|---|
| Tuning: 3 learning rates × 2 models × 2 conditions, seed 42 | 12 |
| Final: seeds 2026 and 3407 × 2 models × 2 conditions | 8 |
| **Total** | **20** |

Example: the extended graph, all ratings, gets 3 tuning runs. If 0.0005 scores best, it
then gets 2 more runs at 0.0005 with seeds 2026 and 3407. That gives 3 saved models
(seeds 42, 2026, 3407) for the test.

### Why tune instead of reusing 0.001

The graph-check runs borrowed 0.001, the rate picked for the basic graph. LightGCN and
the basic-graph KG + GNN each chose their rate from 3 tries. Giving the new models one
borrowed rate would make the comparison uneven, which is the concern the user raised
about the graph-check result. Tuning removes that doubt for 8 extra runs.

On the basic graph the 3 rates scored within 0.0013 of each other (0.0213, 0.0214,
0.0201, all ratings), so tuning is likely to change the result only a little (guess).

### What does not change

The model design, the loss, the 100-epoch limit, early stopping (patience 10) and the
checkpoint rules stay frozen. The models peak at epochs 3 to 5 and then overfit. Changing
the design to fix that, such as weighting relations differently, would redesign KG + GNN
after seeing validation results, and LightGCN got no such second chance. It stays future
work.

## Cost

Measured GPU time per run (graph check, learning rate 0.001):

| Model | Runs measured | GPU seconds per run |
|---|---|---|
| Extended graph | runs 5, 6 | 1,425 and 1,168 |
| No facts | runs 3, 4 | 715 and 658 |

On the basic graph, rate 0.0005 took about 25% longer than 0.001 (1,385 s against 1,127 s).

Estimate (guess, from the numbers above): 10 extended-graph runs at about 1,400 s plus 10
no-facts runs at about 750 s, so about 21,500 s, or **about 6 GPU-hours**.

- **Proposed cap: 12 GPU-hours** for this campaign, twice the estimate, in its own ledger.
- The ledger books 7,470 s per run until it is collected, then counts the actual time.
  So about 5 runs can be in flight at once; the rest wait for collection.
- The Kaggle quota is about 30 GPU-hours a week, so this fits in one week.

## Rule changes to record first

One protocol amendment, appended, before any GPU run. Frozen files are not edited.

1. The research KG is the extended graph (KG-v2 + C) for KG-only and KG + GNN. Agreed
   2026-10-30.
2. The test line-up adds KG + GNN with no product facts, for part (a) of the main question.
3. Both new models use the frozen tuning rule above.
4. The basic-graph KG + GNN models stay saved as history and are not tested.

Freezing the research questions themselves is a separate step, after training and before
the test run.

## Work, in order

| Step | What | Where | Needs |
|---|---|---|---|
| 1 | Approve this plan | | done 2026-10-30 |
| 2 | Record the amendment (doc and config) | main, docs only | done: `configs/research-training-amendment.json` |
| 3 | Merge `kg-gnn-graph-check` into master | git | done 2026-10-30, merge commit db6261e, 747 tests OK |
| 4 | Code: the new runs save their models and follow the tuning and final rule, with their own ledger | new worktree | step 3 |
| 5 | Local checks, CPU only (below) | worktree | step 4 |
| 6 | Launch the 12 tuning runs | Kaggle GPU | GPU approval naming the runs and cap |
| 7 | Launch the 8 final runs once each group's tuning is collected | Kaggle GPU | covered by the step 6 approval, if the user agrees |
| 8 | Report validation results for all 3 seeds | docs | |
| 9 | Freeze the research questions, then the test run | | separate approvals |

Local checks before any GPU run:

- the full test suite passes;
- a one-epoch smoke run on a small slice saves a model, and re-scoring that model on CPU
  gives the same validation score the run recorded;
- the extended graph and no-facts graph are byte-identical to the ones runs 3 to 6 used.

Outside check after the GPU runs: the new seed-42 run at 0.001 should match graph-check
run 5 or 6 in the same cell (0.020692 or 0.021699). GPU arithmetic may differ slightly,
so a small gap is reported, not treated as a failure.

## Approvals needed

| Item | Needs |
|---|---|
| This plan and the 4 rule changes | user approval |
| Merge `kg-gnn-graph-check` | user approval |
| 20 GPU runs, 12 GPU-hour cap | explicit GPU approval |
| Commit | user request |
| Test run | separate approval, after the questions are frozen |

## Progress

**GPU approval (2026-10-30).** After being told the remaining step was GPU approval for the
20 runs under the 12 GPU-hour cap, the user wrote: "approval you can start training now".
Recorded in `data/reports/research-training-v1/approval.json`, bound to the plan digest,
the source bundle, both private datasets, the graph facts manifest and the 43,200 s cap.

**Code** (worktree `research-training`, not committed):

- `scripts/graph_check_run.py`: optional `--stage` in the spec and `--model-out`, which
  saves the selected epoch's parameters as `best_model.pt` and records its SHA-256 in the
  result; `rescore()` reloads a saved model on CPU and must reproduce the recorded metrics.
- `multiautoresearch/adapters/amazon4u_research_training.py`: the 20-run plan, the final
  rule, the approval and the ledger in `data/reports/research-training-v1/runs/`.
- `amazon4u_graph_check.py`: bundle writing shared by both campaigns; collection checks
  the saved model when a bundle says it saves one. Graph-check behaviour is unchanged.

**Local checks:**

- Full suite: 754 tests OK (7 new).
- On synthetic data the kernels save the model, and re-scoring it on CPU reproduces the
  recorded metrics exactly. A missing or swapped model file is refused at collection.
- The four real graphs rebuilt by the new code match runs 3 to 6 exactly (node and edge
  counts per type).
- Tuning kernels are 679 KB, under Kaggle's 1 MB limit.

**Launch.** Runs go 2 at a time, as in the `training-mi-v1` campaign. Final runs are built
only after their group's 3 tuning runs are collected. The queue stops launching if any run
fails; no run is retried.

## Result (2026-10-31, validation only)

All 20 runs completed on 2026-10-30 to 31 and every run saved its model. Ledger: 21,005 of
43,200 s. No run failed or was retried. Records: `data/reports/research-training-v1/runs/`.

The four seed-42 runs at 0.001 reproduced graph-check runs 5, 6, 3 and 4 exactly
(0.020692, 0.021699, 0.018299, 0.018890).

Selected learning rates and validation NDCG@10 over seeds 42, 2026 and 3407:

| Model | Condition | Rate | Seeds 42 / 2026 / 3407 | Mean (sd) |
|---|---|---|---|---|
| KG + GNN, extended graph | all ratings | 0.0005 | 0.02123 / 0.02050 / 0.02127 | 0.02100 (0.00043) |
| KG + GNN, extended graph | rating ≥ 4 | 0.001 | 0.02170 / 0.02154 / 0.02064 | 0.02129 (0.00057) |
| KG + GNN, no facts | all ratings | 0.0005 | 0.01905 / 0.01896 / 0.01909 | 0.01903 (0.00007) |
| KG + GNN, no facts | rating ≥ 4 | 0.001 | 0.01889 / 0.01854 / 0.01866 | 0.01869 (0.00018) |

On validation the facts add about 0.0020 and 0.0026 NDCG@10 (about 10% and 14%), larger
than the seed spread. Test results do not exist yet. The next steps are freezing the
research questions and the test run, each with its own approval.
