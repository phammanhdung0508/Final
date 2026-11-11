# Plan: Attention KG + GNN (labelled variant, Musical_Instruments, validation)

> **Document status: current** (labelled 2026-11-09). Still in use. See the [docs index](README.md).

Status: **approved 2026-11-09** (code and local CPU checks only). The user agreed to explore
"GraphSAGE-style + attention" (add attention to our model, not switch to KGAT): "Alright,
it's a convince me." and "ok move on attention variant". The user then approved the plan
with the agent's recommendations: "let go with your calls". That means option **B**
(node-aware attention) and no retraining of the no-facts twin, if the equality test passes.
The GPU runs still need a separate approval naming the runs and the cap.

## Question

Our KG + GNN treats every relation as equally important. When a product's profile is
built, its buyers, its category, its brand, its attributes and its instrument family each
count the same. If the model can **learn how much to trust each kind of link**, does it
recommend better than the New KG + GNN and LightGCN?

This stays inside the main question and RQ1 to RQ3 ([`research-questions.md`](research-questions.md)).
It adds no new research question.

## What changes in the model

The base is the **New KG + GNN** (`no_matrices` design in `scripts/graph_variants.py`), the
best KG model so far. Everything else stays the same: graph, masking, loss, endpoint
penalty, optimiser, patience, batch size, seeds.

Today, for each node and layer:

```
message = average over active relations of (average of neighbours in that relation)
```

With attention:

```
message = weighted sum over active relations of (average of neighbours in that relation)
weights = softmax over the node's active relations of a learned score
```

Two ways to compute the score (the user picks one):

| Option | Score | Learns | Extra parameters |
|---|---|---|---|
| **A. Relation weights** | one learned number per layer, node type and relation | "for products, buyers matter 60%, brand 15%…", the same for every product | 28 numbers (14 relations × 2 layers) |
| **B. Node-aware attention** (HAN-style) | `q_t · tanh(W_t · m_r + b_t)` from the node's own relation summary `m_r` | the weights can differ per product, e.g. a product with few buyers can lean on its facts | about 2 × 6 × (64 × 64 + 128), about 51,000 |

Recommendation: **B**. It is the version that can "let the model choose" per product,
which links to RQ2 (few purchases). If the best weights are the same for every product, B
can learn that too.

### Where attention can act

| Node type | Incoming relations | Effect of attention |
|---|---|---|
| Product | buyers (`rated`), category, brand, attribute, family, served family | **the main effect** |
| User | products bought (`rated_by`) only | none: one relation, weight is always 1 |
| Category, Brand, Attribute, Family | products, plus the category tree for categories | small |

Users only receive facts through products at layer 2, so a better product profile is
the only route for attention to help.

### Built-in safety properties (tested before any GPU run)

1. **Starts as the New KG + GNN.** Scores start at zero, so the first weights are equal and
   the first forward pass equals the `no_matrices` model up to float rounding (tested at
   1e-6). The ID embeddings are bit-identical.
2. **No facts gives the same model.** In the no-facts graph each product has one
   relation, so attention changes nothing. The **no-facts twin does not need retraining**:
   the existing New KG + GNN no facts runs are its control. A test checks this equality.
3. Masking, endpoint penalty and supervision checks are unchanged. Attention parameters get
   no weight decay, as with the frozen model's matrices.

## Runs (validation only)

Same layout as the no-matrices batch, with the facts graph only:

| Stage | Runs | Settings |
|---|---|---|
| Learning-rate tuning | 6 | 0.0005, 0.001, 0.002 × all ratings / ratings 4+, seed 42 |
| Final seeds | 4 | the chosen rate × 2 conditions × seeds 2026, 3407 |

10 runs. Learning rate chosen by validation NDCG@10 per condition, as before.

**Cost (estimate).** The 20 no-matrices runs used 10.8 GPU hours (measured from their run
files), about 0.54 hours each. Attention adds some work per epoch. Estimate: 6 to 8 GPU
hours for 10 runs. Cap requested: **10 GPU hours**.

## How it is judged (fixed before any number exists)

All on validation, seed-averaged, with the existing paired bootstrap (10,000 resamples,
seed 12345, 95% intervals):

| Comparison | Clear win means |
|---|---|
| Attention − New KG + GNN | interval above zero |
| Attention − LightGCN | interval above zero |
| Attention − New KG + GNN no facts (the facts effect) | interval above zero |
| RQ2 groups (3, 4–5, 6–9, 10+ purchases) for the three rows above | interval above zero in that group |

Also reported, to learn **what** the model chose:

- the average attention weight per relation, per layer, for products;
- the same split by how many buyers a product has (few vs many);
- RQ1 and RQ3 shares on validation, against real behaviour.

## Limits (stated now)

- **Validation only.** The Musical_Instruments test split is used up. Any result is
  exploratory, not a final claim. Confirming it would need a new frozen plan, for example
  on another category, and that is a separate decision.
- The KG is shallow (star-shaped, few fact-to-fact links). Attention can only reweight
  links that exist. It may not help; that is a guess, and the runs decide.
- No result here changes the frozen v2.2.0 results.

## Code (worktree, after approval)

1. `scripts/graph_variants.py`: add an `attention` option to `Design` and a new design
   `no_matrices_attention`. Existing designs unchanged.
2. Save the learned attention summary in each run's `result.json`.
3. Tests: equality at start (property 1), no-facts equality (property 2), masking still
   applied, finite gradients for attention parameters, existing tests unchanged.
4. Local CPU smoke run on a small fixture.
5. MLflow importer: a new profile so the batch appears in the dashboard as
   **Attention KG + GNN**.

## Order and approvals

| Call | Decision (2026-11-09) |
|---|---|
| Approve this plan | Approved |
| Option A or B | **B** approved |
| Skip retraining the no-facts twin (use existing runs, proven by test) | Approved, conditional on the test |
| 10 GPU runs, cap 10 GPU hours | **Approved 2026-11-10**: "Run all 10 on Kaggle. And dont worry it have full 30hr this week". Covers the 6 tuning runs, then the 4 seed runs at the chosen rate, run unattended while the user sleeps. Cap 10 GPU hours. |
| Merge into main | Not yet asked; waits for the user |

## Progress

**2026-11-10 (overnight, agent).**

- Code and tests done in worktree `attention-variant` (not merged): `scripts/graph_variants.py`
  (`no_matrices_attention`), `scripts/graph_check_run.py` (records the selected epoch's
  attention weights), `multiautoresearch/adapters/amazon4u_attention_training.py`, and
  tests `tests/test_attention_variant.py` (8) and `tests/test_amazon4u_attention_training.py`
  (4). Full suite: 784 tests OK. Two deliberate breakages were each caught by the tests.
  The no-facts equality test passed, so the no-facts twin is not retrained.
- Measured: attention is 2.4x slower per CPU forward and backward pass (synthetic graph).
  Booking raised to 18,000 s per run and the cap to 72,000 s (20 h) inside the user's stated
  30 h quota; recorded in `configs/attention-training-amendment.json`.
- Launch: runs 1 and 4 were pushed. For both, the Kaggle CLI returned "Kernel push error:
  The operation was canceled", so the launcher recorded a failure at the receipt stage
  (`data/reports/attention-training-v1/runs/run-1.failure.json`, `run-4.failure.json`).
  **But Kaggle accepted both pushes**: `kaggle kernels status` showed run 1 QUEUED and run 4
  RUNNING. The driver stopped as designed and launched nothing else (runs 2, 5, 3, 6 and
  7 to 10 not pushed).
- Not done, by rule: no re-push (the launcher prohibits it after an unknown submission),
  and no manual collection of runs 1 and 4 outside the launcher's checks. Both need the
  user's decision.

**2026-11-10 (day, agent; user approved "yes please").** Decisions on the two runs:

| Run | Kaggle state | Decision | Outcome |
|---|---|---|---|
| 4 | COMPLETE | Recover: adopt version 1, then the launch's own wait, download and collection checks; no push | Collected (`runs/run-4/`, `run-4.recovery.json`). CPU re-score reproduced validation NDCG@10 0.03131509 exactly (`run-4.rescore.json`). 3,265 GPU s used |
| 1 | QUEUED for about 20 h, never started | Leave recorded as failed; repeat its settings as run 11 under a new kernel (`amazon4u-attention-train-run-11-ef1fa8b0`) | Pending |

- Launcher fix (worktree): when CLI 2.2.5 prints "Kernel push error: The operation was
  canceled.", the transport asks Kaggle for version 1 of the fresh kernel (3 tries, 20 s
  apart). If Kaggle shows it, the push counts as acknowledged (`acknowledged_by:
  status_after_canceled_push`); if not, the run fails as a submission unknown, still with no
  re-push. New `recover` command for runs that already failed this way: it needs the run's
  reservation and its receipt-stage canceled-push failure for the same bundle and approval,
  keeps both files unchanged, and runs once. Tests: 2 transport and 4 attention training
  tests; full suite 793 OK; a deliberate breakage of the recovery guard was caught.
- Run 11 and final runs 7 to 10 are built from the fixed sources: only `tests/` changed and
  `scripts/` are byte-identical, so they need `approval-2.json` (quotes "yes please"). Runs 2,
  3, 5 and 6 keep their original bundles and `approval.json`.
- Budget: the ledger still books run 1's 18,000 s because its kernel may yet start. With run
  4 at 3,265 s, the cap of 72,000 s allows only one run at a time, so the rest run
  sequentially in the order 11, 2, 3, 7, 8, 5, 6, 9, 10, each re-scored on CPU before the next.
  If the cap refuses a late run, the driver stops before reserving it.
- Run 1's kernel is still queued on Kaggle. The CLI has no cancel, only delete; it is left
  as it is unless the user decides otherwise.
- 2026-11-10 05:40 UTC, user: "delete run 1". Run 1's kernel
  (`dungsunf/amazon4u-attention-train-run-1-ef1fa8b0`, still QUEUED, never started) was
  deleted on Kaggle; status now reports it as not accessible. Local records
  (`run-1.reserved.json`, `run-1.failure.json`, bundle) are kept unchanged. The ledger
  still books its 18,000 s, so the cap stays conservative.

**2026-11-10 08:53 UTC, all runs collected.** Runs 2 to 11 (run 1 has no result): 10 of 10
planned settings, each re-scored on CPU to exactly its recorded validation NDCG@10
(`runs/run-N.rescore.json`). GPU used: 48,674 s booked in the ledger, which still counts run
1's 18,000 s, so about 30,700 s (8.5 h) actually used. Picked learning rate: 0.0005 in both
conditions. Seeds used: all ratings runs 11, 7, 8; ratings 4+ runs 4, 10, 9.

MLflow: the 10 runs are imported as model "Attention KG + GNN" (batch `attention-training-v1`,
importer profile added in the worktree's `scripts/mlflow_import.py`, kept out of the default
import; 25 importer tests OK). Repeat import skipped all 10, default import skipped all 64.
`scripts/verify_mlflow_dashboard.py` now reports "expected 64 stored runs, got 74": it checks
only the original 64 and is not changed.

## Result (validation only, exploratory)

Script and outputs: `data/reports/attention-validation-check-v1/`. Every learned model
re-scored exactly; per-user NDCG@10 averaged over 3 seeds; paired bootstrap 10,000 resamples,
seed 12345, 95% intervals. Clear win means the interval is above zero.

Overall NDCG@10 (mean difference, 95% interval):

| Comparison | All ratings | Ratings 4+ |
|---|---|---|
| Attention − New KG + GNN | −0.00008 [−0.00055, +0.00039] tie | −0.00053 [−0.00106, −0.00001] **worse** |
| Attention − LightGCN | −0.00076 [−0.00144, −0.00009] **worse** | −0.00022 [−0.00097, +0.00052] tie |
| Attention − New KG + GNN no facts | −0.00013 [−0.00075, +0.00048] tie | +0.00072 [+0.00007, +0.00138] **clear win** |

RQ2 groups (3, 4–5, 6–9, 10+ purchases): 24 group intervals. Ties except two:
all ratings, 3 purchases, attention − LightGCN −0.00155 [−0.00306, −0.00002] (worse);
ratings 4+, 10+ purchases, attention − LightGCN +0.00132 [+0.00001, +0.00268] (clear win).
In both conditions attention's point estimates are above New KG + GNN only in the 6–9 or
10+ groups and below it for 3 and 4–5, but none of those intervals exclude zero.

What the model chose (mean weight, seed-averaged, products, selected epoch):

| Layer | Products by buyers | Largest weights |
|---|---|---|
| 0 | all | contains_product 0.69, brand_of 0.12 to 0.13, family_of 0.08 to 0.09, served_by 0.06, rated 0.02 to 0.03 |
| 0 | 1–2 buyers | contains_product 0.55 to 0.56, rated 0.21 to 0.23 |
| 0 | 10+ buyers | contains_product 0.68 to 0.70, brand_of 0.16 to 0.17, rated 0.005 |
| 1 | all | rated 0.72 to 0.78, brand_of 0.18 to 0.20, contains_product 0.03 to 0.06, others under 0.01 |

Users have one relation, so their weight is always 1. The model learned a clear, consistent
pattern (layer 0 leans on category containment, layer 1 on buyers and brand), so attention
was not idle. It did not turn that into better rankings.

RQ1 (same main type as the shopper's history) and RQ3 (past-brand share, loyal shoppers):

| Model | RQ1 all / 4+ | RQ3 all / 4+ |
|---|---|---|
| Real behaviour | 0.215 / 0.217 | 0.208 / 0.215 |
| Attention KG + GNN | 0.308 / 0.302 | 0.349 / 0.323 |
| New KG + GNN | 0.316 / 0.313 | 0.310 / 0.322 |
| New KG + GNN no facts | 0.231 / 0.221 | 0.188 / 0.179 |
| LightGCN | 0.243 / 0.232 | 0.195 / 0.192 |

**Verdict (agent, against the fixed rules).** Attention does not beat the New KG + GNN
(tie with all ratings, slightly worse with ratings 4+) and does not beat LightGCN overall
(worse with all ratings, tie with ratings 4+). Its only clear wins are against the no-facts
model with ratings 4+ and against LightGCN for 10+ purchase shoppers with ratings 4+, each
just above zero among 30 unadjusted intervals, so they are weak. Like the New KG + GNN it
over-recommends the shopper's usual type and brand compared with real behaviour, and
slightly more so on brand with all ratings. Letting the model weigh links per product does
not make the KG help on this graph. Validation only; no test run; frozen v2.2.0 results
unchanged. The worktree is not merged.
