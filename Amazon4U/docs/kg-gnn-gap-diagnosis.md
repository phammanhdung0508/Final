# Why KG + GNN scores below LightGCN (Musical_Instruments, validation)

> **Document status: current** (labelled 2026-10-31). Still in use. See the [docs index](README.md).

Status: **findings, 2026-10-31.** The user asked: "Can you help me research, where we do
wrong. which cause poor results". No new training or GPU run was used. Every number
comes from finished validation runs in `data/reports/training-mi-v1/` and
`data/reports/research-training-v1/`. No test data was read. Nothing here changes a
decision; any fix needs its own plan and approval.

## The gap, split in two

Validation NDCG@10, mean of seeds 42, 2026 and 3407:

| Model | All ratings | Ratings ≥ 4 |
|---|---|---|
| LightGCN | 0.0313 | 0.0317 |
| KG + GNN, extended graph | 0.0210 | 0.0213 |
| KG + GNN, no product facts | 0.0190 | 0.0187 |

The no-facts KG + GNN sees the same information as LightGCN: who bought what, nothing
else. It still scores 0.012 lower. The product facts then add 0.002 to 0.003.

So the gap comes from **how KG + GNN is built and trained**, not from the KG. With all
ratings: the model design costs 0.0123 (0.0313 − 0.0190), the facts win back 0.0020
(0.0210 − 0.0190), and 0.0103 remains.

## Symptom: it overfits after a few epochs

| | LightGCN (run 2) | KG + GNN extended (run 1) | KG + GNN no facts (run 7) |
|---|---|---|---|
| Best epoch | 88 of 98 | 6 of 16 | 5 of 15 |
| Training loss at best epoch | 0.017 | 0.233 | 0.292 |
| Catalogue coverage at best epoch | 34.8% | 3.5% | 1.1% |

- KG + GNN's validation score falls while its training loss keeps falling. That is
  overfitting: it learns the training purchases but not what users buy next.
- At its best epoch it recommends from 1% to 3.5% of the catalogue, close to a
  popularity list. When it starts to personalize (coverage rises to 17% to 52%), the
  personal suggestions are wrong and the score drops.
- At the same training loss (about 0.24), LightGCN is still improving (epoch 10, 0.0229)
  while KG + GNN has already peaked (epoch 6, 0.0212).

## Differences between the no-facts KG + GNN and LightGCN

Both models get the same purchases, the same loss, the same regularization and the same
early-stopping rule. They differ in these frozen design choices
(`docs/heterogeneous-encoder.md`, `docs/lightgcn-protocol.md`):

| # | KG + GNN | LightGCN |
|---|---|---|
| 1 | A learned 64×64 matrix per relation and per node type at each layer | No matrices |
| 2 | ReLU after layer 1 | No activation |
| 3 | Uses only the last layer's output | Averages layers 0 to 3, so the raw ID embedding is kept |
| 4 | 2 layers | 3 layers |
| 5 | Mean over neighbours | Symmetric degree weights |
| 6 | Hides the batch's own purchases from the graph | Fixed graph |
| 7 | Batch size 1024 | Batch size 2048 |

**Most likely causes (inference, not yet tested here):** rows 1 to 3. The LightGCN
paper (He et al., SIGIR 2020, arXiv 2002.02126) removed exactly these parts from NGCF,
a model built like our KG + GNN. It reports that the learned matrices and ReLU make
ID-only recommenders train worse and generalize worse, with lower training loss but
lower test accuracy. That matches the pattern above. Our gap (about 39% on the no-facts
model) is larger than the paper's NGCF gap, so rows 3 and 6 may add to it (guess).

## A second, smaller effect: the facts drown out the purchases

A product node averages one message per kind of link (row 5 and the "mean over active
relations" rule). For a typical product with a category and a brand, purchases are 1
of 3 messages in KG-v1. On the extended graph, a product with attributes and an
instrument family gets up to 6 kinds, so purchases fall to 1 of 6. This may explain why
the extended graph did not help KG + GNN while it helped KG-only (inference).

## Learning rate at the edge of the grid

In the all-ratings condition, both KG + GNN models picked 0.0005, the lowest rate tried.
The best rate may be lower still. This is a small effect next to rows 1 to 3 (guess,
based on the 3 rates differing by at most 0.0012).

## What was ruled out

- **A scoring or data bug.** Popularity, KG-only and LightGCN are scored by the same
  shared evaluator. Four seed-42 runs reproduced earlier runs exactly, and re-scoring
  saved models on CPU reproduces the recorded numbers.
- **The KG making things worse.** Facts help KG + GNN in both conditions, by more than
  the seed spread.
- **Unfair tuning.** Both models tried the same 3 learning rates.

## How to confirm the cause (proposed, not approved)

One change at a time on the no-facts KG + GNN, seed 42, both conditions, validation only:

| Variant | Change | Tests |
|---|---|---|
| A | No relation or self matrices | row 1 |
| B | A plus no ReLU | rows 1 and 2 |
| C | B plus mean of all layers | rows 1 to 3 |

Each is about 10 to 25 GPU-minutes (based on runs 7 to 12). This changes the frozen KG +
GNN design, so a variant could only be a labelled extra model or future work. Adopting
one before the test would be a protocol change made after seeing validation results,
which LightGCN did not get.

## Update (2026-10-31): the check was run

See [`kg-gnn-overfit-check-plan.md`](kg-gnn-overfit-check-plan.md), "Result". Removing
only the learned matrices (row 1) moved the best epoch from 5 to 43 and closed 94% of the
gap (0.0306 against LightGCN's 0.0313). Removing the ReLU (row 2) or averaging layers
(row 3) did not help further. The inference above that rows 1 to 3 together were the
cause was partly wrong: the evidence points to row 1.
