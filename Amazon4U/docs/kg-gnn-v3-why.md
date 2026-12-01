# Why the facts add little to KG + GNN (step 4 investigation, 2026-11-29)

> **Status: findings, validation only.** The user asked why KG + GNN gains so little from the
> v3 graph when KG-only gains a lot ("May be it because KG+GNN itself"), and approved the two
> CPU checks below ("ok"). No training, no GPU, and the test split was not loaded.

## Starting point

Validation NDCG@10, three seeds, all ratings: KG + GNN 0.0310, its no-facts twin 0.0307,
LightGCN 0.0313, KG-only 0.0326, KG-only without facts 0.0287. Facts add +0.0039 to KG-only
and +0.0003 to KG + GNN.

## Four-model investigation

Four read-only reviewers (Opus, Fable, Sonnet, Haiku) worked separately. Their scripts were
in a temporary folder that a restart wiped, so their numbers can't be rerun as they stand.
Findings that at least two of them measured:

- **The GNN leans heavily on the facts.** Removing the fact links from a trained model at
  scoring time drops NDCG@10 from about 0.0325 to about 0.0075 (two reviewers, separate samples).
- **The GNN ranks popular products almost only.** CatalogCoverage@10 is 0.10 to 0.19, against
  0.81 for KG-only. KG-only gets most of its fact gain on products with fewer than 50 buyers,
  where the GNN scores close to zero (three reviewers).
- **The claim in `docs/kg-gnn-gap-diagnosis.md` that "facts drown out purchases" does not
  hold.** Learned per-relation attention (`docs/attention-variant-plan.md`) already
  reweighted purchases and tied (three reviewers).
- **Not the cause:** learning rate (the facts' effect is the same at all three rates), early
  stopping, graph loading, masking and evaluation (a CPU re-score matched exactly).

Proposed causes, not tested: uniform negative sampling with BPR pushes low-buyer products
down; the fact tables have no penalty and act as group popularity offsets; each product's
free ID vector can stand in for its facts.

## Check 1: ranking among products with fewer than 50 buyers

`data/reports/kg-gnn-v3-why-v1/tail_check.py`. Each saved model was first re-scored on the
full ranking and had to match its recorded result exactly (all six did). Then every
product with 50 or more training buyers was pushed below the rest, and the 35,865 shoppers
whose next purchase has fewer than 50 buyers were scored.

| | KG + GNN (runs 1, 13, 14) | No facts (runs 7, 17, 18) |
|---|---|---|
| NDCG@10, low-buyer ranking | 0.0139 / 0.0128 / 0.0126, mean **0.0131** | 0.0107 / 0.0109 / 0.0105, mean **0.0107** |
| Target with 10 to 49 buyers (22,050 shoppers) | 0.0209 | 0.0166 |
| Target with 1 to 9 buyers (13,815 shoppers) | 0.0007 | 0.0012 |
| CatalogCoverage@10 | 0.27 | 0.48 |

With popular products taken out, the facts help the GNN by about 23% (+0.0024), and the
seed ranges do not overlap. So the signal is there. In the full ranking, popular products
fill the top 10 and hide it. Neither model can find targets with fewer than 10 buyers.

## Check 2: KG-only and KG + GNN hit different shoppers

`data/reports/kg-gnn-v3-why-v1/overlap.json`, from the saved top-20 lists (57,377 shoppers).

| Hits in the top 10 | Run 1 (with facts) | Run 7 (no facts) |
|---|---|---|
| KG-only | 3,366 | 3,366 |
| KG + GNN | 3,328 | 3,283 |
| Both | 1,785 | 1,935 |
| Either | 4,909 | 4,714 |
| KG-only hits the GNN misses | 1,581 | 1,431 |
| ... of which the GNN has at rank 11 to 20 | 430 (27%) | 376 |

Seeds 2026 and 3407 give the same picture. On targets with 1 to 9 buyers, KG-only hits 180
shoppers and the GNN 19.

- The two models share only about half their hits. Picking the better one for each shopper
  would hit 4,909, against 3,366 for KG-only. That is an upper bound, not a reachable score.
- Most of KG-only's extra hits are far down the GNN's list, not just outside its top 10.
- The facts make the GNN overlap *less* with KG-only (1,785 against 1,935). The GNN uses
  the facts differently from the walk.

## Answer

The user's hypothesis holds: the graph carries signal, and the KG + GNN is what fails to
show it. The GNN does use the facts. They help it rank low-buyer products (check 1), but its
scores are dominated by popularity, so those products don't reach the top 10. KG-only and
KG + GNN find largely different shoppers (check 2).

Options, agent recommendation, not agreed: a KG-only plus KG + GNN score blend (CPU, using
the saved models), or retraining with popularity-aware negatives or a penalty on the fact
tables (GPU, new plan and budget). Either needs the user's approval, and a blend would
need its weight chosen on validation without touching test.
