# Checks before step 4 (Musical_Instruments validation)

> **Status: done, 2026-11-28.** The user asked for these on 2026-11-28 ("First, do the three
> small ones"). CPU only, validation only. The test split is not loaded. No model is trained
> and no setting or decision changes.

## 1. KG-only against LightGCN

`scripts/kg_only_lightgcn_contrast.py` pairs the KG-only of record (`kg-only-ppr-v2`) with
LightGCN's per-shopper metrics averaged over its three seeds (`lightgcn-reuse-v2`). Paired
bootstrap, 10,000 resamples, seed 12345. Report:
`data/reports/kg-only-lightgcn-contrast-v1/contrast.json`.

| | KG-only | LightGCN, mean of 3 seeds (SD) | KG-only minus LightGCN (95% interval) |
|---|---|---|---|
| NDCG@10, all ratings | 0.0326 | 0.0313 (0.00004) | **+0.0013 (+0.0004 to +0.0022)** |
| NDCG@10, ratings 4 or more | 0.0330 | 0.0317 (0.0002) | **+0.0013 (+0.0003 to +0.0023)** |
| HitRate@10, all ratings | 0.0587 | 0.0584 (0.0001) | +0.0003 (−0.0013 to +0.0019) |
| HitRate@10, ratings 4 or more | 0.0601 | 0.0589 (0.0007) | +0.0012 (−0.0005 to +0.0029) |

KG-only ranks the next purchase higher than LightGCN in both conditions, by about 4%. It
does not find it measurably more often. The intervals are unadjusted and descriptive. For
step 4, KG + GNN has to beat KG-only, not only LightGCN, to show a gain from training.

## 2. Ties in the top 10

The evaluator breaks exact score ties by `parent_asin` (frozen rule). A method that gives
many products the same score, such as 0, would get a top 10 filled in ID order without any
warning. `scripts/tie_check.py` `count_ties` counts shoppers whose top 10 has a tie, or
whose 10th and 11th candidates tie, after removing history items. Future runners can call
it to report the count. Report: `data/reports/tie-check-v1/check.json`.

| Shoppers with a tie in the top 10 | All ratings | Ratings 4 or more |
|---|---|---|
| KG-only of record (every 20th shopper) | 0 of 2,872 | 0 of 2,853 |
| KG-only no facts (every 20th shopper) | 0 of 2,872 | 0 of 2,853 |
| Popularity | 0 of 57,439 | 1 of 57,044 |
| LightGCN seeds 42, 2026, 3407 | 0, 0, 0 of 57,439 | 1, 0, 1 of 57,044 |

No method had a product with score exactly 0 in any top 10. The tie rule decides at most
one shopper's list per run, so no reported metric depends on it.

The shopper counts are every validation shopper with positive history. They include a few
whose target is not eligible (cold, or rated below 4 in the ratings-4-or-more condition), so
they are larger than the evaluator's eligible counts. That only widens the check.

## 3. Ties in the no-facts control

Covered by table 2: the purchases-only walk also has no ties and no zero scores in any
sampled top 10.
