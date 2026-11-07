# Final test results (Musical_Instruments)

> **Document status: current** (labelled 2026-11-03). Still in use. See the [docs index](README.md).

The test ran once under the frozen plan in [`final-test-plan.md`](final-test-plan.md)
(`amazon4u-protocol-v2.2.0`, code at commit `a5bd177`). Every saved model reproduced
its recorded validation score exactly before it was scored on test. Nothing in the plan
changed after the results were seen.

Raw results (local only, `data/` is not in git):
`data/reports/final-test-v1/test-all_ratings.json` and `test-rating_ge_4.json`, with
logs. The test file hash was `f6a47056…`, matching the plan.

**How it ran.** Attempt 1 was stopped by low memory before writing anything
(`attempt-1-stopped.json`). Attempt 2 finished all ratings, then was stopped by low memory
during ratings 4+ (`attempt-2-stopped.json`). The ratings 4+ half was then run on its
own on 2026-11-03 with the same commit. The all-ratings results were not opened until
both halves were done.

Numbers below are percentages. Intervals are 95% paired bootstrap intervals (10,000
resamples, seed 12345), descriptive and not adjusted for the number of comparisons.

## Overall accuracy (NDCG@10, mean of 3 seeds)

| Model | All ratings (57,333 users) | Ratings 4+ (47,701 users) |
|---|---|---|
| Popularity | 1.33 | 1.46 |
| KG-only | 0.50 | 0.54 |
| LightGCN | **2.52** | 2.51 |
| KG + GNN | 1.73 | 1.78 |
| KG + GNN no facts | 1.66 | 1.56 |
| New KG + GNN (labelled variant) | 2.43 | **2.54** |
| New KG + GNN no facts | 2.43 | 2.50 |

## Comparisons (NDCG@10 difference)

| Comparison | All ratings | Ratings 4+ |
|---|---|---|
| KG + GNN − Popularity | +0.40 [+0.33, +0.46] | +0.32 [+0.25, +0.39] |
| KG + GNN − LightGCN | −0.79 [−0.87, −0.72] | −0.73 [−0.80, −0.65] |
| KG + GNN − KG-only | +1.23 [+1.15, +1.32] | +1.24 [+1.15, +1.33] |
| KG + GNN − no facts | +0.07 [+0.02, +0.12] | +0.22 [+0.17, +0.27] |
| New KG + GNN − no facts | −0.01 [−0.06, +0.05] | +0.04 [−0.02, +0.11] |
| KG-only − Popularity | −0.83 [−0.92, −0.75] | −0.92 [−1.02, −0.82] |
| KG-only − LightGCN | −2.02 [−2.13, −1.92] | −1.97 [−2.08, −1.86] |
| New KG + GNN − LightGCN | −0.10 [−0.16, −0.04] | +0.03 [−0.04, +0.10] |

HitRate@10 points the same way in every row.

## Answers

**Main (a). Do the KG facts help a GNN?** Only a little. The frozen KG + GNN gains
from facts in both conditions, with intervals above zero. The new design shows no
clear gain.

**Main (b). KG against no KG.** KG-only is worse than Popularity and LightGCN. The best
KG model (New KG + GNN) ties LightGCN. It is slightly worse on all ratings and the
difference is unclear on ratings 4+. No KG model clearly beats LightGCN.

**RQ1. Similar products.** Share of the top 10 whose type the shopper already bought
(main level). The real next purchase is 19.3% (all) and 19.4% (4+).

| Model | All | 4+ |
|---|---|---|
| Popularity | 9.2 | 9.6 |
| KG-only | 86.7 | 86.2 |
| LightGCN | 24.3 | 23.2 |
| KG + GNN | 19.7 | 20.4 |
| KG + GNN no facts | 13.5 | 13.6 |
| New KG + GNN | 31.6 | 31.3 |
| New KG + GNN no facts | 23.1 | 22.1 |

The facts push the GNNs toward known types: +6.2 and +8.5 points (all), +6.8 and +9.2
(4+), all intervals above zero. KG-only stays almost entirely within known types. The
frozen KG + GNN is closest to real behaviour.

**RQ2. Few purchases.** NDCG@10 difference from facts, by training purchases:

| Group | KG + GNN − no facts (all / 4+) | New KG + GNN − no facts (all / 4+) |
|---|---|---|
| 3 | +0.04 [−0.06, +0.14] / **+0.28** [+0.18, +0.38] | −0.02 / +0.01 |
| 4–5 | +0.06 [−0.03, +0.15] / **+0.27** [+0.17, +0.36] | −0.07 / −0.01 |
| 6–9 | **+0.15** [+0.05, +0.25] / **+0.24** [+0.13, +0.35] | +0.08 / **+0.16** [+0.03, +0.29] |
| 10+ | +0.02 / +0.01 | +0.00 / +0.04 |

On ratings 4+, the frozen KG + GNN gains from facts for shoppers with 3 to 9 purchases
and not for 10+. On all ratings the gain is small and clear only for 6–9. The validation
preview showed a +6% gain for the new design at 3 purchases on 4+. The test does not
confirm it. LightGCN beats or ties every KG model in every group.

**RQ3. Brand loyalty.** Share of the top 10 from a brand the shopper bought before:

| Model | Loyal 2+ (all / 4+) | Others (all / 4+) |
|---|---|---|
| Real next purchase | 17.2 / 18.0 | 7.7 / 8.0 |
| Popularity | 9.6 / 9.4 | 4.8 / 4.7 |
| KG-only | 94.4 / 93.1 | 74.8 / 73.6 |
| LightGCN | 19.4 / 19.0 | 9.3 / 9.0 |
| KG + GNN | 15.9 / 15.3 | 7.6 / 7.4 |
| KG + GNN no facts | 11.2 / 12.5 | 5.4 / 6.1 |
| New KG + GNN | 30.9 / 32.1 | 15.1 / 15.9 |
| New KG + GNN no facts | 18.7 / 17.8 | 8.9 / 8.5 |

Every learned model shows loyal shoppers about twice as many past brands, as real
shoppers do. Facts raise the past-brand share for loyal shoppers (+4.7 / +2.7 points for
KG + GNN, +12.2 / +14.3 for the new design, intervals above zero). The new design
overshoots: 31% against a real 17 to 18%.

## Not answered here

Recommending products with no sales yet is recorded as a possible future question, not a
next step: [`rq4-new-product-proposal.md`](rq4-new-product-proposal.md).

## In one sentence

On this data, the KG makes recommendations look more like what a shopper already bought
(same types, same brands), but it does not make them more accurate than LightGCN.
