# Why accessory links hurt the KG-only walk (Musical_Instruments validation)

> **Status: measured, 2026-11-28.** The user asked for this check on 2026-11-28 ("ok
> measurement it"). CPU only, validation only. The test split is not loaded. It changes no
> setting and no step 3 decision. It explains the step 3 link-type result in
> `docs/kg-only-ppr.md`.

## Question

Step 3 found that removing accessory links slightly improved the walk with all ratings
(+0.00029 NDCG@10). An accessory link joins two products directly. A shopper reaches an
accessory of a product they bought in two steps, while brand or category routes take
three and share their weight among many products. Did the shorter route push accessories
into the top 10 more than they earn?

## Method

`scripts/accessory_walk_check.py` reruns the step 3 walk at the setting the link-type
check used (all ratings: restart 0.3, fact weight 2. Ratings 4 or more: restart 0.15,
fact weight 2), with and without accessory links. For each shopper, "near products" are
warm products one accessory link from their positive history that they have not rated.
Each walk reproduced its recorded step 3 NDCG@10 exactly, or the script would stop.

Report: `data/reports/accessory-walk-v2/check.json`. `accessory-walk-v1/` holds only the
log of a first attempt that crashed on a script bug before measuring anything.

## Results

| | All ratings, with | All ratings, without | Ratings 4+, with | Ratings 4+, without |
|---|---|---|---|---|
| Shoppers with near products | 5,912 of 57,377 | same | 4,507 of 48,591 | same |
| Of them, next purchase is a near product | 41 | 41 | 35 | 35 |
| Top-10 slots on near products | 10,829 | 433 | 6,747 | 279 |
| Hit rate of those slots | 0.33% | 3.2% | 0.41% | 4.3% |
| Hit rate of other slots | 0.59% | 0.58% | 0.60% | 0.60% |
| NDCG@10, shoppers with near products | 0.0265 | 0.0290 | 0.0288 | 0.0302 |
| NDCG@10, other shoppers | 0.03304 | 0.03307 | 0.03343 | 0.03340 |
| Mean share of the walk's product score on near products | 0.88% | 0.05% | 0.80% | 0.06% |

## Reading

- The shorter route works as expected. With accessory links, near products take 25 times
  more top-10 slots, although they hold under 1% of the walk's score. A small share is
  enough when it lands on one or two products instead of hundreds.
- Those slots are poor picks. With all ratings, a slot given to a near product holds the
  next purchase 0.33% of the time, about half the 0.59% of other slots. Only 41 of 5,912
  shoppers bought a linked accessory next.
- The whole loss is in the 10% of shoppers with near products (0.0265 against 0.0290).
  Other shoppers score the same either way.
- So the links are not wrong. They are pushed harder than their predictive value. In this
  data, buying a guitar rarely means the next purchase is its listed strap.

## Limits

- One validation target per shopper. A shopper may buy the accessory later.
- The check does not retune any weight. The grid and the Draft 5 decision stay as they are.
- This is about the walk only. KG + GNN learns its own weight per link type and might use
  accessory links better. Draft 5 removes dropped types from the v3 graph before any
  KG + GNN run, so this is not tested. The report states that limit. The best possible gain
  is small: if all 41 shoppers whose next purchase is a linked accessory ranked it first,
  all-ratings NDCG@10 would rise by at most about 0.0007.

## What happens to the dropped links

- Series and accessory links stay out of the v3 graph for KG-only and KG + GNN, and for the
  Electronics test if the gate passes. The Draft 5 decision stands.
- Nothing is deleted. The links stay in the built graph table and the accessory review files
  stay on disk.
- A later protocol version may try them again, for example on a category with more
  accessories. That needs its own amendment, agreed before any of its results are seen.
- Report wording: "did not help on this data", not "useless".
