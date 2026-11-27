# Final test plan (Musical_Instruments)

> **Document status: current** (labelled 2026-11-02). Still in use. See the [docs index](README.md).

Status: **frozen as `amazon4u-protocol-v2.2.0` on 2026-11-02, before any test result.**
The user wrote: "Ok you can lock the comparison list and test". Machine-readable copy:
`configs/final-test-plan.json`. The research questions are in
[`research-questions.md`](research-questions.md).

## What the test is

Each model ranks products for every shopper. We check where the shopper's real last
purchase (the test item) lands in the top 10. The test runs once, on the local CPU. The
test file is never uploaded. Nothing in this plan changes after test results are seen.

- **Category.** Musical_Instruments. Toys_and_Games and Electronics are not run; they stay
  future work.
- **Conditions.** All ratings, and ratings of 4 or more, reported separately.
- **Candidates.** Every training-known product of the condition. A shopper's training and
  validation purchases are removed from their list. Validation purchases are never given
  to the models.

## Models

| Model | Kind | Notes |
|---|---|---|
| Popularity | fixed | most bought in training |
| KG-only | fixed | extended graph, mixture chosen on validation |
| LightGCN | learned, 3 seeds | no KG |
| KG + GNN | learned, 3 seeds | extended graph, frozen design |
| KG + GNN no facts | learned, 3 seeds | same model, purchases only |
| New KG + GNN | learned, 3 seeds | no relation or self matrices; **chosen after validation** |
| New KG + GNN no facts | learned, 3 seeds | same, purchases only |

The "New" models are a labelled variant. Their design was picked after the overfit check
on validation ([`kg-gnn-overfit-check-plan.md`](kg-gnn-overfit-check-plan.md)), so results
for them are reported with that label. Every saved model must reproduce its recorded
validation score exactly before it is scored on test.

## Comparisons

Each comparison is a paired bootstrap over test shoppers: per-user scores averaged over
the 3 seeds, 10,000 resamples, seed 12345, 95% interval. Intervals are descriptive and
not adjusted for the number of comparisons.

| Question | Comparison (left minus right) | Metrics |
|---|---|---|
| Core (frozen in v2.1.0) | KG + GNN − Popularity, − LightGCN, − KG-only | NDCG@10, HitRate@10 |
| Main (a): do facts help? | KG + GNN − no facts; New KG + GNN − no facts | NDCG@10, HitRate@10 |
| Main (b): KG against no KG | KG-only − Popularity; KG-only − LightGCN; New KG + GNN − LightGCN | NDCG@10, HitRate@10 |

Every model also gets NDCG and HitRate at 5, 10 and 20 and CatalogCoverage@10, per seed,
with mean and sample SD.

## Research questions

The RQ comparisons are: the two "facts" pairs, plus KG-only, KG + GNN and New KG + GNN
each against LightGCN.

- **RQ1. Similar products.** Share of each top 10 whose type the shopper already bought,
  at the main level and one level up. Benchmark: the same check on the shopper's real
  test item. Intervals for the RQ comparisons at the main level.
- **RQ2. Few purchases.** NDCG@10 for shoppers with 3, 4–5, 6–9 and 10+ training
  purchases. Intervals for the RQ comparisons in each group.
- **RQ3. Brand loyalty.** Share of each top 10 from a brand the shopper bought before,
  for loyal shoppers (one brand 2+ times; 3+ as a check) and the others. Benchmark: the
  real test item. Intervals for the RQ comparisons among loyal 2+ shoppers.

RQ1 and RQ3 counts use training purchases as the history, the same history the models
see. Counting code: `scripts/rq_behaviour.py`.

## Before the run

The test code must give the recorded validation numbers when pointed at validation, and
its ranking must equal the reference evaluator's test mode on test-shaped fixtures. Only
then is the test file read.
