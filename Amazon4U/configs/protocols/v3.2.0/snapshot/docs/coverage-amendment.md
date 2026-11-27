# Amendment v3.1.0: CatalogCoverage@5 and @20 as reported metrics

> **Status: agreed by the user on 2026-11-27** ("Coverage too I approve the amendment").
> Minor amendment to `amazon4u-protocol-v3.0.0`, frozen as `amazon4u-protocol-v3.1.0`.
> Machine-readable record: `configs/coverage-amendment.json`.

## What changes

The frozen metrics (`configs/evaluation-metrics.json`) define catalog coverage at 10 only.
This amendment adds coverage at 5 and 20 as **supplementary, report-only** metrics.

- **Definition.** The same as CatalogCoverage@10, at K = 5 and K = 20: the number of
  distinct products in the top K of any eligible user, divided by the condition's warm pool.
  It is one number per method and condition, not a per-user average.
- **Not used for any choice.** Settings and checkpoints are still chosen by validation
  NDCG@10 only.
- **No intervals.** Like coverage at 10, coverage is not bootstrapped.
- **Unchanged.** `configs/evaluation-metrics.json` and the evaluator stay as frozen. The
  extra values are computed from each method's recorded top-K lists.

## Why

The user asked for it on 2026-11-27 so the report has coverage at every cutoff that NDCG
and HitRate already use (5, 10 and 20). The step 3 spec
(`docs/protocol-v3-amendment-proposal.md`, "Reported") already listed coverage at 5 and 20,
but the frozen metrics did not define them.

## Scope and limits

- Applies to v3.x reports whose top-K lists are saved. The KG-only of record
  (`data/reports/kg-only-ppr-v2/`) saves each shopper's top 20. Popularity is recomputed.
- The v2.2.0 Musical_Instruments final test is not extended. Its test split is used up and
  is not rerun, so those cells are reported as not measured.
- **Seen before this amendment:** the v3.0.0 step 3 KG-only validation results, including
  coverage at 10. The amendment adds a descriptive number and changes no choice, so it
  cannot have been tuned to those results. It is still recorded as added after them.
- It authorizes no training, Kaggle run or test-split use.
