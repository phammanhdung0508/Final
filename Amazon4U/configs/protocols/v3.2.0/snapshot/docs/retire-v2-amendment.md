# Amendment v3.2.0: retire the old KG-only and the old KG + GNN

> **Status: agreed by the user on 2026-11-27.** Minor amendment to
> `amazon4u-protocol-v3.1.0`, frozen as `amazon4u-protocol-v3.2.0`. Machine-readable record:
> `configs/retire-v2-amendment.json`.

## What changes

The v2 methods are retired. No v3 run compares against them, reruns them or builds on their
code.

- **Retired methods.** The old KG-only (IDF profiles and cosine, validation NDCG@10 0.0052)
  and the v2.2.0 New KG + GNN.
- **Removed contrasts.** "KG + GNN minus v2.2.0 New KG + GNN" leaves the Musical_Instruments
  validation list in `configs/protocol-v3-plan.json`. "New KG-only minus old KG-only" leaves
  the step 3 list in `docs/protocol-v3-amendment-proposal.md`. The remaining validation list
  has 7 contrasts and 28 intervals, the same 7 the Electronics test plan already uses. The
  frozen plan files are not edited. This record overrides them.
- **Retired code.** New runs do not import the v2 scripts listed in the record
  (`scripts.kg_only_fast`, `scripts.kg_v2_validation`, `scripts.kg_c_validation`,
  `scripts.kg_v2_facts`, `scripts.baseline_validation`, `scripts.final_test`).
  `tests/test_kg_ppr.py` `RetiredV2` imports each v3 runner and fails if one of them loads.
  Popularity moved to `scripts/popularity.py` for this, with the same numbers.
- **v2.2.0 test results.** They stay on record. No v3 report uses them in a comparison. The
  Musical_Instruments test split was already used up and is not rerun.

## What does not change

- Popularity and LightGCN are current methods, not v2 methods. The v3 plan still reuses their
  v2.2.0 validation runs. Checks on that reuse are a separate decision.
- Old reports, code and documents stay on disk unchanged. They are history, not inputs.
- Shared code that the old methods also used, such as the evaluator, the graph builders and
  the model code for LightGCN and KG + GNN, is still in use.

## Why

The user asked on 2026-11-27 to let the old version go and never bring it back. The v3
methods replace the v2 ones, so comparing against them adds no answer to the research
questions, and it keeps old code paths alive in new runs.

## Seen before this amendment

The v3.0.0 step 3 KG-only validation results. The amendment removes comparisons and changes
no choice, so those results could not have shaped it. It authorizes no training, Kaggle run
or test-split use.
