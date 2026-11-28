# LightGCN reuse check under v3 (Musical_Instruments validation)

> **Status: done, 2026-11-28. Both checks pass. The v2.2.0 LightGCN validation runs are
> reused under v3 as Draft 6 planned.** The user asked for the checks on 2026-11-27 and
> started them on 2026-11-28 ("you can start now"). CPU only, no training. Validation split
> only; the test split is not loaded.

## Why

The v3 plan (`docs/protocol-v3-amendment-proposal.md`, Draft 6) reuses the v2.2.0
Musical_Instruments validation runs of LightGCN instead of training it again. LightGCN uses
purchases only, and v3 changed the graph and the KG methods, not the data, split, candidates,
evaluator or metrics. These two checks make that reuse as reliable as a rerun.

## What was checked

`scripts/lightgcn_reuse_check.py`, for the six runs chosen in `configs/final-test-plan.json`
(all ratings: runs 2, 13, 14; ratings 4 or more: runs 6, 15, 16; seeds 42, 2026, 3407):

1. **Nothing changed underneath.** Each run's dataset fingerprint equals today's
   (`1066146b…`). Each saved checkpoint equals its recorded SHA-256. Each `scripts/` file the
   reload loads is compared with the commit all six runs were built from (`2d969f4`).
2. **The results reproduce.** The selected epoch's weights are loaded on CPU and validation is
   scored with today's code. The overall metrics must equal the recorded ones exactly, or the
   check stops.

## Results

Report: `data/reports/lightgcn-reuse-v2/check.json`, log in `run.log` beside it.

| | All ratings | Ratings 4 or more |
|---|---|---|
| Runs reproduced exactly | 3 of 3 | 3 of 3 |
| NDCG@10 per seed (42, 2026, 3407) | 0.03133, 0.03127, 0.03134 | 0.03181, 0.03152, 0.03190 |
| NDCG@10, mean of 3 seeds | 0.0313 | 0.0317 |
| Eligible shoppers | 57,377 | 48,591 |

Code since training: 16 of the 17 files on the reload path are unchanged.
`scripts/vectorized_evaluation.py` changed (commits `8844951` and `40259e2` split it into
`evaluate_scores` and added a test-split mode). The exact reproduction shows that the change
does not alter validation results.

The report saves each shopper's NDCG@10, HitRate@10 and top 20 for every run, for the paired
contrasts against KG-only and KG + GNN and for coverage at 5 and 20.

## Notes

- The script loads none of the retired v2 modules (amendment v3.2.0); a test checks this.
- `data/reports/lightgcn-reuse-v1/` is a first run with the same reproduction result. Its
  `code_since_training` list is wrong: inside a worktree the script cut file paths at the
  wrong "Amazon4U/" and marked every file "new". The fix is tested in
  `tests/test_lightgcn_reuse_check.py`, and v2 is the run of record. v1 is kept unchanged.
- Popularity needs no separate check. Every KG-only run recomputes it and stops unless it
  equals the recorded v2.2.0 numbers.
