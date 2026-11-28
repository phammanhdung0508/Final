# New KG-only: personalized PageRank on Musical_Instruments validation (step 3)

> **Status: done, 2026-11-27. Link types kept: category, brand, attribute, family. Dropped by the Draft 5 rule: series, accessory. KG-only of record (graph without the dropped types): NDCG@10 0.0326 all ratings, 0.0330 ratings 4 or more.** Step 3 of Draft 6 in
> [`protocol-v3-amendment-proposal.md`](protocol-v3-amendment-proposal.md), approved by the
> user on 2026-11-27 ("I approval"). Validation split only; the test split is not loaded.

## What runs

The method, grid, selection rule and link-type check are the ones in the proposal
("New KG-only: personalized PageRank" and Draft 5). Code: `scripts/kg_ppr.py` (the walk),
`scripts/kg_ppr_validation.py` (the runner), `scripts/kg_v3_graph.load_graph_inputs` (reads
the graph table for this run and for step 4) and `tests/test_kg_ppr.py`.

- Graph: round 8 (`data/processed/kg-v3-graph-mi-v8`), loaded through
  `graph_variants.KG_V3`. The table stores accessory links in both directions
  (`accessory_for` and `has_accessory`) and every other fact in one. `graph_variants`
  adds the reverse of each one-way relation (`rated_by`, `brand_of`, ...), so in the walk
  each link is followed both ways exactly once.
- Steps: the plan's fixed count `T = ceil(ln 0.001 / ln(1 - restart))` (43, 20, 10). After T
  steps at most 0.001 of the walk has not yet restarted, so the scores differ from the exact
  PageRank by at most 0.002 summed over all nodes. On the hand-worked test graph the measured
  gap was 0.00085, 0.00066 and 0.00065 for the three restart rates.
- Grid per condition: restart rate 0.15, 0.3, 0.5 by fact weight 0.5, 1, 2 (9 settings),
  then the no-facts control at each restart rate (3 settings).
- Link-type check: the chosen setting with one link type at weight 0, both directions.
  The six types are category (product links and the tree above them), brand, attribute,
  family (`is_family` and `serves_family`), series and accessory.
- Hub check, report only: the chosen setting without the root category node. After O2
  no product links to the root directly, so this check removes only the root's links to
  its child categories (58 links).
- Intervals: 10,000 paired resamples, seed 12345, on per-user NDCG@10 and HitRate@10.
- Popularity must reproduce the recorded v2.2.0 validation numbers, or the run stops.
- Scoring check: for the first setting in each condition, every 500th eligible shopper is
  re-ranked one at a time by the reference evaluator, using the same walk scores. This
  checks the batched ranking and metric code, not the walk itself. The walk is checked by
  the hand-worked and exact-solution tests in `tests/test_kg_ppr.py`.

## Choices the proposal left open (agent decisions, 2026-11-27)

| Choice | Decision | Why |
|---|---|---|
| Tie order of the grid | Restart rate first, then fact weight, as the table lists them | The table lists them in that order |
| Number type | 32-bit | Measured 0.22 s instead of 0.44 s per step. Checked after the run against 64-bit on one batch (see "KG-only of record") |
| Where the code lives | The `kg-v3-graph` worktree, not a new `kg-only-ppr` worktree | At the start, `KG_V3` was not yet committed. It is now (merge 84c3345), and the code stayed here |
| Batch size | 256 shoppers, not the plan's 512 | Peak memory at 256 was already 1.8 GB, above the plan's 1 GB |
| Contrasts against LightGCN and KG + GNN | Not in this run | They need those models' stored per-user results; this run saves its own per-user results so they can be added later. The old KG-only contrast was removed by amendment v3.2.0. The LightGCN contrast was added on 2026-11-28 in `docs/pre-step4-checks.md` |

## Cost, measured before the full run

One batch of 256 shoppers, in 64-bit numbers: 18.0, 9.4 and 4.8 seconds for restart
rates 0.15, 0.3 and 0.5. The walk has 87,769 nodes and 1,001,202 links (all ratings).
Peak memory was about 1.8 GB, above the plan's 1 GB. Estimate in 64-bit: about 31 hours;
in 32-bit about 15 hours, inside the approved 10 to 20 hours
(`data/reports/kg-only-ppr-v1/timing.json`, 64-bit).

## Results (validation, Musical_Instruments)

Report: `data/reports/kg-only-ppr-v1/validation.json`, per-setting parts in `parts/`, log in
`run.log`. Popularity reproduced v2.2.0 exactly; the batched rankings and metrics matched the
reference evaluator for all 115 and 98 spot-checked shoppers. 38 evaluations, 10.2 hours of evaluation time (sum of the
parts' `seconds`).

| | All ratings | Ratings 4 or more |
|---|---|---|
| Chosen setting (with facts) | restart 0.3, fact weight 2 | restart 0.15, fact weight 2 |
| New KG-only NDCG@10 | 0.0324 | 0.0330 |
| No-facts control (restart 0.15) | 0.0287 | 0.0291 |
| Popularity | 0.0157 | 0.0169 |
| New minus no facts, NDCG@10 (95% interval) | +0.0037 (0.0031 to 0.0043) | +0.0039 (0.0033 to 0.0045) |
| New minus Popularity | +0.0167 (0.0157 to 0.0178) | +0.0161 (0.0150 to 0.0171) |
| Without the root category node (hub check) | 0.0324 | 0.0330 |
| Shoppers on the popularity fallback | 0 | 189 |

For reference, not a paired contrast: LightGCN scored 0.0313 on all-ratings validation
(README).

Link-type check, NDCG@10 change when the type is removed (95% interval). Kept if the
interval is below zero in at least one condition:

| Link type | All ratings | Ratings 4 or more | Kept |
|---|---|---|---|
| category | -0.00084 (-0.00106 to -0.00064) | -0.00085 (-0.00108 to -0.00062) | yes |
| brand | -0.00075 (-0.00112 to -0.00040) | -0.00091 (-0.00128 to -0.00054) | yes |
| attribute | -0.00059 (-0.00084 to -0.00033) | -0.00030 (-0.00056 to -0.00003) | yes |
| family | -0.00035 (-0.00052 to -0.00018) | -0.00019 (-0.00037 to -0.00001) | yes |
| series | -0.00003 (-0.00025 to 0.00019) | -0.00009 (-0.00033 to 0.00013) | no |
| accessory | **+0.00029 (0.00010 to 0.00047)** | +0.00010 (-0.00009 to 0.00028) | no |

Notes:
- Removing accessory links made the walk better in the all-ratings condition. With 454
  links on 1.5% of products, they pull the walk toward a few linked products. Measured on
  2026-11-28 in `docs/accessory-walk-check.md`: linked accessories take 25 times more top-10
  slots, but a slot on one holds the next purchase about half as often as other slots.
- Series links had no measurable effect either way. Neither type is useless in general.
  They did not help this walk on this data.
- The Draft 5 limit applies: a type that does not help the walk might still help the GNN.
  Dropped types leave the v3 graph, so KG + GNN does not see them and this is not tested.
- Both chosen settings use the largest fact weight in the grid (2). The grid was fixed
  before the run and is not extended here; a larger weight might score higher.
- The hub check says little by design. After O2 no product links to the root, so removing
  it drops only 58 category-to-category links and changes the result for 3 of 57,377
  shoppers (all ratings).
- Setting one type to weight 0 also gives the remaining links of each product more of the
  walk. A removal therefore measures losing that type and reweighting the rest together.

## KG-only of record: the final graph (after review, 2026-11-27)

The review found that the 0.0324 and 0.0330 above were measured with series and accessory
links still in the graph, and that the two had only been removed one at a time. The user
approved the fixes on 2026-11-27. The runner's `--final-from` mode measured each
condition's chosen setting with both types removed. The setting itself was chosen on the
six-type graph and was not chosen again.

Report: `data/reports/kg-only-ppr-v2/final.json` (code fingerprint `03bb04…`, all loaded
`scripts` modules), parts and `run.log` beside it. Before measuring, the run reran the step 3
chosen setting with the updated code. It matched step 3 for every shopper in both
conditions; the run stops otherwise.

| | All ratings | Ratings 4 or more |
|---|---|---|
| Setting (chosen in step 3) | restart 0.3, fact weight 2 | restart 0.15, fact weight 2 |
| Walk links | 996,442 | 883,526 |
| **KG-only of record, NDCG@10** | **0.0326** | **0.0330** |
| HitRate@10 | 0.0587 | 0.0601 |
| CatalogCoverage@10 | 0.806 (0.814 with all six types) | 0.739 (0.752 with all six types) |
| Minus no-facts control, NDCG@10 (95% interval) | +0.0039 (0.0034 to 0.0045) | +0.0039 (0.0034 to 0.0045) |
| Minus Popularity, NDCG@10 | +0.0170 (0.0159 to 0.0180) | +0.0161 (0.0150 to 0.0172) |
| Minus the six-type graph, NDCG@10 | +0.00025 (-0.00004 to 0.00053) | +0.00003 (-0.00027 to 0.00033) |
| Shoppers on the popularity fallback | 0 | 189 |

Removing both types together is within noise of the six-type graph in both conditions.
Coverage falls slightly, by about 1 point. Each shopper's top 20 is saved in the parts for
the later coverage amendment.

**32-bit against 64-bit.** On one batch per condition (253 and 214 personalized shoppers),
the walk in 64-bit gave the same top 10 in the same order and the same NDCG@10 for every
shopper. The 32-bit choice did not change these rankings.

**Scoring check.** 115 and 98 shoppers matched the reference evaluator, as in step 3.

**Code fixes after the run (2026-11-27, no result changes).** The paired bootstrap moved to
`scripts/bootstrap.py`, with no default resample count; the runner no longer imports the v2
script and so no longer loads DuckDB. The final report is now written through a temporary
file, like the parts, so a crash cannot leave a partial report. Recomputing the no-facts
interval with the moved function gives the recorded value exactly.

## Coverage at 5, 10, 20 and the RQ shares (2026-11-27)

Coverage at 5 and 20 come from amendment v3.1.0 ([`coverage-amendment.md`](coverage-amendment.md)),
which the user approved on 2026-11-27. They are report-only and are not used for any choice.
`scripts/report_extras.py` computed them, together with the RQ1 and RQ3 shares, from the KG-only
of record's saved top-20 lists and a fresh Popularity run. Coverage at 10 recomputed from the
lists equals the recorded value for both methods, so the lists are the ones that were scored.
Report: `data/reports/kg-only-ppr-v2/extras.json`. RQ definitions are the final test's
(`scripts/rq_behaviour.py`, `docs/research-questions.md`).

| Coverage | All ratings, KG-only | All ratings, Popularity | Ratings 4+, KG-only | Ratings 4+, Popularity |
|---|---|---|---|---|
| CatalogCoverage@5 | 0.643 | 0.0005 | 0.559 | 0.0005 |
| CatalogCoverage@10 | 0.806 | 0.0008 | 0.739 | 0.0008 |
| CatalogCoverage@20 | 0.922 | 0.0013 | 0.886 | 0.0013 |

RQ1: the share of top-10 items of a type the shopper already bought, against the same test on
the shopper's actual next purchase ("actual").

| RQ1 share | All ratings, KG-only | Popularity | Actual | Ratings 4+, KG-only | Popularity | Actual |
|---|---|---|---|---|---|---|
| Same deepest category | 0.267 | 0.092 | 0.215 | 0.227 | 0.097 | 0.217 |
| Same category one level up | 0.409 | 0.205 | 0.365 | 0.366 | 0.220 | 0.367 |

RQ3: the share of top-10 items from a brand the shopper already bought, by loyalty group
(bought one brand 2 or more times).

| RQ3 past-brand share | Shoppers | KG-only | Popularity | Actual |
|---|---|---|---|---|
| All ratings, loyal (2+) | 15,953 | 0.272 | 0.096 | 0.208 |
| All ratings, other | 41,424 | 0.185 | 0.048 | 0.100 |
| Ratings 4+, loyal (2+) | 13,702 | 0.219 | 0.094 | 0.215 |
| Ratings 4+, other | 34,889 | 0.152 | 0.047 | 0.105 |

The loyalty check at 3 or more is in the report. In all ratings the KG-only recommends
already-bought types and brands more often than shoppers actually buy them. In ratings 4+ it
is close to the actual shares, except for non-loyal shoppers' brands. These are descriptive
shares without intervals. No-facts control lists were not saved, so it has no shares.

## Also fixed after review (2026-11-27)

- The hub check finds the root category from the graph (the top-level category most products
  sit under) instead of a fixed name. On this graph it is `c:["Musical Instruments"]`, as before.
- Popularity is checked for both conditions before any setting runs, so a mismatch stops the
  run in the first minutes.
- `tests/test_kg_ppr.py` `EndToEnd` runs the whole runner, both modes, on a tiny staged
  dataset with a test-split file beside it. It records every file Python opens and fails if
  the test split is opened. It also checks that a test-split file inside the dataset folder
  stops the run, and that a Popularity mismatch stops it before any setting is saved.

## Not done in this step

- Contrasts against KG + GNN. They come from step 4. The LightGCN contrast was done on
  2026-11-28 (`docs/pre-step4-checks.md`): KG-only minus LightGCN NDCG@10 +0.0013 in both
  conditions, interval above zero. The old KG-only and old
  KG + GNN are retired and are not compared (amendment v3.2.0, `docs/retire-v2-amendment.md`).
- The hand-worked test uses a 4-node graph, not the plan's 3-node graph. It checks the same
  things.
