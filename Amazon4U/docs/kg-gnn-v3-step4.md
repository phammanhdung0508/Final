# KG + GNN on the v3 graph: step 4 runner and Kaggle adapter

> **Status: implemented, 2026-11-28. Not run.** Step 4 of Draft 6 in
> `docs/protocol-v3-amendment-proposal.md` needs the user's run approval. Nothing here
> launches a Kaggle job or trains on real data. The test split is never loaded.

## What step 4 trains

The core KG + GNN (`no_matrices` design, `configs/protocol-v3-plan.json`) and its no-facts
twin, on Musical_Instruments validation. That is 12 runs: 2 graphs, 2 feedback conditions
and seeds 42, 2026 and 3407.

| Runs | Graph | Model label in MLflow |
|---|---|---|
| 1 to 6 | `kg_v3`: the v3 graph of record without series and accessory links | KG + GNN |
| 7 to 12 | `no_metadata`: purchase links only | KG + GNN no facts |

Within each graph, runs go all ratings then ratings 4 or more, and seeds 42, 2026, 3407.

## Two gaps this closes

1. **`graph_check_run --graph kg_v3` trained on the KG-v1 graph.** `variant_graph` had no
   `kg_v3` branch and fell through to the KG-v1 builder, so the run would have recorded
   `kg_v3` while training on another graph. It now builds `graph_variants.KG_V3` from the
   v3 graph table. It drops the link types Draft 5 dropped (series, accessory), as the
   KG-only of record does. It checks that the table manifest matches the pinned SHA-256 and
   was built from the same dataset. An unknown graph name is now an error.
2. **The runner loaded retired v2 scripts.** It imported `per_user_ndcg` from
   `scripts.kg_v2_validation` and imported `scripts.graph_facts` at the top, which loads
   `scripts.kg_v2_facts`. The 2-line function now lives in the runner, and `graph_facts`
   is loaded only on the legacy `kg_v2_c` path. `multiautoresearch/adapters/amazon4u_graph_check.py`
   got the same lazy import, so the shared Kaggle code no longer loads retired modules.

## What each run records

The user asked on 2026-11-28 for every score to be recorded ("what if i want all scorce
record?", then "do so"). `graph_check_run.selected_record` keeps, from the selected epoch:

- the averages: NDCG and HitRate at 5, 10 and 20, and CatalogCoverage@10 (`selected_validation`);
- each shopper's NDCG and HitRate at 5, 10 and 20 (`per_user`);
- each shopper's top-20 list (`top_20`), which the RQ1 to RQ3 shares need;
- CatalogCoverage at 5, 10 and 20 from those lists (`selected_coverage`). The run stops with
  an error if coverage at 10 differs from the evaluator's value;
- the evaluator's eligible-user and warm-pool counts (`audit`).

Each run also saves its selected model, so every number can be checked again on CPU
(`graph_check_run.rescore`). The result file grows from about 2 MB to about 25 MB (a guess
from a KG-only part file with the same lists, 22 MB). That is under the collector's 64 MB limit.
Collecting the 12 results then needs no separate CPU step.

## The Kaggle adapter

`multiautoresearch/adapters/amazon4u_kg_gnn_v3.py` reuses the graph check's kernel, bundle
writer, result checks and collection.

- **Graph dataset.** The v3 graph table goes to its own private Kaggle dataset,
  `GRAPH_DATASET`. It is the table KG-only used (`data/processed/kg-v3-graph-mi-v8`),
  pinned by `GRAPH_MANIFEST_SHA256` = `c572f637…7e7c`. A bundle for any other table is
  refused. On the real data, the built graph has the manifest's counts for every kept link
  type and none for series or accessory, in both conditions. That check was run on CPU
  and built the graph only, with no training.
- **Every run is a final run** (`stage: final`), as the MLflow profile
  `kg-gnn-v3-training-v1` expects. Each run records every score (see above) and saves its
  selected model, so every number can be re-scored on CPU (`graph_check_run.rescore`).
- **Bookings.** `kg_v3` runs book 10,800 s, so a 100-epoch run fits. `no_metadata` runs
  book 7,470 s. A run still queued after 30 minutes is given up (`docs/kaggle-stuck-queue.md`).
- **Approval** is one user approval bound to the plan digest, the source bundle, both
  datasets, the graph manifest and the cap.

## Open choices for the user

These are agent recommendations, not agreed.

- **Learning rate 0.0005 for all 12 runs.** Step 4 has no tuning round. v2.2.0 tuned the
  same design over 0.0005, 0.001 and 0.002 and picked 0.0005 in all four graph and
  condition groups (`data/reports/nomatrix-training-v1/runs/`, runs 1 to 12). The rate sits
  at the low edge of the grid, so a lower rate was never tried.
- **Cap 43,200 s (12 GPU-hours).** Measured v2.2.0 times at 0.0005 were about 3,600 s for an
  extended-graph run and 1,260 s for a no-facts run. The v3 graph is about the same size
  as the extended graph (a guess that it trains at the same speed). The estimate is about
  6 × 3,600 + 6 × 1,260 + 12 × 300 s overhead ≈ 32,800 s, or about 9 GPU-hours. That is above
  the 6.5 GPU-hours in Draft 6. The cap leaves room for the last full booking.

## Before a launch

1. The user agrees the learning rate and the cap, and approves step 4.
2. `amazon4u_kg_gnn_v3 graph-upload-dir`, then `amazon4u_profile create-dataset` creates
   the private graph dataset. That is a Kaggle action and needs the same approval.
3. One bundle and launch per run, each with the approval file.

Tests: `tests/test_kg_gnn_v3_runner.py` and `tests/test_amazon4u_kg_gnn_v3.py`.
