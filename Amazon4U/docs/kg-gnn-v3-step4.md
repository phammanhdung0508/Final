# KG + GNN on the v3 graph: step 4 runner and Kaggle adapter

> **Status: implemented, 2026-11-28. Not run.** Step 4 of Draft 6 in
> `docs/protocol-v3-amendment-proposal.md` needs the user's run approval. Nothing here
> launches a Kaggle job or trains on real data. The test split is never loaded.

## What step 4 trains

The core KG + GNN (`no_matrices` design, `configs/protocol-v3-plan.json`) and its no-facts
twin, on Musical_Instruments validation, in both feedback conditions. The learning rate is
tuned as the agreed rule says (`docs/learning-rate-tuning-amendment.md`). That is 20 runs
in two batches.

| Batch | Runs | What |
|---|---|---|
| 1 | 1 to 12 | Tuning: learning rates 0.0005, 0.001 and 0.002 at seed 42, per graph and condition |
| 2 | 13 to 20 | Final: seeds 2026 and 3407 at the rate with the best tuning validation NDCG@10 of their group |

The selected tuning run is its group's seed 42 run, so each group ends with three seeds.
An exact tie keeps the earlier rate in the order 0.0005, 0.001, 0.002. A final run cannot be
bundled until its group's three tuning runs are collected.

| Graph | Model label in MLflow |
|---|---|
| `kg_v3`: the v3 graph of record without series and accessory links | KG + GNN |
| `no_metadata`: purchase links only | KG + GNN no facts |

Within batch 1, runs go `kg_v3` then `no_metadata`, all ratings then ratings 4 or more, and
the three rates in order. Batch 2 goes in the same graph and condition order, seeds 2026
then 3407.

**Decision, 2026-11-28.** The agent first proposed 0.0005 for all 12 runs with no tuning,
reusing the v2.2.0 choice. That broke the agreed tuning rule, and the agent said so. The
user chose to follow the rule ("Let follow your recommendation"). Draft 6 counted step 4
as 12 runs and about 6.5 GPU-hours. Tuning makes it 20 runs and about 12.4 GPU-hours.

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
Collecting the 20 results then needs no separate CPU step.

## The Kaggle adapter

`multiautoresearch/adapters/amazon4u_kg_gnn_v3.py` reuses the graph check's kernel, bundle
writer, result checks and collection.

- **Graph dataset.** The v3 graph table goes to its own private Kaggle dataset,
  `GRAPH_DATASET`. It is the table KG-only used (`data/processed/kg-v3-graph-mi-v8`),
  pinned by `GRAPH_MANIFEST_SHA256` = `c572f637…7e7c`. A bundle for any other table is
  refused. On the real data, the built graph has the manifest's counts for every kept link
  type and none for series or accessory, in both conditions. That check was run on CPU
  and built the graph only, with no training.
- **Stages.** Seed 42 runs are `stage: tuning` and seeds 2026 and 3407 are `stage: final`,
  as the MLflow profile `kg-gnn-v3-training-v1` expects. Each run records every score (see
  above) and saves its selected model, so every number can be re-scored on CPU
  (`graph_check_run.rescore`).
- **Bookings.** `kg_v3` runs book 10,800 s, so a 100-epoch run fits. `no_metadata` runs
  book 7,470 s. A run still queued after 30 minutes is given up (`docs/kaggle-stuck-queue.md`).
- **Approval** is one user approval per batch, bound to the batch number, the plan digest,
  the source bundle, both datasets, the graph manifest and the batch cap. A batch 1
  approval cannot launch a batch 2 run.
- **Ledger** in `data/reports/kg-gnn-v3-training-v1/runs/`, counted per batch. A run books
  its full booking until collected, then counts its runner time plus 300 s overhead.

## Cost and caps

These are agent recommendations, not yet agreed. They copy the v2.2.0 no-matrices
campaign, the same design on a graph of about the same size.

| | Batch 1 (tuning) | Batch 2 (final) |
|---|---|---|
| v2.2.0 measured use | 23,113 s | 21,597 s |
| Cap | 64,800 s (18 h) | 36,000 s (10 h) |

The estimate is about 44,700 s, or 12.4 GPU-hours, for both batches. That assumes the v3
graph trains as fast as the extended graph, which is not measured. The batch 1 cap covers
two runs in flight at their full 10,800 s booking. It is also the worst case if every run
reaches 100 epochs. A weekly Kaggle quota may not hold both batches, so batch 2 can wait
for the next week.

## Before a launch

1. The user agrees the caps and approves batch 1.
2. `amazon4u_kg_gnn_v3 graph-upload-dir`, then `amazon4u_profile create-dataset` creates
   the private graph dataset. That is a Kaggle action and needs the same approval.
3. One bundle and launch per run, each with the batch 1 approval file.
4. After all 12 tuning runs are collected, the user approves batch 2. Its runs then bundle
   at their group's selected rate.

Tests: `tests/test_kg_gnn_v3_runner.py` and `tests/test_amazon4u_kg_gnn_v3.py`.
