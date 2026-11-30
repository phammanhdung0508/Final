# Amazon4U

Amazon4U studies what a knowledge graph (KG) adds to top-K product recommendation. It
compares four methods on Amazon Reviews 2023: Popularity, LightGCN, KG-only and a
heterogeneous KG + GNN. Each category is evaluated separately, under two feedback
conditions (all ratings, and ratings of 4 or more).

Docs are listed by topic in the [docs index](docs/README.md).

**Fretline** is the proposed electric-guitar demo store. Its "Help me choose" feature
helps buyers filter guitars, compare them, and check the facts behind the shortlist.
See the [product brief](PRODUCT.md) and the [application docs](docs/README.md#fretline-application).
P1 (data) and P2 (the store without AI) are built in [`app/`](app/README.md), merged 2026-11-30. P3, a local shopping assistant with no live AI calls, was merged on 2026-12-01 (`make demo-assistant`).

## Research questions

Status: agreed with the user on 2026-10-30, replacing the 2026-10-27 version. The questions
are not frozen into a protocol snapshot yet. That happens before the test run, which needs
its own approval. Decisions, evidence and the previous version are in
[`docs/research-questions.md`](docs/research-questions.md).

- **Main question.** Does knowledge-graph information improve top-K recommendations over
  methods without it? It is answered two ways. (a) The same KG + GNN model is compared
  with and without the product facts. (b) KG methods (KG-only, KG + GNN) are compared with
  methods that use no KG (Popularity, LightGCN).
  - For example, if KG + GNN beats its no-facts version but loses to LightGCN, the KG
    helps the model that uses it, and a strong model without a KG still wins.
  - Part (b) alone mixes the facts with the model design. On validation, removing the
    facts costs KG + GNN about 14%, and LightGCN still scores highest.
  - The KG methods use the extended graph (brand, category, attributes, instrument
    families), agreed on 2026-10-30. It replaces the basic graph (brand, category). KG +
    GNN on it needs retraining.
- **RQ1. Similar products.** How often do the models suggest products of the same type as
  something the user already bought? Is that more or less than real shoppers, whose next
  purchase is the same type 19.1% of the time?
  - "Same type" is Amazon's most specific category, any brand. A Fender then a Yamaha
    solid-body guitar is the same type. Colour or size does not matter. Brand belongs
    to RQ3.
  - A second check goes one category level up, so a solid-body and a hollow-body electric
    guitar match (33.2%). It never goes higher. An electric and a classical guitar stay
    different types, because Amazon files them in separate branches.
  - For example, if a model fills 4 of a guitar owner's 10 suggestions with guitars of
    the same type (40%), it suggests the same type about twice as often as shoppers buy
    it.
- **RQ2. Shoppers with few purchases.** Does the KG help shoppers with short purchase
  histories more than shoppers with long ones? Shoppers are grouped by training purchases
  into 3, 4 to 5, 6 to 9, and 10 or more.
  - For example, Anna bought 3 things and Ben bought 12. Purchase data says little about
    Anna, but the KG still knows her guitar is a Fender. The KG's advantage should be
    bigger for Anna.
  - It tests the common claim that product facts help when purchase data is sparse. Each
    group has 10,000 to 17,000 shoppers. The data has no shopper with fewer than 3
    training purchases.
- **RQ3. Brand loyalty.** Can models detect brand-loyal shoppers, meaning shoppers who
  bought the same brand 2 or more times (3 or more as a check)? Do the models recommend
  that brand to them more than to other shoppers, and do they weigh brand more than
  product type? Is that closer to real behaviour, and do KG models do it better than
  models without a KG?
  - For example, a shopper who bought Fender strings and a Fender cable should see more
    Fender products. A shopper who switches brands should not.
  - Brand is a KG fact, and loyalty shows in the data. Loyal shoppers (13,016, or 23%)
    return to a past brand 22% of the time, against 6% by chance. They buy the same type
    29% of the time.

Notes:

- Three questions were dropped as future work. Complementary products has no reliable
  answer key: Amazon's `bought_together` field is empty, and the instrument-family tags
  come from an unchecked title rule that covers 39% of products. Old against recent
  interests is about time, not the KG. Re-buying the exact same product never happens in
  the training data.
- Purchase time, checked later as exploratory work on validation (2026-11-15): time helps
  through a "bought by the same shoppers" counter. Added to a saved model it gives about
  +26% NDCG@10. Building time into the KG + GNN itself does not help. It ties New KG + GNN
  and only shoppers with 10 or more purchases gain. See
  [`docs/time-signal-plan.md`](docs/time-signal-plan.md) and
  [`docs/time-gnn-plan.md`](docs/time-gnn-plan.md).
- All evidence above uses training data only. 86% of ratings are 4 or 5 stars, so "liked"
  adds little over "bought".
- The KG is small. It has 4 relation types, against 9 to 42 in the KGAT research
  benchmarks and thousands in industry product graphs. KG4RecEval (arXiv 2404.03164) found
  that KG recommenders often do no worse when the KG is removed.
- Graph enrichment options, including LLM fact extraction from `title`, `features` and
  `description`, are proposed and not approved. See
  [`docs/kg-metadata-enrichment-options.md`](docs/kg-metadata-enrichment-options.md).

## Current status (2026-10-30)

- Protocol `amazon4u-protocol-v2.1.0`, lifecycle state
  `IMPLEMENTATION_REGRESSION_VERIFICATION`. Deployment is NOT_AUTHORIZED.
- The 20-run Musical_Instruments campaign (LightGCN and KG + GNN) is finished. Results are
  validation only, and the test split has not been run.
- Validation NDCG@10, all ratings: LightGCN 0.0313, KG + GNN 0.0216, Popularity 0.0157,
  KG-only 0.0052. KG-only on the extended graph reaches 0.0067. See
  [`docs/kg-v2-enrichment-plan.md`](docs/kg-v2-enrichment-plan.md).
- KG + GNN graph check: the extended graph shows no clear difference from the basic
  graph, and removing all product facts costs about 14%. See
  [`docs/kg-gnn-graph-check-plan.md`](docs/kg-gnn-graph-check-plan.md).
- Next: a retraining plan for the test run (KG + GNN on the extended graph and the
  no-facts control), then freezing the research questions, then the test run. Each step
  needs approval.
- Earlier status notes, from O-OFFLINE through the D3 checkpoint work, are kept in
  [`docs/readme-status-history.md`](docs/readme-status-history.md).

Data scope: the full downloaded benchmark splits for Electronics, Toys_and_Games and
Musical_Instruments. Work starts on Musical_Instruments. See `configs/dataset-scope.json`.
Source: https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

## Reproduce

```sh
python scripts/download_5core.py --dry-run
python scripts/download_5core.py
# Set up analysis dependencies (Python 3.11+):
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scripts/inspect_data.py
.venv/bin/python scripts/audit_kg_inputs.py
.venv/bin/python scripts/audit_candidates.py
.venv/bin/python scripts/build_kg.py
.venv/bin/python scripts/validate_kg_splits.py
.venv/bin/python -m unittest discover -s tests -v
```

Run these from this directory. Paths default to this project's data directory, whatever the
working directory.
Downloader requires curl, pins the source revision per run, handles paginated listings,
resumes partial downloads, and verifies file sizes (not content hashes). Use
`--kind benchmark` or `--kind metadata` to download just one collection.

## Files

This list covers the first milestones. Later scripts are described in the docs that
introduced them (see the [docs index](docs/README.md)).

- `scripts/recommendation_core.py`: shared-evaluator subclass with guarded KG fallback, Popularity/KG-only scorers, negative sampler, reference loss/regularization, and learned-model re-exports.
- `scripts/recommendation_evaluation.py`: authoritative shared context/error and candidate/filtering/ranking/metrics engine.
- `scripts/learned_models.py`: Step 3a/3b LightGCN and Heterogeneous KG+GNN reference graph/propagation/scorer, loss-composition, masking, training guard and checkpoint manifest helpers.
- `tests/test_recommendation_core.py`: milestone I1 hand-calculated regression fixtures and isolation tests.
- `tests/test_recommendation_evaluation.py`: shared evaluator and adversarial candidate-isolation regressions.
- `tests/test_evaluator_integration.py`: core/shared API identity, guarded fallback and exact metric integration oracles.
- `tests/test_learned_models.py`: synthetic Step 3a LightGCN and training-harness foundation tests.
- `tests/test_heterogeneous_kgnn.py`: synthetic Step 3b Heterogeneous KG+GNN graph, masking, propagation, scorer and loss-composition tests.
- `data/raw/benchmark/5core/last_out/`: full train/valid/test interaction CSVs.
- `data/raw/raw_meta_<Category>/`: full product metadata Parquet shards.
- `data/raw/download_manifest_all.json`: source revision, file paths and sizes.
- `data/reports/inspection.json`: schemas, counts, examples, and metadata join coverage.
- `data/reports/kg-input-audit.json`: metadata quality, split integrity and cross-category timing.
- `data/reports/candidate-audit.json`: warm/cold, history-filtering and metadata vocabulary counts for both feedback conditions.
- `data/processed/kg-v1/`: structurally validated per-category training KGs and provenance manifest.
- `data/reports/kg-split-validation.json`: independent source/split validation.
- `data/*.log`: execution logs.

See [KG schema](docs/kg-schema.md), [audit findings](docs/kg-input-audit.md),
[graph configuration](configs/kg-v1.json) and the baseline-frozen
[evaluation protocol](docs/evaluation-protocol.md) and
[candidate/cold-start rules](docs/candidates-and-cold-start.md).
Metrics/ranking/reporting are frozen in `configs/evaluation-metrics.json`:
NDCG@10 primary; HitRate@10 and CatalogCoverage@10 secondary; NDCG/HitRate
at 5 and 20 supplementary, reported per category × feedback condition.
Graphs are built, and the Musical_Instruments models are trained (see "Current status").
The builder refuses to overwrite existing output; use `--output` for a new build.

The agreed collections total approximately **4.31 GB** (26 files). Older Books and
Home_and_Kitchen benchmark downloads remain untouched; they are not included in this total.
Raw files, processed graphs, the local virtual environment and execution logs are ignored by Git.
Human-readable documentation, configuration, scripts, tests and JSON reports remain trackable.

## Visualize a training-KG neighborhood

Requires the system Graphviz executable `dot` in addition to Python dependencies.

```sh
.venv/bin/python scripts/visualize_kg.py --category all
# Or specify a category/user and bound the view:
.venv/bin/python scripts/visualize_kg.py --category Musical_Instruments --max-products 4
```

Open `data/visualizations/Musical_Instruments.html` in a browser for zoom controls
and hover details. Electronics and Toys_and_Games have equivalent views. SVG,
PNG, Graphviz DOT and exact sampled JSON are saved beside each HTML file.
Use `--user-id` for a particular user's training neighborhood. The default selects
one bounded-degree user deterministically and shows up to six earliest training
products. This is an illustrative, non-random view, not the full graph or an
evaluation sample. All pictured nodes/edges come from persisted KG-v1 files.

## First inspection

| Category | Metadata rows | Benchmark interactions (all splits) |
|---|---:|---:|
| Electronics | 1,610,012 | 15,473,536 |
| Toys_and_Games | 890,874 | 3,861,886 |
| Musical_Instruments | 213,593 | 511,836 |

All interactions in these downloaded splits matched a metadata `parent_asin`.
CSV columns: `user_id`, `parent_asin`, `rating`, `timestamp`.
Benchmark CSVs do **not** contain full review text.

Metadata includes titles, feature/description lists, categories, price, store,
images and other fields. `details` is a string, not a typed attribute dictionary;
inspect/parse its contents before constructing KG relations. Do not equate
`store` with brand without checking the records.

The approved research scope uses full downloaded splits, not a 1,000-interaction
sample. Tiny fixtures serve correctness tests only. Any future resource-driven
subset requires an approved, reproducible scope amendment before comparative
results. Published 5-core guarantees should not be assumed to hold on the
training split alone.

Use training interactions only when constructing the recommendation interaction
graph. Product-level `average_rating` and `rating_number` can incorporate future
reviews; do not use them as temporally safe features without addressing leakage.
Check the source dataset's usage terms and citation guidance before redistribution.
