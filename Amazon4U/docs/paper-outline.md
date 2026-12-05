# Paper outline: KG + GNN for Amazon product recommendation

Status: **drafted, CF framing** (rewritten 2026-12-04 at the user's request). The paper now asks
how much KG information improves a GNN recommender over collaborative filtering (LightGCN), and
why. The old model-comparison table (Table 1) and the sentence presenting the schema input as a
feature were removed; the model keeps the name SchemaHeteroGNN as a label. New results: the no-facts
GNN against LightGCN (`nofacts-vs-lightgcn.json`) and the "Where the gain comes from" section
(`why-kg-helps.json`). First draft: 2026-12-03. The draft is [`paper/kg-gnn-paper.tex`](paper/kg-gnn-paper.tex),
built to [`paper/kg-gnn-paper.pdf`](paper/kg-gnn-paper.pdf) (7 pages, ACM two-column). Every number
comes from [`numbers.json`](../data/reports/paper-v1/numbers.json) and
[`rq2-intervals.json`](../data/reports/paper-v1/rq2-intervals.json), made by `paper_numbers.py` and
`rq2_intervals.py` in the same folder, plus the run results they name. An independent reviewer
checked the draft against those sources and the code, and its findings were fixed.

Defaults the agent applied while the open choices below stay open: validation only, seed 42 only
for the full model (marked in every table), main question (a) answered with both the full model
at seed 42 and run 19's three seeds, three challenges with leakage under 3.4, ACM `sigconf`
format, and placeholder authors. RQ1 to RQ3 are now measured (item 1 of the work list is done).

## Decisions so far

| Decision | By | Status |
|---|---|---|
| Follow the structure of HetGNN (Zhang et al., KDD 2019, `/home/sunf/FSB/Final/Papers/Heterogeneous Graph Neural Network.pdf`): challenges C1 to C3 in the introduction, one method subsection per challenge, then experiments and analysis | user, 2026-12-03 | agreed |
| The main KG + GNN in the paper is `combined` (ideas A2, B and C, run 78), because it represents the full design. It ties run 19 (-0.0001, 95% CI -0.0006 to +0.0004) and is reported as a tie, not a win. Run 19 appears in the analysis | user, 2026-12-03 | agreed |
| The experiments answer the agreed research questions in [research-questions.md](research-questions.md) (frozen in protocol v2.2.0), not new ones. The agent's earlier draft questions (baselines, who benefits, ablation, sensitivity) become the Analysis section | user, 2026-12-03 | agreed |
| The paper covers all three categories in scope (`configs/dataset-scope.json`): Musical_Instruments, Toys_and_Games and Electronics. Only Musical_Instruments has been run, so every table keeps columns or rows for the other two and leaves their cells blank, marked "not yet run" | user, 2026-12-03 | agreed |
| The paper names the model SchemaHeteroGNN, the class name in `scripts/graph_variants.py`. The full model is the `combined` design; run 19's `buyers_full_weight` design is SchemaHeteroGNN-base, and runs 41 to 43 are SchemaHeteroGNN-base, no facts. "Schema" means the model takes the graph's node and relation types (`GraphSchema`) as input | user, 2026-12-03 | agreed |
| Figures: [`combined-model.pdf`](../data/visualizations/kg-gnn-v3-redesign/combined-model.pdf) is the architecture figure | user, 2026-12-03 | agreed |
| Figure 1 is now [`combined-model-shorter-version.pdf`](../data/visualizations/kg-gnn-v3-redesign/combined-model-shorter-version.pdf), three panels, after four fixes: sampled negatives shared per batch (not in-batch negatives), the user–fact pair in the legend, the attention heading names a product *v*, and the caption says two of four fact types are drawn and the small graphs are illustrative. The five-panel `combined-model.pdf` stays for slides | user, 2026-12-04 | agreed |

## Skeleton

### Abstract

### 1. Introduction

The challenges, each closing with a question in the HetGNN style:

- **C1. Facts out of reach, and uneven neighbourhoods.** Users link only to products, so
  brand, category, attribute and instrument family reach a user after two hops and two
  averages. Neighbourhood sizes range from thousands of buyers on a popular product to a few
  products on a brand. *How do we give each user direct, leakage-free access to facts and
  keep hub nodes from dominating?*
- **C2. No content, and learned weights overfit.** The protocol excludes product text, so
  nodes carry IDs only. Weight matrices memorize (0.0191 with them against 0.0306 without).
  *How do we learn node vectors from IDs alone without parameters that overfit?*
- **C3. Neighbours and relations matter unequally.** Buyers, brands and families should not
  count the same, and the earlier attention cut buyers to weights of 0.02 to 0.03. *How do we
  weight neighbours and relations without learned scoring weights?*

Figure 1: panel (a) of the architecture figure, marked with C1 to C3. Table 1 compares
LightGCN, KGAT, LightKG, HetGNN and ours on these properties: heterogeneous graph, KG facts,
attention, no projection matrices, direct user–fact links and leakage-aware masking. Other
models' columns are filled from their papers only. Then the contributions.

### 2. Problem definition

The collaborative knowledge graph `kg_v3` (six node types, seven relation pairs, counts in
the figure legend), the top-K task with full ranking, and the leakage rule: a training
target and every user–fact pair through it are hidden.

### 3. Method

- 3.1 User–fact pairs and the neighbour cap (C1). Ideas B and C.
- 3.2 ID embeddings with propagation that has no weights (C2). Follows LightGCN and LightKG.
- 3.3 Two-level attention with no parameters (C3). α within a relation, β across fact
  relations, buyers at full weight.
- 3.4 Objective and training. The softmax loss with batch negatives, the endpoint penalty,
  target-edge masking and epoch selection by NDCG@10.

### 4. Experiments

4.1 Setup: three Amazon Reviews 2023 categories, each evaluated on its own, with the published
`5core/last_out` split; the all-ratings condition, the split, metrics (NDCG@10;
HitRate@10 and CatalogCoverage@10), seeds 42, 2026 and 3407, the paired bootstrap, the
baselines (Popularity, LightGCN, KG-only personalized PageRank) and reproducibility.

The agreed questions from [research-questions.md](research-questions.md):

- **4.2 Main question. Does knowledge-graph information improve top-K recommendations over
  methods without it?** (a) KG + GNN with facts against the same model without them.
  (b) KG-only and KG + GNN against Popularity and LightGCN.
- **4.3 RQ1. Similar products.** How often do models suggest products of the same type as a
  past purchase, against the real rate of 19.1% (most specific category; one level up as the
  second check)?
- **4.4 RQ2. Shoppers with few purchases.** Does the KG help shoppers with 3, 4–5, 6–9 and
  10+ training purchases differently?
- **4.5 RQ3. Brand loyalty.** Do models recommend a shopper's brand more to loyal shoppers
  (same brand 2 or more times; 3 or more as a check), and do KG models do it better?

### Table layout across categories

Every results table has one block per category, in the order Musical_Instruments,
Toys_and_Games, Electronics. Toys_and_Games and Electronics cells stay blank ("not yet run")
until those categories are built and trained. No number from Musical_Instruments is copied
or assumed for them.

Table 2 (dataset) has one column per category. Musical_Instruments is filled from the
training graph `kg-v3-graph-mi-v8`. The other two stay blank: their raw files are downloaded,
but no graph has been built and their splits have not been counted. Counting them later uses
the training files only.

### 4.6 Analysis

- Ablation: run 19, ideas A2, B and C alone, and each fact type switched off at scoring.
- Design alternatives: restart propagation (idea A) with and without self-links.
- Popularity: product vector length against buyers, NDCG@10 by target buyer group, and
  catalog coverage.
- Sensitivity: softmax temperature (H9) and the length dial γ for KG + GNN and LightGCN.

### 5. Related work

Heterogeneous GNNs (R-GCN, HAN, HetGNN), KG recommenders (KGAT, KGCN, KGNN-LS, KGIN),
simplified GNNs (SGC, APPNP, LightGCN, UltraGCN, LightKG) and attention without parameters
(AGNN). Cite only papers that have been read.

### 6. Conclusion

Findings, then the limits: popularity is not solved, results so far for one of the three
categories, validation or test (see below), and IDs only.

## Work needed before writing results

1. **RQ1 to RQ3 are not yet measured for the new models.** The diagnostics record NDCG@10 by
   purchase groups 3–5, 6–10 and 11+, not RQ2's agreed 3, 4–5, 6–9 and 10+. Same-type rates
   (RQ1) and brand-loyalty measures (RQ3) are not computed for `combined`, run 19, LightGCN or
   KG-only. All of these can be computed on the laptop from saved models, on validation.
2. **Main question (a) for `combined`.** Run 19 has a no-facts twin (runs 41 to 43).
   `combined` does not. Either train one or answer (a) with run 19 and say so.
3. **Seeds.** `combined` has seed 42 only. Seeds 2026 and 3407 cost about $0.35 on Vast.ai.

4. **Fact coverage. Resolved 2026-12-04.** Both numbers are right for different brand
   definitions. The kg_v3 graph takes `details.Brand`, else `store`, and covers 24,430 of 24,556
   training products (99.5%). The RQ definitions use the KG-v1 brand, `details.Brand` only, which
   covers 16,992 (69.2%), so 31% have no KG-v1 brand. The paper states the graph's coverage, and
   its RQ3 caption says RQ3 uses the KG-v1 brands.

## Open choices for the user

1. Three challenges as in HetGNN, with leakage under 3.4, or a fourth challenge for leakage.
2. Train seeds 2026 and 3407 for `combined`.
3. Validation only, or a final test run under [final-test-plan.md](final-test-plan.md).
   A test run needs explicit approval.
4. The no-facts twin of `combined` (item 2 above).
5. Format (ACM two-column like HetGNN, or the course template), page limit and authors.

## Why the KG improves on CF (measured 2026-12-03)

`data/reports/paper-v1/why_kg_helps.py` (output `why-kg-helps.json`) splits validation users and
compares SchemaHeteroGNN-base (runs 19, 27, 28) with its no-facts twin (41, 42, 43) and with
LightGCN (21, 29, 30), seed-matched. Mean of three seeds; every per-seed interval agrees in sign
unless noted.

| Users whose validation purchase | Users | KG gain over no facts | Base minus LightGCN |
|---|---|---|---|
| is in a category they bought before | 12,122 | +0.0179 | +0.0166 |
| is in a new category | 44,245 | -0.0032 | -0.0029 |
| is from a brand they bought before | 5,356 | +0.0275 | +0.0255 |
| is from a new brand | 35,570 | -0.0035 | -0.0022 |
| has 5-19 training buyers | 18,188 | +0.0025 | +0.0010 (one seed's interval includes 0) |
| has 20-99 training buyers | 20,032 | +0.0059 | +0.0048 |
| has 100+ training buyers | 13,700 | -0.0065 | -0.0032 (one seed's interval includes 0) |

The KG gain is a trade. It raises the score for shoppers who return to a known category or
brand, and for products with 5 to 99 buyers, and lowers it for everyone else and for the most
popular products. The net is about +0.0013. The gain over LightGCN has the same shape, so the
KG is what separates the two models.

## AUC and macro-F1 in the paper (2026-12-04)

The user noted the paper did not report AUC or macro-F1, which were part of the agreed per-epoch
evaluation. `data/reports/paper-v1/auc_probes.py` (output `auc-probes.json`) recomputes the
sampled AUC and the fact-probe accuracy and macro-F1 for LightGCN, SchemaHeteroGNN-base with and
without facts (three seeds each) and SchemaHeteroGNN (seed 42), at each selected epoch, using
`EpochDiagnostics` with the same fixed samples. Run 78's AUC reproduces its recorded diagnostics.
Probe labels come from the kg_v3 graph for every model. The paper's Metrics paragraph defines
both and explains why F1@K is not reported (F1@10 = 2 x HitRate@10 / 11 with one target per user),
and Table 8 in the Analysis gives the values.

## How the KG is built, in the introduction (2026-12-04)

At the user's request the introduction now explains how the KG is built before the challenges,
with a one-column figure, [`kg-build.pdf`](../data/visualizations/kg-gnn-v3-redesign/kg-build.pdf).
It follows one real training product, B00DDXJKCA (Fender 355 picks): its raw metadata, the rules,
and its rows in `kg-v3-graph-mi-v8/graph-facts.parquet` (category Picks, brand Fender, attribute
material=celluloid, serves_family guitar, one training buyer). Coverage in the paragraph comes
from the same facts file: category 23,778, brand 24,430, attribute 19,016 and family 9,537 of
24,556 training products.
