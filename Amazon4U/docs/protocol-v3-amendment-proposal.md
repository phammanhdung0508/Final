# Proposal: protocol v3.0.0 (current methods only)

Status: **approved by the user 2026-11-25** as protocol `amazon4u-protocol-v3.0.0` ("About six
drafts, yes, approved"; "You may start step 1 please"). Frozen in `configs/protocols/v3.0.0/`;
machine-readable plan in `configs/protocol-v3-plan.json`. Direction first agreed 2026-11-15 ("The
results v2.2.0 still there. but we will go to new version even if it run all score again.").
Later changes need a new amendment and version. The freeze authorizes no build or run.

User requests (2026-11-15):
- "First, KG-v1 need to outdate it, dont use it in future run to compare."
- "KG-Only, like the name it should whole KG link not just fact, should it also include brands,
  categories, shopper, ..."
- "update it" (the protocol and the core-model rules) and "replace it too, same reason with
  KG-v1. treat it as old appoarch."
- "write a plan for version v3.0.0 amendment proposal. It will be a docs we can update further."

## Decision on direction (user, 2026-11-15)

The project moves to v3.0.0 whatever the exploratory results show. v2.2.0 results stay on
record. Every method is scored again under v3.0.0. The agent advised running the whole-graph
KG-only as an exploratory check first and moving to v3.0.0 only if it showed a gain worth
confirming; the user chose to move to v3.0.0 regardless. Two months remain before the report.

Scoring again under v3.0.0 means:
- **Musical_Instruments: validation only.** Its test split was used once under v2.2.0.
  Scoring it again on test would be a second look at the same test data, which the project
  rules forbid (no favourable-result retries) and which would weaken both results.
- **A v3.0.0 final test needs a fresh category**, frozen before any of its results are seen
  (D4).

## Why a new version

The frozen protocol `amazon4u-protocol-v2.2.0` (`configs/protocols/v2.2.0/`, final test plan
`docs/final-test-plan.md`) still names methods and a graph that the project has moved past. The
user wants future comparisons to use only current methods. Frozen snapshots are byte-protected
and are never edited, so the change is a new version. It changes core methods and the core
graph, which the project rules count as a **major** change: v3.0.0.

## What v2.2.0 says now (facts, checked 2026-11-15)

| Item | v2.2.0 |
|---|---|
| Core methods | Popularity, LightGCN, KG-only, KG + GNN (frozen design, with relation matrices) |
| Graph named in the core rules | KG-v1 (User, Product, CategoryPath, Brand; 4 relations), in `AGENTS.md` and `docs/kg-schema.md` |
| Graph actually used in the final test | **Extended graph (KG-v2 + C)** for KG-only and KG + GNN (`docs/final-test-plan.md`, method table) |
| KG-only | Facts only: IDF profiles of each shopper's own purchases, cosine with candidates (`docs/kg-only-scoring.md`); never uses other shoppers |
| New KG + GNN (no matrices) | Labelled variant, with a no-facts twin; tested on Musical_Instruments |
| Final test | Musical_Instruments, run once (`docs/final-test-results.md`); the test split is used up |

So KG-v1 is no longer used by any current method. It survives in the rule text, in
`docs/kg-schema.md`, and in older results (for example `data/reports/training-mi-v1/`).

## Proposed changes

| ID | Change | Status |
|---|---|---|
| C1 | **Retire KG-v1.** The extended graph (KG-v2 + C) is the only research graph. KG-v1 is "earlier approach": its results stay on record, labelled, and are not used in new comparisons | Asked by the user |
| C2 | **Replace KG-only with a whole-graph method.** The new KG-only ranks products by walking the whole extended graph from the shopper, through purchases, other shoppers, categories, brands, attributes and instrument families, with no training. The current facts-only KG-only becomes "earlier approach" | Asked by the user; method details open (D3) |
| C3 | **A no-facts control for the new KG-only.** The same walk on purchases only. Without it, the facts' effect cannot be shown | Agent recommendation; **agreed by the user 2026-11-24 (D2)** |
| C4 | **New KG + GNN becomes the core KG + GNN.** The frozen design (with relation matrices) becomes "earlier approach". Its no-facts twin stays as the control | Agent recommendation; **agreed by the user 2026-11-24 (D1)** |

Agent recommendation for C2's method (to be settled in its own plan, D3): personalized PageRank,
a random walk with restart from each shopper's training purchases over the extended training
graph. It is a standard, training-free graph method, and it contains the "bought by the same
shoppers" counter from `docs/time-signal-plan.md` as a special case.

## Known weaknesses of the current extended graph (checked 2026-11-15)

Measured on the loaded graph (`docs/kg-neo4j-viewer.md`) unless marked otherwise.

| ID | Weakness | Evidence | Agreed to be an issue |
|---|---|---|---|
| W1 | **Shallow structure.** Facts are single-step links from a product to a shared fact node. No product-to-product links and no fact-to-fact links except the category tree (631 child-of links). Products connect only through shared hubs (a brand, a category, a shopper) | Schema; 68% of links are purchases | User, 2026-11-15 ("it still a issue with current KG") |
| W2 | **Brand names not resolved.** Variants are separate nodes: "Fender" (794 products) and "Fender Musical Instruments Corp." (1), "Gibson" and "Gibson Gear", "Dunlop" and "JIM DUNLOP" | A rough suffix rule finds 54 split brands; 127 products (0.5%) sit on the smaller name. The rule misses some, such as Dunlop | Yes |
| W3 | **Single-product brands.** 2,169 of 4,190 brands have one product, so they link nothing | Count | Yes |
| W4 | **Every ancestor category is linked, creating hub nodes.** 4.5 category links per product (up to 7). "Musical Instruments" is linked to 23,709 products (96.6%), "Instrument Accessories" to 11,442 (46.6%), "Guitar & Bass Accessories" to 7,479 (30.5%). The GNN averages all category links equally, so a hub may dilute specific category information (guess, not measured). An undamped graph walk would be drawn to these hubs. KG-only is not much affected: its IDF weighting gives "Musical Instruments" a weight of about 1.0 against about 8.7 for a 10-product category | Neo4j counts. Hub nodes dominate plain path counts (Negro, §4.3, degree-weighted path counts); linking every ancestor can change graph-analytics results substantially (Hogan et al., §4.3.1, §5.1.5) | User, 2026-11-15 ("the issue is real according to .pdf docs") |
| W5 | **Coarse or partial facts.** Attributes 77% coverage and broad (`color=black`); instrument family 39% coverage, 12 values | Count | Yes |
| W6 | **Facts add little to New KG + GNN.** With vs without facts: tie with all ratings, +4% with ratings 4+ | `docs/kg-gnn-overfit-check-plan.md` | Finding |
| W7 | **Category clutter: two separate category trees and some gaps.** Every categorised product has exactly one category path, but the paths start from two roots, "Musical Instruments" and "Instrument Accessories". Instruments and their accessories (a guitar and its strings) therefore share no category node. 778 products (3%) have no category | Neo4j: 23,778 products with a category, 0 with more than one path; 2 root categories | Raised by the user, 2026-11-15 |
| W8 | **Instrument family comes from a keyword rule, not an ontology.** `scripts/relation_lift.py` `instrument_roles`: "is" a family comes from a hand-made category list, "serves" a family from words after "for" in the title. 12 families, 39% of products, accuracy not checked in full (the README calls it "an unchecked title rule") | Code; coverage count | Raised by the user, 2026-11-15 |

Reading (agent): W1 to W5 are consistent with W6. Negro (Appendix C.2) warns that noisy or
unreconciled data "can easily overwhelm the benefits of the signal". Hogan et al. (§7.2.1)
treat interlinking as part of completeness; that is related to W1, not a direct verdict on
graphs like this one.

## KG quality standard (agreed by the user, 2026-11-15)

User: "yes, our KG should follow `Accuracy, Coverage, Coherency and Succinctness`". The v3.0.0
graph is judged on the four quality dimensions of Hogan et al., *Knowledge Graphs*, §7
("fitness for purpose"). Each dimension gets measurable checks, reported for the current graph
and for every changed graph, so improvements are shown with numbers.

| Dimension (Hogan §) | Check for v3.0.0 | Current value | Linked weakness |
|---|---|---|---|
| Accuracy, semantic (§7.1.2) | Hand-check a fixed random sample of instrument-family links and merged brands; report the share correct | Not measured for families; 15-product check in `docs/kg-v3-relations-audit.md` found most "serves" links correct | W8, O1 |
| Accuracy, timeliness (§7.1.3) | State that product facts are a 2023 snapshot; no check possible from the data | Limitation | — |
| Coverage, property completeness (§7.2.1) | Share of products with a category, brand, attribute, family | 97% / 99.5% / 77% / 39% | W5, W7 |
| Coverage, linkability (§7.2.1) | Share of fact nodes linked to 2 or more products; share of products that share at least one fact with another product | Brands: 48% have 2 or more products | W1, W3 |
| Coherency (§7.3) | Build-time checks: no duplicate pairs, no unknown ids, every reverse link mirrors its forward link | Passing (existing build and export checks) | — |
| Succinctness, representational conciseness (§7.4.2) | Number of redundant brand nodes (name variants) | 54 split brands (rough rule) | W2, O1 |
| Succinctness, conciseness (§7.4.1) | Category links per product; share of products linked to the largest hub | 4.5 per product; 96.6% linked to "Musical Instruments" | W4, O2 |
| Fitness for purpose (§7) | Each link type kept only if removing it lowers validation NDCG@10 | Facts as a whole tie for New KG + GNN (all ratings) | W6, O4 |

The checks and their thresholds are fixed before any v3.0.0 result is seen.

## Options from the two KG books (2026-11-15)

Read: Hogan et al., *Knowledge Graphs* (`Papers/Knowledge Graphs.pdf`), and Negro,
*Knowledge Graphs and LLMs in Action* (`Ebooks/`). Page references come from two read-only
reading passes and should be checked before they are cited.

| Option | Addresses | Source | Status |
|---|---|---|---|
| O1 Brand resolution: normalise names (lowercase, drop company endings as stopwords), pair names that are similar and share neighbours, group them, keep the original names linked to one canonical brand, report the graph before and after. Rule fixed before any v3.0.0 result | W2 | Hogan §8.1.3, §7.4.2; Negro §6.1.4, App. C.2.2 | Agent recommendation; **Agreed by the user 2026-11-25: goes into the v3.0.0 graph** |
| O2 Link each product to its most specific category only; reach ancestors through the category tree. Tested as an option, not assumed | W4 | Negro §3.5; Hogan §5.1.5 warns the choice can change results "radically" | Agent recommendation; **Agreed by the user 2026-11-25: goes into the v3.0.0 graph** |
| O3 New KG-only as a path-based score: degree-weighted path counts (DWPC), which damp hub paths and include the co-purchase path, or personalized PageRank with a tuned restart rate | W1, W4 | Negro §4.3, §10.2.2; Hogan §5.1.1, footnote 25 | For D3 |
| O4 Start from a minimal graph and keep a relation only if an ablation shows it helps | W5, W6 | Negro App. C.2 | Agent recommendation |
| O5 Add real product-to-product or fact-to-fact relations (same series, accessory for, brand parent company) from titles, descriptions or an LLM | W1, W7, W8 | Both books describe extraction | Large. **In v3.0.0, agreed by the user 2026-11-25 (D6)**; its extraction method gets its own plan before any build |
| Per-link attention (GAT) | W4 | Negro §12.2.5: GAT was the weakest encoder in the book's own test | Low priority |

## Known weaknesses of New KG + GNN (checked 2026-11-25)

W1 to W8 are weaknesses of the graph. M1 to M5 are weaknesses of the model, from saved
validation results. No new run was made. Some may come from the graph (M3 and M4 from W4 to
W6), so fixing the graph may fix them.

| ID | Weakness | Evidence (validation) | Measured or guess |
|---|---|---|---|
| M1 | **Narrow recommendations.** It leans towards popular products | CatalogCoverage@10 12.6% against LightGCN 31.6% (all ratings); 15.2% against 29.4% (ratings 4+) | Measured |
| M2 | **Too much "same type" and "same brand".** Real shoppers do this less; LightGCN is closer to them | Same type: 31.6% against 21.5% real (LightGCN 24.3%). Past brand, loyal shoppers: 31.0% against 20.8% real (LightGCN 19.5%). `data/reports/rq13-validation-check-v1/` | Measured |
| M3 | **Product facts are barely used** | With against without facts: −0.00004 (tie, all ratings); +0.00125 [+0.00061, +0.00197] (ratings 4+). Same as W6 | Measured |
| M4 | **All neighbours count equally.** A product's link to "Musical Instruments" (96.6% of products) weighs as much as a link to a small, specific category | Model design (mean per relation); linked to W4 | Guess, not measured |
| M5 | **Two fixes tried did not help.** Relation-level attention (HAN-style, per product, over direct relations) and purchase-time weights | Attention: tie or worse against New KG + GNN (`docs/attention-variant-plan.md`). Time: tie, below LightGCN (`docs/time-gnn-plan.md`) | Measured |

Already tested, do not repeat: removing ReLU (0.0286) and averaging the layers (0.0283)
were both worse than New KG + GNN (0.0306), validation, all ratings, seed 42
(`docs/kg-gnn-overfit-check-plan.md`, "Result").

### Reading from three GNN papers (2026-11-25)

Read: Yang et al., *Simple and Efficient Heterogeneous Graph Neural Network* (SeHGNN, AAAI
2023); Wang et al., *Heterogeneous Graph Attention Network* (HAN, WWW 2019); Chen et al.,
*LightGNN: Simple Graph Neural Network for Recommendation* (WSDM 2025), all in `../Papers/`.
Page and table references come from read-only reading passes and should be checked before
they are cited. SeHGNN and HAN test node classification on features, not top-K
recommendation on ID embeddings, so their numbers are direction only.

Why M5 attention did not help (agent reading):

- SeHGNN (Intro p. 2, Table 2 p. 3): models that mix relation types at every layer do worse
  than one layer with longer metapaths kept apart ("multi-layer networks fuse semantics per
  layer"). Our 2-layer model mixes them in every layer. DBLP macro-F1: (1,1) 85.06 against
  (2,) 88.18.
- HAN (Sec 4.2, Eq 7): semantic attention gives one weight per metapath for the whole graph,
  averaged over nodes. Ours gave a weight per product, learned from ID embeddings. HAN's own
  ablation (Table 3): semantic attention adds −0.9 to +2.2 macro-F1 and sometimes loses; it
  matters when one metapath clearly dominates (Sec 5.6).
- Our category summary is close to the same vector for every product (the hub, W4), so
  attention has little to choose between.

Options for v3.0.0 (agent recommendation; each needs its own approval before any run):

| Option | Source | Addresses | Cost |
|---|---|---|---|
| G1 Link each product to its most specific category only (same as O2; **agreed 2026-11-25, D6**) | SeHGNN, HAN (hub reasoning); LightGNN (noisy edges) | M4, maybe M3; W4 | Low: graph change only; helps every model, including the new KG-only |
| G2 One layer with separate metapath vectors (User–Product–Brand–Product, User–Product–leaf Category–Product, User–Product–User–Product, self), fused at the end | SeHGNN (Methodology p. 5); HAN (metapaths, Table 2 p. 6) | M3, M2 (guess) | Medium: new design, GPU runs. Brand and category metapaths make large product groups; neighbour sets need a cap |
| G3 Score distillation: an extra loss that copies the trained LightGCN's scores | LightGNN (Sec 3.2, Eq 5) | small NDCG gap to LightGCN | Low to medium |
| G4 Uniformity loss that spreads product vectors | LightGNN (Sec 3.3, Eq 9–10) | M1 (guess; the paper reports no coverage) | Medium |
| G5 Neighbour (node-level) attention without learned matrices: inside each relation, weight each neighbour by a softmax of the dot product of the two ID vectors, so no new matrices are added. Proposed by the user (2026-11-25) because our graph has many link types and many neighbours of mixed value inside one relation | HAN (Sec 4.1, Eq 2–4; Table 3: node-level attention helped more than semantic attention). SeHGNN (Table 1, p. 3) found it "not necessary" | M4: in `belongs_to`, a product's hub category and its leaf category are neighbours in the same relation, so this is the only attention that can down-weight the hub. Also a user's purchases of mixed relevance | Medium: new design, GPU runs. Risks: it may favour popular neighbours (M1); a learned matrix version would bring back the early overfitting. Test against G1, which removes the hub without attention |

Not recommended:

- LightGNN's edge and embedding pruning and its added h-hop edges. It is mainly a
  compression paper. With a hub linked to 96.6% of products, 2-hop edges link nearly
  everything. Its student beating its LightGCN teacher by about 37% (Amazon-Books, Table 2)
  suggests a weak teacher.
- Removing ReLU or averaging layers, as SeHGNN's linear propagation suggests. Already tested
  and worse (above).

Order agreed by the user 2026-11-25 ("try all each one to another from G1 - G5"): G1 goes into the graph (D6). G2, G3, G4 and G5 are then tried one at a time, in that order, on validation (D7). Each needs its own run approval.

## What stays the same

- Data scope and the publisher's split (leave last two out); no re-split.
- Popularity and LightGCN as baselines, unchanged.
- Metrics, tie rule, candidate and cold-start rules, seeds 42 / 2026 / 3407, the paired
  bootstrap (10,000 resamples, seed 12345).
- Leakage rules. The walk uses training links only. It needs no batch masking because nothing
  is trained, but it must never see a validation or test purchase.
- The research questions (`docs/research-questions.md`). Only the methods that answer them change.

## What happens to existing results

- **v2.2.0 results stay valid as v2.2.0 results**, including the Musical_Instruments final test.
  They are labelled with their version and are not rewritten.
- The new KG-only has no result yet; the core KG + GNN (C4, agreed) has validation and
  test results as the former labelled variant.
- **The Musical_Instruments test split is used up.** Under v3.0.0, new Musical_Instruments
  results are validation only. A v3.0.0 final-test claim needs a fresh category, such as
  Toys_and_Games, with its own frozen test plan (D4).

## How it is applied (after approval)

1. Write `configs/protocols/v3.0.0/` with a snapshot and `baseline-manifest.json` whose
   predecessor is v2.2.0, following the earlier versions' format. v2.2.0 is not touched.
2. Update `configs/protocol-lifecycle.json` to `amazon4u-protocol-v3.0.0`.
3. Update the current rules: `AGENTS.md` ("Agreed core models", "Data and graph invariants",
   current state), `docs/models-and-baselines.md`, `configs/model-suite.json`,
   `docs/kg-schema.md`. Mark `docs/kg-only-scoring.md` and the frozen-design encoder text as
   earlier approach, without editing frozen copies.
4. Update the tests that check the protocol and the frozen files
   (`tests/test_protocol_lifecycle.py` and related), in a worktree, with the full suite passing.
5. Follow the section "New KG-only: personalized PageRank" below for the new KG-only (C2, C3)
   before any code or run.

Steps 1 to 4 change rules and files only. They authorize no training, no Kaggle run and no
test-split use.

## New KG-only: personalized PageRank (C2, C3, D3)

Status: **method agreed** (D3, user, 2026-11-24); the details below are proposed and are
discussed with the rest of this proposal. Work starts only after the v3.0.0 discussion is
finished (user, 2026-11-24).

**Method.** For shopper u: `r = α·e_u + (1 − α)·r·P`. `e_u` puts all weight on u's node; `α`
is the restart rate. `P` is the walk matrix of the extended training graph: all 6 node types
and 7 link types, walked both ways. Purchase links weigh 1, fact links weigh `w`; each row is
divided by its total. Products are ranked by `r`; the shared evaluator removes the shopper's
training items (score descending, then `parent_asin`). No training, deterministic. Fixed step
count `T = ceil(ln 0.001 / ln(1 − α))`: 43, 20 and 10 steps for α = 0.15, 0.3, 0.5.

Example: An → Fender strings → Fender (brand) → Fender cable; An → Fender strings → Binh (also
bought them) → capo. Products reached often through short paths rank high.

**No-facts control (C3):** the same walk with `w = 0` (shoppers, products, purchases only).

**Settings, fixed before any result:**

| Setting | Values, in tie order |
|---|---|
| Restart rate α | 0.15, 0.3, 0.5 |
| Fact-link weight w | 0.5, 1, 2 |
| No-facts control | w = 0, same three α |

12 settings per condition (9 with facts, 3 without). The best with facts and the best without
are each chosen by validation NDCG@10 per condition; an exact tie keeps the first.
Hub check, report only: the chosen setting without the "Musical Instruments" node (W4).

**Data and leakage.** Training purchases and approved facts only (`variant_graph(...,
'kg_v2_c', condition, ...)`); the test split is not loaded. Ratings ≥ 4 uses only 4- and 5-star
purchase links. Nothing is trained, so no target masking is needed. Shoppers with no purchase
links get the shared Popularity fallback, counted.

**Reported (validation, Musical_Instruments).** NDCG@10, HitRate@10, CatalogCoverage@10, @5 and
@20 for every setting; fallback and eligible counts. Paired bootstrap (10,000 resamples, seed
12345, 95%) on NDCG@10 and HitRate@10 for the new KG-only minus: no-facts control, old KG-only,
Popularity, LightGCN, New KG + GNN. RQ1 and RQ3 shares (`scripts/rq_behaviour.py`).

**Expected.** The walk passes through other shoppers, the signal LightGCN learns from, so the
new KG-only will likely beat the old one mostly through purchases. The no-facts control shows
the facts' share. PPR favours products with many links, so coverage may fall.

**Code and tests** (worktree `kg-only-ppr`): `scripts/kg_ppr.py` (walk matrix, batched walk,
resumable parts), `scripts/kg_ppr_validation.py` (all settings, report in
`data/reports/kg-only-ppr-v1/`), `tests/test_kg_ppr.py` written first: a hand-worked 3-node
graph, rows sum to 1, `w` changes only fact links, `w = 0` equals a purchases-only graph, step
count formula, no low-rated links in the ≥ 4 graph, deterministic, held-out files never opened.

**Cost estimate**, measured before the full run: about 1.16 million link entries both ways;
batches of 512 shoppers, peak memory under 1 GB; roughly 6 to 12 CPU hours for all settings.
No Kaggle.

**Steps.** 1: tests and code in the worktree. 2: time one batch on training data. 3: run all
settings on validation. Steps 2 and 3 use real data and need the user's approval.

## Drafts to approve before v3.0.0 starts (2026-11-25)

Status: **all six agreed by the user 2026-11-25** ("About six drafts, yes, approved"). They
were asked for the same day ("ok start the six drafts"). This includes reusing the v2.2.0
Popularity and LightGCN Musical_Instruments validation runs (Draft 6). Each one is fixed before any v3.0.0 result is seen. Nothing here
authorizes a build or a run.

### Draft 1: quality thresholds for the v3.0.0 graph

The graph is built, then checked. If a check fails, the build rule is fixed and the graph is
rebuilt before any run. Thresholds are not changed to make a check pass.

| Dimension | Check | Current | Threshold for v3.0.0 |
|---|---|---|---|
| Accuracy, semantic | Hand-check 50 random merged brands (seed 20261125) and 50 random links of each O5 relation | Not measured | At least 90% correct for each |
| Accuracy, semantic | Hand-check 50 random instrument-family links | Not measured | Report the share correct; below 80% means W8 is stated as a limit in the report |
| Coverage, property completeness | Share of products with a category, brand, attribute, family | 97% / 99.5% / 77% / 39% | Not lower than now for any of them |
| Coverage, linkability | Share of brand nodes with 2 or more products | 48% | Higher than now (brand merging should raise it) |
| Coherency | No duplicate pairs, no unknown ids, every reverse link mirrors its forward link | Passing | Passing (hard fail) |
| Succinctness, representational | Brand name variants left (same rough suffix rule as W2) | 54 | 10 or fewer |
| Succinctness, conciseness | Category links per product; share of products on the largest category node | 4.5; 96.6% | Exactly 1 per categorised product; no category node on more than 50% of products |
| Fitness for purpose | Draft 5 | Facts tie for New KG + GNN | Draft 5 rule |

The hand checks are done by the agent and shown to the user with the sample, so the user can
check them.

### Draft 2: how O5 finds new product-to-product links

Data: training products only, and only their `title`, `features` and `description` (100%, 95%
and 72% coverage, `docs/kg-metadata-enrichment-options.md`). `bought_together` stays excluded
(leakage rule).

Candidate relations:

| Relation | Meaning | How it is found |
|---|---|---|
| `same_series` | Two products of one product line (for example two Fender Player Stratocasters) | Same merged brand plus the same series words in the title, from a fixed rule |
| `accessory_for` | Product A is made for product B (strings for a guitar model) | A's text names B's brand and model ("for Yamaha P-45") |
| `brand_parent` | Brand A belongs to brand B (Squier to Fender) | Small hand-made list, checked against each brand's products |

Order, as the user agreed for the earlier relation audit (`docs/kg-v3-relations-audit.md`,
"rules first, measure lift, then an LLM for what rules miss"):

1. Rules first, with `scripts/relation_lift.py`'s lift method on training purchases. A relation
   is built only if its lift is 1.5 or more and it links at least 1% of products.
2. An LLM only for what rules miss, and only after its own approval. Product metadata is
   public, but sending it to an outside service is still an outward step, and its cost is
   unknown.
3. Each built relation passes the 90% hand check in Draft 1.

A relation that fails step 1 or 3 is left out and recorded. O5 may end up adding nothing.

`accessory_for` (user, 2026-11-25): "accessory_for I can ask my other llm to link. your job is
provide prompt and tool agent can use, finally review it." The user's own LLM agent finds the
links; this project supplies the tools, the prompt and the review (worktree `accessory-links`:
`scripts/accessory_links.py`, `tests/test_accessory_links.py`, `docs/accessory-for-linking.md`).
The export on real data runs after O1 and needs approval. The same lift and 90% hand-check
rules apply.

### Draft 3: comparisons with confidence intervals

Paired bootstrap as in v2.2.0: 10,000 resamples, seed 12345, 95% percentile intervals, on
seed-averaged per-user NDCG@10 and HitRate@10, per feedback condition. Intervals are
unadjusted and descriptive.

Musical_Instruments validation (v3.0.0 graph):

| Contrast | Answers |
|---|---|
| KG + GNN − Popularity | Does it beat the simple baseline? |
| KG + GNN − LightGCN | The "promising" gate (D4) |
| KG + GNN − new KG-only | GNN against walk |
| KG + GNN − KG + GNN no facts | Facts effect in the GNN |
| new KG-only − Popularity | Does the walk beat the simple baseline? |
| new KG-only − LightGCN | Walk against learned purchases |
| new KG-only − no-facts walk | Facts effect in the walk |
| v3.0.0 KG + GNN − v2.2.0 New KG + GNN | Did the v3.0.0 changes help? |

That is 8 contrasts × 2 metrics × 2 conditions = 32 intervals. G2 to G5 keep-or-drop tests
(D7) are reported separately, one interval each.

Electronics final test: the same first 7 contrasts (no v2.2.0 model exists there), 28
intervals, frozen in the Electronics test plan before any Electronics result.

### Draft 4: note on optimistic validation scores

Text for the report: "On Musical_Instruments, every v3.0.0 choice (the graph rules, the
PageRank settings and G2 to G5) was made on the validation split, and the v3.0.0 scores are
reported on the same split. They are therefore likely optimistic, and small differences may
not hold on new data. Only the Electronics test, frozen before its results were seen, is a
fair estimate. The v2.2.0 Musical_Instruments test results were not reused."

### Draft 5: keep a link type only if removing it hurts

Run with the new KG-only, which needs no training. GPU-trained KG + GNN is not used for this,
because a retrain per link type costs about 6 link types × 6 runs.

1. Take the chosen PageRank setting (best with facts, per condition).
2. For each fact link type (category, brand, attribute, family, and each O5 relation), run the
   walk with that type's weight set to 0. Purchase links are always kept.
3. Keep a link type if removing it lowers NDCG@10 with a paired interval below zero in at
   least one condition. Otherwise drop it from the v3.0.0 graph and record that.
4. Done once, before G2 to G5 and before any KG + GNN v3.0.0 run.

Limit, stated: a link type that does not help the walk might still help the GNN. This is
accepted to save GPU time and stated in the report.

Cost: about 6 to 8 extra walks per condition, roughly 0.5 to 1 CPU hour each (from the 6 to 12
hour estimate for 12 settings). No Kaggle.

### Draft 6: run order, cost and schedule

The report is due around mid-January 2027 (two months from 2026-11-15). The order makes sure a
complete result exists even if later steps do not finish.

| Step | Work | Compute | Target |
|---|---|---|---|
| 1 | v3.0.0 protocol files and rule updates (steps 1 to 4 of "How it is applied"), in a worktree | none | by 2026-11-29 |
| 2 | O1 and O2 graph rules, O5 rules and lift (Draft 2), build, quality checks (Draft 1) | CPU | by 2026-12-06 |
| 3 | New KG-only: tests, code, grid, link-type check (Draft 5) | CPU, about 10 to 20 h | by 2026-12-13 |
| 4 | KG + GNN and its no-facts twin on the v3.0.0 graph: 2 conditions × 3 seeds × 2 models = 12 runs | about 6.5 GPU h | by 2026-12-16 |
| 5 | G2 to G5 one at a time (D7): 6 runs each (2 conditions × 3 seeds) | about 4 to 10 GPU h each, unmeasured | by 2026-12-31 |
| 6 | "Promising" gate (D4) on Musical_Instruments validation | none | 2027-01-02 |
| 7 | If promising: Electronics profiling, budget approval, frozen test plan, one test run | unmeasured, large | by 2027-01-10 |
| 8 | Write-up | none | by mid-January 2027 |

Popularity and LightGCN use purchases only, which v3.0.0 does not change. Agent recommendation:
reuse their v2.2.0 Musical_Instruments validation runs and say so, instead of retraining
LightGCN. On Electronics they are run fresh.

Kaggle limit: 30 GPU hours a week. Step 5 is the first to cut if time runs short; the final
model is then the best one so far. Each step with real data or GPU still needs its own approval.

## Open decisions

| ID | Question | Agent recommendation |
|---|---|---|
| D1 | Should New KG + GNN replace the frozen-design KG + GNN as core (C4)? | Yes. **Agreed by the user 2026-11-24** |
| D2 | Keep a no-facts control for the new KG-only (C3)? | Yes. **Agreed by the user 2026-11-24** |
| D3 | Which whole-graph method for the new KG-only, and its fixed settings (restart rate, link weights, which links)? | Personalized PageRank; settings chosen on validation from a small grid fixed in advance, in the KG-only plan. **Agreed by the user 2026-11-24** ("I agree"); details in "New KG-only: personalized PageRank" above (proposed) |
| D4 | Is a fresh-category final test (for example Toys_and_Games) wanted under v3.0.0, or is v3.0.0 validation-only for now? | **Agreed by the user 2026-11-25: a final test on a fresh category.** Which category, and its frozen test plan, are fixed before any of its results are seen. All v3.0.0 choices (graph, PageRank settings, G2 to G5) are made on Musical_Instruments validation and frozen first Category: **Electronics, chosen by the user 2026-11-25** ("I want to know model score on a bigger category"). Size against Musical_Instruments (`docs/kg-input-audit.md`, KG-v1): 1,641,026 users (29×), 367,052 products (15×), 12,191,484 purchase links (31×). Cost is not measured; it needs its own profiling run and budget approval first. Agent recommendation, not agreed: if profiling shows it does not fit the budget, fall back to Toys_and_Games (432,264 users, 2,997,358 links) and record why Gate **agreed by the user 2026-11-25** ("tried on Musical_Instruments first, if score promise move to Electronics"): all v3.0.0 work runs on Musical_Instruments validation first; Electronics starts only if the result is promising. Definition of "promising", **agreed by the user 2026-11-25** ("yes"), fixed before any v3.0.0 result: the final v3.0.0 KG + GNN beats LightGCN on validation NDCG@10 with a paired interval above zero in at least one feedback condition. If not, v3.0.0 stays validation-only and the report says so |
| D5 | Do the ratings 4+ condition and both feedback conditions stay as in v2.2.0? | Yes, unchanged. **Agreed by the user 2026-11-24** |
| D6 | Which graph fixes go into the v3.0.0 graph? | O1 (brand resolution), O2 / G1 (most specific category only) and O5 (new product-to-product or fact-to-fact links). **Agreed by the user 2026-11-25**: "I though all we dicuss is fix that go into the v3.0.0 graph"; rerunning every method is accepted; O5 added: "O5. no do it with version 3 too". The graph is built and checked against the quality standard before any v3.0.0 run |
| D7 | Which model options are tried? | G2 to G5, one at a time, in order, on Musical_Instruments validation with the v3.0.0 graph. **Agreed by the user 2026-11-25.** Keep-or-drop rule **agreed by the user 2026-11-25**: each option is added to the best model so far and kept only if New KG + GNN improves with a paired interval above zero; otherwise it is dropped and recorded. The final core KG + GNN is frozen before the fresh-category test |

## Change log

| Date | Change |
|---|---|
| 2026-11-15 | First draft from the user's requests. C1 and C2 asked by the user; C3, C4 and D1 to D5 are agent recommendations awaiting decisions |
| 2026-11-15 | Direction agreed: move to v3.0.0 regardless of results and score every method again; Musical_Instruments test not reused |
| 2026-11-15 | Added known weaknesses W1 to W6 (user agreed W1 is an issue) and options O1 to O5 from the two KG books |
| 2026-11-15 | Quality standard agreed: Hogan et al. §7 dimensions with a measurable check per dimension |
| 2026-11-15 | Added W7 (two category trees, 778 uncategorised products) and W8 (instrument family from a keyword rule) after the user asked about category clutter and keyword rules versus an ontology |
| 2026-11-15 | W4 expanded with hub sizes and book references (user agreed). Not adopted: the claim that hubs explain KG-only's 0.50% test score (no walk was run; IDF already damps the hub) and two quotations not found in either book |
| 2026-11-24 | D1, D2 and D5 agreed by the user: "D1, D2 and D5 of course yes." C4 and C3 are now agreed changes. D3 under discussion; D4 still open |
| 2026-11-24 | D3 agreed: personalized PageRank. Details added as the section "New KG-only: personalized PageRank"; work starts after the v3.0.0 discussion ends (user). Only D4 remains open |
| 2026-11-25 | Added known weaknesses of New KG + GNN (M1 to M5) and options G1 to G4 from three GNN papers (SeHGNN, HAN, LightGNN), at the user's request ("Yes add that to the v3 proposal"). Document only; no run |
| 2026-11-25 | Neighbour attention moved from "not recommended" to option G5, without learned matrices, at the user's suggestion ("maybe add neighbour attention would help us a lot because we have various node type") |
| 2026-11-25 | Two stale lines corrected (C4 is agreed; the KG-only plan is now a section of this document, not a separate plan). No decision changed |
| 2026-11-25 | D6 agreed: O1 and O2 (G1) go into the v3.0.0 graph; build it before any v3.0.0 run. O5 not included without its own approval |
| 2026-11-25 | D4 agreed: fresh-category final test. O5 added to the v3.0.0 graph (D6). D7 added: G2 to G5 tried one at a time on validation. The keep-or-drop rule in D7 is an agent recommendation |
| 2026-11-25 | D7 keep-or-drop rule agreed. D4 category: Electronics (user). Profiling and budget approval needed first; Toys_and_Games fallback is an agent recommendation |
| 2026-11-25 | D4 gate agreed: Musical_Instruments validation first, Electronics only if promising. The definition of "promising" is an agent recommendation |
| 2026-11-25 | Definition of "promising" agreed: final v3.0.0 KG + GNN beats LightGCN on validation NDCG@10, paired interval above zero, in at least one feedback condition |
| 2026-11-25 | Added six drafts for approval: quality thresholds, O5 method, interval list, optimism note, link-type check with the new KG-only, run order and schedule. None agreed yet |
| 2026-11-25 | `accessory_for` to be linked by the user's own LLM agent with tools, prompt and review from this project (worktree `accessory-links`) |
| 2026-11-25 | Six drafts agreed by the user. Catalogue export for `accessory_for` approved by the user ("I need your approval to export the catalogue - yes i approved") |
| 2026-11-25 | Approved as v3.0.0 and frozen (step 1). Plan written to `configs/protocol-v3-plan.json` |
