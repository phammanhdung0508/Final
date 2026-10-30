# Plan: does the improved graph help KG + GNN? (Musical_Instruments, validation)

> **Document status: current** (labelled 2026-10-30). Still in use. See the [docs index](README.md).

Status: **AGREED by user (2026-10-28)**, plan and all three rule changes: "Do you agree
with this plan and the 3 rule changes in it? yes, agreed. you can update overdate rule if
need". This covers recording, code in a worktree and local CPU checks. The Kaggle dataset
upload and the 4 GPU runs still need their own approvals ("Approvals needed").
Config: [`configs/kg-gnn-graph-check.json`](../configs/kg-gnn-graph-check.json).

## Question

The graph improvements (KG-v2 brands, `details` attributes, accessory links) raised
KG-only by about 28% on validation ([`kg-v2-enrichment-plan.md`](kg-v2-enrichment-plan.md)).
Do they also help **Heterogeneous KG + GNN**? And does KG + GNN use the graph facts at
all?

## Runs

Same model design, learning rate 0.001 (the selected rate in both conditions), seed 42,
batch size 1024, validation every epoch, patience 10, maximum 100 epochs. Only the graph
changes.

| Run | Graph | Condition |
|---|---|---|
| 1 | Improved graph (KG-v2 + C) | all ratings |
| 2 | Improved graph (KG-v2 + C) | ratings ≥ 4 |
| 3 | No metadata: User and Product only, `rated` edges | all ratings |
| 4 | No metadata | ratings ≥ 4 |

The comparison point is the existing seed-42 KG + GNN run on KG-v1, not retrained:

| Existing run | Condition | Validation NDCG@10 | Selected epoch / epochs run |
|---|---|---|---|
| run-8 | all ratings | 0.021420 | 3 / 13 |
| run-11 | ratings ≥ 4 | 0.022003 | 4 / 14 |

Source: `data/reports/training-mi-v1/bundles/tuning-index.json`.

## The improved graph (KG-v2 + C)

Built only from training products and allowed seller metadata, exactly as KG-only
attempt C used it.

| Node type | Relation (and inverse) | Source |
|---|---|---|
| CategoryPath | `belongs_to`, `category_child_of` | unchanged from KG-v1 |
| Brand | `has_brand` | KG-v2 brand key: `details.Brand`, else `store` |
| Attribute (new) | `has_attribute` / `attribute_of` | KG-v2 `field=value` facts (color, material, strings, power, connector) |
| InstrumentFamily (new) | `is_family` / `family_of` | category label rule, `scripts/kg_accessory.py` |
| InstrumentFamily | `serves_family` / `served_by` | "for ..." title phrase or `Compatible Devices`, same script |

The result is 6 node types and 14 directed relations (KG-v1 has 4 and 8). Each new
relation gets its own weight matrix under the frozen operator in
[`heterogeneous-encoder.md`](heterogeneous-encoder.md). The operator itself does not
change.

The three improvements are tested together. If the bundle helps, a follow-up can find
out which part matters. If it does not help, no single part needs testing.

## How it is judged (fixed before any number exists)

- **Per-user paired bootstrap** of validation NDCG@10 against the KG-v1 run in the same
  condition: 1,000 resamples, seed 12345, 95% percentile interval, as in the KG-only
  attempts.
  - The runs do not store per-user results today. New runs will save them.
  - run-8 and run-11 are re-scored on CPU from their saved `final.a4ucp`.
  - That re-scoring must reproduce 0.021420 and 0.022003 exactly before it is used.
- **Improved graph helps:** interval above zero in **both** conditions. Then run seeds
  2026 and 3407 on the improved graph (4 more runs, new approval) and compare the 3-seed
  means with the existing KG-v1 3-seed means.
- **No change:** interval includes zero. Graph quality is not what limits KG + GNN.
  Report this and do not build LLM relations for KG + GNN.
- **Worse:** interval below zero. Report it as measured.
- **No-metadata control (runs 3 and 4) against KG-v1:** if it is not clearly worse, KG +
  GNN is not using the KG-v1 facts. This is reported as a finding either way.

Caveats:
- Adding node types changes the order of random draws at initialization. "Seed 42" on
  the new graph therefore does not start from the same weights as on KG-v1, so part of
  any difference is seed noise. The 3-seed follow-up handles this.
- The learning rate is not re-tuned for the new graph. If the result is close, this is a
  known limit.
- This is validation only. The test split is not read and nothing is selected for the
  final test here.

## Rule changes that need recording first

1. **`store` as brand for KG + GNN.** `AGENTS.md` says "Do not treat `store`/`Manufacturer`
   as brand". The KG-v2 change was approved for KG-only only. This extends it to KG + GNN
   as a labeled variant: "KG + GNN on KG-v2 + C". The core KG + GNN on KG-v1 stays as it is.
2. **New input fields for KG + GNN:** the `details` attribute fields, the title "for ..."
   phrase and `details["Compatible Devices"]`. All are seller-written. None of the
   excluded fields are used (`average_rating`, `rating_number`, ranks, `bought_together`).
3. **No-metadata control.** It is registered as optional and not finalized in
   `configs/model-suite.json`. This plan finalizes it as "KG + GNN (no metadata
   relations)", validation only.

These go into an amendment document and config before any code runs on real data.
Protocol v2.1.0 itself is not edited.

## Work, in order

1. **Record.** Amendment doc plus `configs/kg-gnn-graph-check.json` (status AGREED with
   the user's words), after the user agrees to this plan.
2. **Code**, in a new worktree `kg-gnn-graph-check`:
   - Move the fixed relation list (`differentiable_models.py:88-110`, copied in
     `learned_models.py`) into one graph spec. KG-v1, KG-v2 + C and no-metadata are three
     entries.
   - The KG-v1 entry must give a bit-identical graph and the same initial weights as
     today. A test checks this against the old code.
   - Load KG-v2 facts and accessory roles as extra Parquet tables in the staged dataset.
   - Save per-user validation NDCG@10 in each run's result.
   - Add a CPU re-scoring tool for saved checkpoints.
   - New method labels and a new 4-run campaign plan. The training-mi plan is not
     edited.
3. **Local checks**, CPU only:
   - full test suite;
   - re-score run-8 and run-11 and match their recorded numbers exactly;
   - leakage tests (only training products get new edges, and the held-out data cannot
     change the graph);
   - a one-epoch smoke run on a small slice.
4. **Kaggle dataset.** A new private dataset version with the extra tables and a new
   manifest SHA. Its privacy is checked before launch, as today.
5. **GPU approval**, then launch the 4 runs.
6. **Report.** Numbers, intervals and the decision from the table above, recorded in this
   document and the config.

## Cost

- The seed-42 KG-v1 runs took about 17 to 19 billed GPU minutes each. The improved graph
  has more relations, so expect somewhat more (guess). 4 runs at roughly 20 to 30
  minutes each come to about 1.5 to 2 GPU-hours.
- Booking uses the existing worst-case reservation of 7,470 s per run (about 8.3 hours
  for 4), well under the 24 h cap.
- A follow-up with 2 more seeds on the improved graph adds 4 runs.

## Approvals needed

| Step | Needs |
|---|---|
| Rule changes 1 to 3 and this plan | user agreement, recorded |
| Code in the new worktree | none beyond the plan (standing worktree rule) |
| New private Kaggle dataset version | not needed (step 3 design change) |
| 4 GPU runs | explicit GPU approval naming the runs and cap |
| Seed follow-up | separate approval, only if the result is positive |
| Commit or merge | user request |

## Progress

**Step 1 done (2026-10-28): the comparison runs are re-scored.**
`scripts/rescore_checkpoint.py` (worktree `kg-gnn-graph-check`) loads a run's selected
model from `final.a4ucp` on CPU and evaluates it with the trainer's own `evaluate_model`.
It writes nothing unless every recorded overall metric is reproduced exactly.

| Run | Recorded NDCG@10 | Re-scored on CPU | Users |
|---|---|---|---|
| run-8 (all ratings, epoch 3) | 0.021420479991422575 | identical | 57,377 |
| run-11 (ratings ≥ 4, epoch 4) | 0.022002667800677736 | identical | 48,591 |

Output: `data/reports/kg-gnn-graph-check-v1/baseline-rescore/run-{8,11}.json`, with
per-user NDCG@10. A negative check, a copy of run-8's result with NDCG@10 changed by
1e-12, was refused and wrote no file. Each re-score took about 85 s on CPU.

**Step 2 done (2026-10-28): link types are configurable, and the old graph is unchanged.**

Design change from "Work, in order" step 2. The fixed relation list is not moved out of
the accepted code. The accepted encoder, the checkpoint identity and the payload
validators all check exactly 4 node types and 8 relations. Changing them would reopen
accepted D1 and D2 components for a validation-only check. Instead,
`scripts/graph_variants.py` (worktree) holds a `GraphSchema` with three entries
(`kg_v1`, `no_metadata`, `kg_v2_c`) and `SchemaHeteroGNN`, the same operator, masking
and loss over any schema. No accepted file changed. One consequence: the new runs cannot
use the checkpoint and resume stack. They need a small runner of their own (step 3). A
run of about 20 to 30 minutes fits one Kaggle session, so resume is not needed.

Checks:

- `tests/test_graph_variants.py`, 8 tests. On KG-v1, `SchemaHeteroGNN` matches the
  accepted `VectorHeteroGNN` on parameter names, order and values, and on 3 training
  epochs bit for bit (losses, validation scores, per-user results, final weights), in
  both conditions. Two deliberate breaks were both caught: dropping the mean over
  active relations, and ignoring the target mask.
- Real Musical_Instruments data, seed 42, both conditions: KG-v1 edges, initial
  parameters and forward output are identical to the accepted model.
- No-metadata start: user and product embeddings equal the KG-v1 run's. The relation and
  self matrices do **not**, because they are drawn after the category and brand tables,
  which are empty here. This corrects an earlier expectation that they would match. The
  3-seed follow-up covers this.

Improved graph on real data (warm products only):

| | all ratings | ratings ≥ 4 |
|---|---|---|
| Brand nodes (KG-v1 → KG-v2) | 3,316 → 4,190 | 3,308 → 4,178 |
| Product–brand edges (KG-v1 → KG-v2) | 16,992 → 24,430 | 16,938 → 24,352 |
| Attribute nodes / product–attribute edges | 414 / 37,238 | 414 / 37,101 |
| Instrument families / "is" edges / "serves" edges | 12 / 5,441 / 9,745 | 12 / 5,411 / 9,704 |

**Step 3 done (2026-10-28): runner, graph facts and Kaggle adapter.** All in the
`kg-gnn-graph-check` worktree:

- `scripts/graph_facts.py` packs the KG-v2 + C facts for training products into one table
  with a pinned manifest. The real build is `data/processed/graph-facts-mi-v1`: 0.5 MB,
  manifest SHA `5780def3dae30560a28a8c551fd5b948885edb5943785e50a101649c2bf26961`.
  It holds 24,430 brand, 37,238 attribute, 5,441 is-family and 9,745 serves-family rows,
  the same counts as the step 2 graph. Tests: `tests/test_graph_facts.py` (6).
- `scripts/graph_check_run.py` runs one variant with the accepted `VectorTrainer`. It
  writes per-user NDCG@10 of the selected epoch, the epoch log, graph counts, the
  environment and determinism. On real data, both conditions, it drew the same shuffles
  and negatives as the campaign trainer over 2 epochs for all three graphs.
- `multiautoresearch/adapters/amazon4u_graph_check.py` holds the fixed 4-run plan,
  bundles, approval, ledger and collection. It reuses the profiling adapter's push,
  polling, privacy check and download. Tests: `tests/test_amazon4u_graph_check.py` (6).
  They run the real kernel for runs 1 and 3 on CPU over the synthetic dataset, launch
  through fake Kaggle CLIs, and refuse mismatched approvals and tampered results (CPU
  device, wrong determinism, another run's spec, wrong selected epoch, changed per-user
  scores, no stop).

**Design change: no new Kaggle dataset.** The graph facts (0.5 MB) travel inside the
private `kg_v2_c` kernels next to the sources, pinned by their manifest SHA. The runs
attach the existing private dataset `dungsunf/amazon4u-mi-profiling` (manifest
`1066146b…`) unchanged. The "Kaggle dataset" approval step is therefore no longer
needed. The GPU approval covers the plan digest, the source bundle, the dataset, the
graph facts manifest and the cap of 4 × 7,470 s = 29,880 s (8.3 h booked; actual use
expected about 1.5 to 2 h).

**Step 4 done (2026-10-28): full suite and a real-data trial.**

- Full suite in the worktree: 745 tests OK (724 before, plus 21 new); `compileall` clean.
- Trial: one epoch of `kg_v2_c`, all ratings, seed 42, full Musical_Instruments data, on
  CPU. The model has 5,748,224 parameters and takes 388 optimizer steps. Loss fell from
  0.695 to 0.349 and stayed finite. Peak memory was 2.3 GB, and the epoch took 541 s on
  CPU. Epoch-1 validation NDCG@10 was 0.0173; the old KG-v1 run-8 had 0.0162 at
  epoch 1 on GPU. This is a smoke check only, not a result: one epoch, CPU, and no
  selection.
- GPU estimate (guess): the old run took about 59 s per epoch on a T4. The improved
  graph adds about 77,000 product-fact edges in each direction, so expect a little more
  per epoch. At 13 to 20 epochs that is roughly 15 to 30 minutes per run.
- Preview bundles (local only, not pushed): plan SHA `cc671ef3…fde24`, source bundle SHA
  `0e23045f…730f`. Kernel refs run 1 to 4: `amazon4u-graph-check-run-{1-feeab705,
  2-a9dd5bfa, 3-db8e6923, 4-cd350ba2}`.

**Approval and launch (2026-10-28).** The user wrote: "1. approve, ok to commit the
worktree code locally. 2. Approve". Item 2 was the request to approve the 4 graph-check
GPU runs (seed 42) under the 8.3 h cap.

- Worktree code committed locally as `a48754d` on branch `kg-gnn-graph-check`; not pushed.
- Final bundles rebuilt from that commit into
  `data/reports/kg-gnn-graph-check-v1/bundles/run-{1..4}`. Plan SHA, source bundle SHA,
  kernels and kernel refs are identical to the previews; git state is clean.
- Approval record: `data/reports/kg-gnn-graph-check-v1/approval.json`, checked by the
  adapter against all 4 bundles.
- Runs launch one at a time; records go to `data/reports/kg-gnn-graph-check-v1/runs/`.

**Run 1 refused by Kaggle (2026-10-28).** The push of run 1 failed with
`400 Bad Request` at `SaveKernel`. No kernel was created and no GPU time was used, but
the ledger books the attempt at 7,470 s (`runs/run-1.failure.json`). The run 1 kernel
is 1.21 MB because it packs the graph facts. Every accepted kernel so far was 0.67 MB or
less. Run 3 (no facts, 0.67 MB) was accepted right after, so file size is the likely
cause (inferred; Kaggle gave no reason). Runs 1 and 2 share the 1.21 MB kernel and are
held. Runs 3 and 4 go ahead under the approval.

**Run 3 done (2026-10-28).** `no_metadata`, all ratings, seed 42: complete, stopped by
patience after 13 epochs, selected epoch 3, validation NDCG@10 0.018299 (KG-v1 run-8:
0.021420). Runner time 416 s; ledger use 715 s. Run 4 launched next.

**Run 4 done (2026-10-28).** `no_metadata`, rating ≥ 4, seed 42: complete, stopped by
patience after 14 epochs, selected epoch 4, validation NDCG@10 0.018890 (KG-v1 run-11:
0.022003). Runner time 358 s; ledger use 658 s.

**Option A: graph facts as their own private dataset (agreed 2026-10-28).** The user
wrote: "Ok, after run 4 dont you can start with option A for run 1 and 2". Implemented
in the worktree after run 4 finished:

- Runs 1 and 2 are replaced by runs 5 and 6 (same graph, condition, seed and settings).
  Runs 1 and 2 can no longer be bundled. The run 1 refusal stays on record.
- The `kg_v2_c` kernels no longer pack the facts. They attach a second private dataset,
  `dungsunf/amazon4u-mi-graph-facts`, holding the same `graph-facts.parquet` and manifest
  (`5780def3…`). The kernel finds it by that manifest SHA and the runner checks the table.
- The shared profiling launcher now accepts extra bundle datasets
  (`extra_dataset_refs`) and checks each is ready and private before any push. The check
  is recorded as `extra_dataset_checks`. Bundles without extras behave as before.
- The approval schema is v2 and also binds the facts dataset reference.
- Cap unchanged at 29,880 s: the ledger counts actual use once a run is collected. Booked
  so far: 7,470 (refused run 1) + 715 (run 3) + 658 (run 4).
- Equivalence check on real data: the graph built from the upload copy equals the one
  from `data/processed/graph-facts-mi-v1` in both conditions (nodes, edges and seed-42
  starting weights). Fact bytes are identical.
- A test fix on the way: the launch test passed the run number as the Kaggle push
  version. It only worked because run 1 is version 1.
- Still needs explicit approval: the private upload and GPU runs 5 and 6.
- Cause confirmed by the user (2026-10-28): Kaggle script kernels allow at most 1 MB of
  code. Runs 5 and 6 are 0.67 MB (673,630 bytes).

**Upload and runs 5 and 6 approved (2026-10-28).** The user wrote "approve" in answer
to the request covering the local commit, the private facts upload and runs 5 and 6.

- Fix committed locally as `427c666` on `kg-gnn-graph-check`; not pushed. Full suite:
  747 tests OK.
- Bundles `bundles/run-{5,6}` rebuilt from that commit, identical to the previews: plan
  SHA `1a9a5760…4d4f63`, source bundle SHA `b295d92e…c41cc4`, kernel 673,630 bytes.
- Private dataset `dungsunf/amazon4u-mi-graph-facts` created from `facts-upload/`;
  Kaggle reports it ready and private, holding only the table and manifest.
- Approval record `approval-v2.json`, checked against both bundles. Ledger before run 5:
  8,843 s.

**Run 5 done (2026-10-28).** `kg_v2_c`, all ratings, seed 42, facts from the private
dataset (checked ready and private before the push): complete, stopped by patience after
15 epochs, selected epoch 5, validation NDCG@10 0.020692 (KG-v1 run-8: 0.021420;
no-metadata run 3: 0.018299). Runner time 1,126 s; ledger use 1,425 s. Run 6 launched next.

**Run 6 done (2026-10-28).** `kg_v2_c`, rating ≥ 4, seed 42: complete, stopped by
patience after 14 epochs, selected epoch 4, validation NDCG@10 0.021699 (KG-v1 run-11:
0.022003). Runner time 868 s; ledger use 1,168 s. Total ledger 11,481 of 29,880 s.

## Result (2026-10-28, validation only, seed 42)

Paired bootstrap of per-user validation NDCG@10 against KG-v1 in the same condition,
1,000 resamples, seed 12345, 95% percentile interval (`kg_v2_validation.paired_bootstrap`).
Raw numbers: `data/reports/kg-gnn-graph-check-v1/comparison.json`.

| Run | Graph | Condition | NDCG@10 | KG-v1 | Difference (95% CI) | Verdict |
|---|---|---|---|---|---|---|
| 5 | KG-v2 + C | all ratings | 0.020692 | 0.021420 | −0.000729 [−0.001548, +0.000132] | no clear difference |
| 6 | KG-v2 + C | rating ≥ 4 | 0.021699 | 0.022003 | −0.000303 [−0.001034, +0.000482] | no clear difference |
| 3 | no metadata | all ratings | 0.018299 | 0.021420 | −0.003122 [−0.003784, −0.002388] | worse |
| 4 | no metadata | rating ≥ 4 | 0.018890 | 0.022003 | −0.003113 [−0.003896, −0.002299] | worse |

Under the rule fixed before any number existed:

- **Improved graph: no change.** Both intervals include zero, and both point estimates
  are slightly below KG-v1. Graph quality is not what limits KG + GNN here. No seed
  follow-up, and no LLM relations for KG + GNN.
- **No-metadata control: clearly worse** in both conditions (about −14%). KG + GNN does
  use the KG-v1 product facts; removing them costs about 0.0031 NDCG@10.
- Limits: one seed, validation only, Musical_Instruments only. The three graph
  additions were tested together, so this does not show whether one part helps and
  another hurts.

**Follow-up decision (2026-10-30).** The user chose the extended graph (KG-v2 + C) as the
KG for the research, replacing KG-v1: "my pick also extended. write it down, replace with
basic one". Reasons and evidence are in `docs/research-questions.md`. The KG-v1 runs and
these graph-check runs stay on record. KG + GNN on KG-v2 + C must be retrained with the
model saved. That needs a training plan, a protocol amendment and GPU approval.
