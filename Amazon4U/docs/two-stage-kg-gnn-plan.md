# Two-stage recommendation: KG-only and KG + GNN in both orders (plan, 2026-11-30)

> **Status: proposed. Not approved, nothing run.** On 2026-11-30 the user asked to follow the multi-stage recommendation structure for both the Fretline app and the research ("both"). The app part is done (`help-me-choose-build-plan.md`, "Multi-stage recommendation"). This plan is the research part. It needs its own approval before any real-data run, under `AGENTS.md`. Validation only. The test split is never loaded.

## Question

Does a two-stage recommender beat each model on its own on Musical_Instruments validation (all ratings), and which order works better? Two arms:

- **Arm A.** KG-only (personalized PageRank) retrieves the top K products per shopper, and the step 4 KG + GNN re-orders only those K.
- **Arm B.** KG + GNN retrieves the top K, and KG-only re-orders them.

The user asked on 2026-11-30 why KG-only retrieves and not the other way round. Both orders have a case. KG-only reaches far more products, which suits retrieval. KG-only also has the better top 10 on its own (NDCG@10 0.0326 against 0.0310), which suits ranking. The retrieval ceiling below decides which model retrieves better, so both arms run.

## Why it might work

The facts below are measured, from `kg-gnn-v3-why.md`:

- KG-only and KG + GNN hit largely different shoppers. In the top 10, KG-only hits 3,366 shoppers, KG + GNN 3,328, and either one 4,909.
- KG-only reaches far more products (CatalogCoverage@10 0.81 against 0.10 to 0.19). The GNN's scores are dominated by popular products.
- 27% of the KG-only hits the GNN misses sit at GNN rank 11 to 20, which is close but outside the top 10.

The hypothesis is a guess: KG-only's wide retrieval keeps less popular products in play, and the GNN's scoring orders them better than the walk does. It can also fail. If the GNN pushes popular products to the top of every candidate set, the two-stage list collapses back to KG + GNN.

## Method

- **Arm A, stage 1.** The KG-only of record (`kg-only-ppr.md`, its agreed settings), scored on the full candidate set with the protocol's history filtering. Keep the top K per shopper, with ties by `parent_asin` ascending.
- **Arm A, stage 2.** Each saved step 4 KG + GNN model (`kg_v3`, all ratings, runs 1, 13 and 14, one per seed) scores the K candidates. The final list puts the K candidates in GNN order, then every other product in KG-only order. The ranking stays full, so the protocol's evaluator, tie rules and non-finite checks apply unchanged. Products outside K get a score below every candidate, as `kg-gnn-v3-why-v1/tail_check.py` did.
- **Arm B.** The same two models with their roles swapped: each KG + GNN model's top K, re-ordered by KG-only scores, then every other product in KG + GNN order. Both arms use the same scoring passes. Each pass saves every product's score for the union of both models' top 200 per shopper.
- **K.** One of 20, 50, 100 and 200 per arm, chosen on validation NDCG@10 and fixed before anything else is read. K = all products is plain KG + GNN. A K of 10 or less only re-orders KG-only's top 10.
- **No training and no GPU.** Both models already exist. The step 4 models were re-scored on CPU before and matched their recorded results exactly.

## Readout (validation, all ratings)

- **Retrieval ceiling, per model.** For each K, the share of shoppers whose validation target is in that model's top K. No ranker can beat its retriever's ceiling, so this shows which model retrieves better.
- **Results.** NDCG@10, HitRate@10 and CatalogCoverage@10 for KG-only, KG + GNN and both arms, at each K, per seed.
- **Comparison.** A paired bootstrap of each arm against KG-only and against KG + GNN: 10,000 resamples, seed 12345, 95% intervals, the same shoppers in every arm.
- **Buyer groups.** Hits split by the target's training buyers (200+, 50 to 199, 10 to 49, 1 to 9), as in `kg-gnn-v3-why.md`.
- **Optional control.** The no-facts KG + GNN (runs 7, 17 and 18) as stage 2, to see whether the facts matter there.

Choosing K on validation and reporting on validation is optimistic. A result here is a diagnostic, not a claim. A held-out claim would need a protocol amendment and a separate approval for the test split. Neither is proposed here.

## Cost

- **KG-only.** One full validation scoring pass, saving the top 200 per shopper. Estimate: about 16 minutes, from 10.2 hours across 38 tuning evaluations in `kg-only-ppr.md`. Peak memory was about 1.8 GB at 256 shoppers per batch.
- **KG + GNN.** Three CPU re-scoring passes, one per seed. The time is not measured yet. The first pass sets the estimate for the other two.
- **Total.** Proposed cap: 6 CPU hours. No Kaggle and no GPU. The run stops at the cap and reports what finished.

## Steps after approval

1. **Write the runner test-first, in a worktree** (`scripts/new_worktree.sh two-stage`). Tests check four things:
   - in arm A, K = all reproduces KG + GNN's recorded NDCG@10 exactly, and K = 10 keeps KG-only's top-10 set;
   - in arm B, K = all reproduces KG-only's recorded NDCG@10 exactly;
   - the output ranking is full and finite;
   - the test split is never opened.
2. **Run the KG-only pass**, then the three GNN passes. Write each output under `data/reports/two-stage-kg-gnn-v1/` and refuse to overwrite.
3. **Report the readout** in this file and recommend one of three outcomes:
   - drop it;
   - keep it as a diagnostic;
   - propose a protocol amendment that adds it as a method of record (a minor version bump that needs the user's approval).

## Decisions needed from the user

- Approve this plan and the 6 CPU-hour cap, or change K, the runs or the cap.
- Choose whether the optional no-facts control is in.
