# Amazon4U docs index

Created 2026-10-30 at the user's request to arrange the project docs. Every doc stays at its
original path. Saved run reports, configs, code and the frozen protocol snapshot point to
these paths, so the docs are grouped here instead of in sub-folders. The user agreed
to the grouping. New docs go into the matching group below.

Status labels:

- **current**: in use now. The doc's first lines say "Document status: current".
- **frozen rule**: part of the agreed protocol (`configs/protocols/`). It carries no label,
  because its bytes cannot change.
- **historical**: an engineering record kept as evidence, not current guidance. The doc's
  first lines say "Document status: historical" and link the current doc.
- **user draft**: the user's own working file. It is listed here only, with no label
  added.

File-name prefixes also group docs: `checkpoint-*`, `o-offline-*`, `training-harness-*`,
`evaluator-*`, `gpu-ready-*` and `kg-*`.

## Start here

- [research-questions.md](research-questions.md): main question and RQ1 to RQ3, with
  examples, evidence and why each was chosen. Current.
- [evaluation-protocol.md](evaluation-protocol.md): how every method is evaluated. Frozen rule.
- [models-and-baselines.md](models-and-baselines.md): the four core models. Frozen rule.
- [kg-gnn-graph-check-plan.md](kg-gnn-graph-check-plan.md): KG + GNN on the improved graph
  and the no-facts control, with results. Current.
- [musical-instruments-training-settings.md](musical-instruments-training-settings.md): the
  agreed training settings. Current.
- [implementation-roadmap.md](implementation-roadmap.md): the order of project phases. Current.

## Fretline application

Start with the [product brief](../PRODUCT.md) and the [build plan](help-me-choose-build-plan.md). The plan's "Rules for v1" section wins where the Fretline docs differ.
Review the [open decisions](help-me-choose-build-decisions.md) before starting implementation.

- [Design history and Penpot decisions](help-me-choose-app-idea.md).
- [Mermaid diagrams for the shopping flow and software architecture](help-me-choose-diagrams.md).
- [Proposed model jobs for guests and known demo shoppers](help-me-choose-model-jobs-proposal.md). Superseded in part: v1 uses Popularity for guests only.
- [AI decision flow and end-to-end walkthrough](help-me-choose-ai-decisions.md).

## Research and KG experiments

| Doc | What it is | Status |
|---|---|---|
| [research-questions.md](research-questions.md) | Research questions, decisions and evidence | current |
| [kg-gnn-graph-check-plan.md](kg-gnn-graph-check-plan.md) | KG + GNN graph check and results | current |
| [kg-v2-enrichment-plan.md](kg-v2-enrichment-plan.md) | KG-only enrichment, attempts A to C | current |
| [kg-only-extended-brand-amendment.md](kg-only-extended-brand-amendment.md) | KG-only extended brand amendment | current |
| [kg-v3-relations-audit.md](kg-v3-relations-audit.md) | Relation lift audit | current |
| [kg-metadata-enrichment-options.md](kg-metadata-enrichment-options.md) | Enrichment options, including LLM extraction (proposed) | current |
| [kg-graphrag-mvp.md](kg-graphrag-mvp.md) | KG-only GraphRAG MVP | user draft |
| [kg-neo4j-retrieval-architecture-proposal.md](kg-neo4j-retrieval-architecture-proposal.md) | Neo4j retrieval proposal | user draft |
| [kg-only-explorer.md](kg-only-explorer.md) | Retired KG-only educational demo | historical |
| [model-explorer-app-idea.md](model-explorer-app-idea.md) | Idea: Neo4j explorer for every model's recommendations (not started) | current |
| [help-me-choose-app-idea.md](help-me-choose-app-idea.md) | Design log for the "Help me choose" shopping app (P1 and P2 built in `app/`) | current |
| [two-stage-kg-gnn-plan.md](two-stage-kg-gnn-plan.md) | Plan: two-stage KG-only and KG + GNN, both orders (validation diagnostic, not run) | proposed |

## Agreed rules (protocol)

| Doc | What it is | Status |
|---|---|---|
| [evaluation-protocol.md](evaluation-protocol.md) | Evaluation protocol | frozen rule |
| [models-and-baselines.md](models-and-baselines.md) | Core models and baselines | frozen rule |
| [lightgcn-protocol.md](lightgcn-protocol.md) | LightGCN Option B | frozen rule |
| [heterogeneous-encoder.md](heterogeneous-encoder.md) | KG + GNN encoder | frozen rule |
| [kg-schema.md](kg-schema.md) | KG-v1 schema | frozen rule |
| [kg-input-audit.md](kg-input-audit.md) | Full-data KG input audit | frozen rule |
| [kg-only-scoring.md](kg-only-scoring.md) | KG-only scoring formulas | frozen rule |
| [candidates-and-cold-start.md](candidates-and-cold-start.md) | Candidates and cold start | frozen rule |
| [training-semantics.md](training-semantics.md) | Sampling and training rules | frozen rule |
| [reproducibility-and-uncertainty.md](reproducibility-and-uncertainty.md) | Seeds, provenance and bootstrap | frozen rule |
| [learning-rate-tuning-amendment.md](learning-rate-tuning-amendment.md) | Learning-rate tuning | frozen rule |
| [checkpoint-payload.md](checkpoint-payload.md) | Checkpoint payload validation | frozen rule |
| [bpr-mf-removal-amendment.md](bpr-mf-removal-amendment.md) | Removal of BPR-MF | current |
| [protocol-lifecycle.md](protocol-lifecycle.md) | Protocol versions and states | current |

## Training and GPU runs

| Doc | What it is | Status |
|---|---|---|
| [final-test-plan.md](final-test-plan.md) | Frozen final test: models, comparisons, RQ measures (v2.2.0) | current |
| [final-test-results.md](final-test-results.md) | Final test results and answers to the main question and RQ1 to RQ3 | current |
| [rq4-new-product-proposal.md](rq4-new-product-proposal.md) | Proposal only: RQ4, recommending products with no sales yet; not planned or run | proposal |
| [attention-variant-plan.md](attention-variant-plan.md) | Attention KG + GNN: plan, 10 Kaggle runs and validation result (done, validation only: no gain over New KG + GNN or LightGCN) | current |
| [time-signal-plan.md](time-signal-plan.md) | Purchase time, step 1: untrained time counters and time on saved models (done, validation only: the co-purchase counter blend gives about +26%) | current |
| [time-gnn-plan.md](time-gnn-plan.md) | Purchase time, step 2: time-weighted KG + GNN, 5 Kaggle runs and validation result (done: ties New KG + GNN; only 10+ purchase shoppers gain) | current |
| [kaggle-stuck-queue.md](kaggle-stuck-queue.md) | Kaggle runs that stay queued and never start: what happened, the queue limit guard and the recovery steps | current |
| [mlflow-dashboard-plan.md](mlflow-dashboard-plan.md) | Plan for a local MLflow dashboard of the 64 training runs (approved, implemented, committed 2026-11-12; attention runs added, 74 in all) | current |
| [mlflow-dashboard.md](mlflow-dashboard.md) | How to start the MLflow dashboard and load new training runs | current |
| [research-training-plan.md](research-training-plan.md) | Plan to train KG + GNN on the extended graph and with no facts (done, validation only) | current |
| [kg-gnn-gap-diagnosis.md](kg-gnn-gap-diagnosis.md) | Why KG + GNN scores below LightGCN (findings) | current |
| [kg-gnn-overfit-check-plan.md](kg-gnn-overfit-check-plan.md) | 3-run check of why KG + GNN overfits, and the 20-run no-matrices training (done, validation only) | current |
| [musical-instruments-training-settings.md](musical-instruments-training-settings.md) | Training settings | current |
| [musical-instruments-profiling-report.md](musical-instruments-profiling-report.md) | Profiling report | current |
| [compute-and-tuning-plan.md](compute-and-tuning-plan.md) | Compute and tuning plan | current |
| [gpu-ready-design.md](gpu-ready-design.md) | GPU-READY design | current |
| [gpu-ready-kaggle-execution.md](gpu-ready-kaggle-execution.md) | How Kaggle runs are launched | current |
| [checkpoint-identity-v2-plan.md](checkpoint-identity-v2-plan.md) | Checkpoint identity v2 | current |
| [checkpoint-storage.md](checkpoint-storage.md) | How models are saved and loaded | current |
| [o-offline-orchestration.md](o-offline-orchestration.md) | Kaggle runner design | current |
| [training-harness.md](training-harness.md) | Training harness | current |
| [training-harness-device-transition.md](training-harness-device-transition.md) | CPU to GPU transition | current |

## Project process

| Doc | What it is | Status |
|---|---|---|
| [implementation-roadmap.md](implementation-roadmap.md) | Phase order | current |
| [worker-delegation-policy.md](worker-delegation-policy.md) | Delegation policy | current |
| [delegation-and-execution.md](delegation-and-execution.md) | Delegation and execution | current |
| [review-to-correction-preparation.md](review-to-correction-preparation.md) | Review-to-correction procedure | current |
| [worktree-archive.md](worktree-archive.md) | Archiving finished worktrees | current |
| [agents-history.md](agents-history.md) | Earlier agent instructions (itself a history file) | current |

## Engineering history

All historical. Each doc links its current replacement.

**Checkpoint system (`checkpoint-*`, 25):**
[final-review](checkpoint-final-review.md),
[identity](checkpoint-identity.md),
[identity-closure](checkpoint-identity-closure.md),
[identity-continuation](checkpoint-identity-continuation.md),
[identity-correction](checkpoint-identity-correction.md),
[identity-finalization](checkpoint-identity-finalization.md),
[identity-main-integration](checkpoint-identity-main-integration.md),
[identity-repair](checkpoint-identity-repair.md),
[payload-a04-d01-correction](checkpoint-payload-a04-d01-correction.md),
[payload-authorized-correction](checkpoint-payload-authorized-correction.md),
[payload-blocker-matrix](checkpoint-payload-blocker-matrix.md),
[payload-correction-assignment](checkpoint-payload-correction-assignment.md),
[payload-main-integration](checkpoint-payload-main-integration.md),
[payload-matrix-correction](checkpoint-payload-matrix-correction.md),
[payload-text-correction](checkpoint-payload-text-correction.md),
[real-data-readiness-plan](checkpoint-real-data-readiness-plan.md),
[recovery-plan](checkpoint-recovery-plan.md),
[seed-diagnostic-correction](checkpoint-seed-diagnostic-correction.md),
[storage-bounded-correction-amendment](checkpoint-storage-bounded-correction-amendment.md),
[storage-execution-budget-amendment](checkpoint-storage-execution-budget-amendment.md),
[storage-io2-technical-decision](checkpoint-storage-io2-technical-decision.md),
[storage-main-integration](checkpoint-storage-main-integration.md),
[storage-oracle-only-correction](checkpoint-storage-oracle-only-correction.md),
[storage-prefix-root-correction](checkpoint-storage-prefix-root-correction.md),
[three-part-recovery](checkpoint-three-part-recovery.md).

**Offline Kaggle runner (`o-offline-*`, 20):**
[clean-execution](o-offline-clean-execution.md),
[collection-final-repair](o-offline-collection-final-repair.md),
[collection-three-gaps](o-offline-collection-three-gaps.md),
[compat-correction](o-offline-compat-correction.md),
[contract-repair](o-offline-contract-repair.md),
[correction-round2](o-offline-correction-round2.md),
[correction-round3](o-offline-correction-round3.md),
[corrective-60m](o-offline-corrective-60m.md),
[corrective-task](o-offline-corrective-task.md),
[four-fix](o-offline-four-fix.md),
[implementation](o-offline-implementation.md),
[main-integration-plan](o-offline-main-integration-plan.md),
[native-h-metadata-recovery](o-offline-native-h-metadata-recovery.md),
[pi-handoff-integration](o-offline-pi-handoff-integration.md),
[preparation](o-offline-preparation.md),
[requirements](o-offline-requirements.md),
[sdk-correction](o-offline-sdk-correction.md),
[sdk-semantic-review](o-offline-sdk-semantic-review.md),
[submission-recovery](o-offline-submission-recovery.md),
[targeted-runtime-recovery](o-offline-targeted-runtime-recovery.md).

**Training engine (`training-harness-*`, 9):**
[cache-lifecycle](training-harness-cache-lifecycle.md),
[h-ref](training-harness-h-ref.md),
[main-integration](training-harness-main-integration.md),
[main-integration-preparation](training-harness-main-integration-preparation.md),
[main-integration-recovery](training-harness-main-integration-recovery.md),
[native-correction](training-harness-native-correction.md),
[preparation](training-harness-preparation.md),
[requirements](training-harness-requirements.md),
[review](training-harness-review.md).

**Scoring code (`evaluator-*`, 7):**
[execution-audit](evaluator-execution-audit.md),
[hardening-review](evaluator-hardening-review.md),
[integration](evaluator-integration.md),
[integration-recovery](evaluator-integration-recovery.md),
[integration-review](evaluator-integration-review.md),
[verification-only](evaluator-verification-only.md),
[verification-runtime-separated](evaluator-verification-runtime-separated.md).

**First GPU steps (`gpu-ready-*`, 4):**
[g2-g3-options](gpu-ready-g2-g3-options.md),
[phase2-run-plan](gpu-ready-phase2-run-plan.md),
[preparation](gpu-ready-preparation.md),
[traceability](gpu-ready-traceability.md).

**Other (5):**
[differentiable-models-recovery](differentiable-models-recovery.md),
[h-ref-pi-final-acceptance](h-ref-pi-final-acceptance.md),
[musical-instruments-profiling-plan](musical-instruments-profiling-plan.md),
[text-only-channel-check](text-only-channel-check.md),
[readme-status-history](readme-status-history.md): old status notes moved out of the main README.
