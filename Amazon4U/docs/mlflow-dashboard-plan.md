# Plan: MLflow dashboard for training runs

> **Document status: current** (labelled 2026-11-09). Still in use. See the [docs index](README.md).

Status: **approved 2026-11-09.** The user chose an experiment tracker dashboard and MLflow:
"\"Experiment tracker dasboard\" is what i agree." and "I prefer MLflow." The user then
approved the plan and its three calls: "yes. but update the .md and let me implement".
**The user implements it.** The approval covers installing MLflow, adding it to
`requirements.txt`, one experiment for all batches and loading the 4 graph-check runs.

## Implementation ownership amendment

The user later asked the coding agent to implement this plan instead of implementing it alone. All original scope and safety rules remain. The user also clarified that `delegate_task` and agy are not intended for this work. Implementation used an isolated worktree and native Pi tools. Pi reviewed and verified the candidate. The user then approved integration with "ok, Merge worktree into the main project". Progress and evidence are in [the implementation record](mlflow-dashboard-implementation.md).

## Why

After a training run, the results exist only as machine-format files and a chat summary.
The user cannot see, sort or compare runs. A tracker dashboard is the standard tool for
that: one row per run, its settings and scores, and its training curves.

## What the user gets

- A local web page listing every training run, one row each.
- Sorting, filtering and grouping by model, condition, seed or batch.
- Training loss and validation NDCG@10 per epoch, overlaid across chosen runs.
- Bar, scatter and parallel-coordinates charts built from the loaded numbers.
- A notes box on each run, and a CSV download of the runs table.

## Rules

- **Local only.** MLflow runs on the user's machine. Usage reporting is turned off
  (`MLFLOW_DISABLE_TELEMETRY=true`). No cloud service, account or network call.
- **Read-only on evidence.** The loader reads `result.json` files and never changes,
  moves or deletes them.
- **No training changes.** Kaggle notebooks and training code stay as they are. Runs are
  loaded after their results are downloaded.
- **Training runs only.** Final test results stay in
  [`final-test-results.md`](final-test-results.md). The locked test data is never read.
- **Store location.** `data/mlflow/`, which the root `.gitignore` already excludes
  (checked: rule `Amazon4U/data/*`).
- **Worktree.** Code and tests are built with `scripts/new_worktree.sh` and merged only
  after review and user approval.

## What gets loaded

64 training runs (counted 2026-11-09). The three main batches have 20 runs each: per
model and condition, 3 tuning runs (seed 42) and 2 final runs (seeds 2026 and 3407). The
early graph check has 4 runs: one per graph and condition, seed 42.

| Batch folder | Model label in the dashboard | Source of the label |
|---|---|---|
| `training-mi-v1` | LightGCN | `spec.method = LightGCN` |
| `training-mi-v1` | KG + GNN (KG-v1, earlier) | `spec.method = Heterogeneous KG+GNN` |
| `research-training-v1` | KG + GNN | `spec.graph = kg_v2_c` |
| `research-training-v1` | KG + GNN no facts | `spec.graph = no_metadata` |
| `nomatrix-training-v1` | New KG + GNN | `spec.graph = kg_v2_c`, `spec.design = no_matrices` |
| `nomatrix-training-v1` | New KG + GNN no facts | `spec.graph = no_metadata`, `spec.design = no_matrices` |
| `kg-gnn-graph-check-v1` | KG + GNN (graph check) | `spec.graph = kg_v2_c` |
| `kg-gnn-graph-check-v1` | KG + GNN no facts (graph check) | `spec.graph = no_metadata` |
| `attention-training-v1` | Attention KG + GNN | `spec.graph = kg_v2_c`, `spec.design = no_matrices_attention`; imported only with `--profile attention-training-v1` (added 2026-11-12) |
| `time-training-v1` | Time KG + GNN | `spec.graph = kg_v2_c`, `spec.design = no_matrices_time`; imported only with `--profile time-training-v1` (added 2026-11-14, docs/time-gnn-plan.md) |

The mapping above is read from the run files. Step 7 checks it against
[`final-test-plan.md`](final-test-plan.md) before anything is merged.

Not loaded: the 2 GPU checks in `gpu-ready-v1`. They compared GPU and CPU results and
have no training scores or curves.

## Data shape

The loader turns each run file into one record:

| Field | Kind in MLflow | LightGCN file (`training-mi-v1`) | GNN file (`research-`, `nomatrix-training-v1`, `kg-gnn-graph-check-v1`) |
|---|---|---|---|
| batch, run id | tag | folder names | folder names |
| model | tag | `spec.method` | `spec.graph` + `spec.design` |
| condition | tag | `spec.condition` | `spec.condition` |
| stage | tag | `spec.stage` | `spec.stage` |
| seed, learning rate, batch size | param | `spec` | `spec` |
| selected epoch, epochs run | metric | `selected_epoch`, `epochs_run` | `selected_epoch`, `epochs_run` |
| best validation NDCG@10 | metric | `best_validation_NDCG@10` | `selected_validation.NDCG@10` |
| other validation scores (HitRate@10, NDCG@5, NDCG@20) | metric | from the selected epoch, if present | `selected_validation` |
| loss per epoch | metric with step | `epochs[].mean_total_loss` | `epochs[].mean_total_loss` |
| validation NDCG@10 per epoch | metric with step | `epochs[].score` | `epochs[].overall_metrics.NDCG@10` |
| stop reason, source file hash | tag | `status` | `stop_reason` |

Scores are stored as fractions, as in the run files. The dashboard shows 0.0299 where the
docs write 2.99%.

Each MLflow run is keyed by batch + run id. Loading again skips runs already present, so
the loader can be run any number of times with the same result.

All runs go into **one** MLflow experiment, `Musical_Instruments`, with the batch as a tag,
so runs from different batches can be compared directly.

## Steps

| # | Step | Check that ends it |
|---|---|---|
| 1 | Create the worktree | Worktree exists, main untouched |
| 2 | Install MLflow into `.venv`, pin the version in `requirements.txt` | `import mlflow` works, version recorded |
| 3 | Write `scripts/mlflow_import.py`: read a batch folder, build records, write to `data/mlflow/` | Runs on one batch without error |
| 4 | Tests with small fake run files in both formats | Labels, scores and curves come out right; a second load adds nothing; source files keep the same hash |
| 5 | Load the 64 real runs | 64 runs in the dashboard |
| 6 | Spot-check numbers against the run files | e.g. `training-mi-v1/run-1` LightGCN 0.0299 at epoch 100; `research-training-v1/run-1` KG + GNN 0.0212 at epoch 6 |
| 7 | Check the model labels against `final-test-plan.md` | Every run's label matches the plan's model list |
| 8 | Open the dashboard and capture a screenshot of the runs table and one curve chart | User sees the real page |
| 9 | Write `docs/mlflow-dashboard.md`: how to start it, how to load new runs | User can follow it alone |
| 10 | Review, then merge after user approval | Tests pass, scope check shows only Amazon4U files |

## Implementation outcome

Pi accepted the isolated candidate with `acceptance_scope=task_only` after 800 tests, real-store verification, unchanged source hashes, and real browser checks. With the user's subsequent approval, the reviewed files and local MLflow store were integrated into the main Amazon4U project. The store is now `Amazon4U/data/mlflow/mlflow.db`. All 64 run IDs, metric histories, tags, and parameters were preserved. Only local artifact URI prefixes changed during relocation.

The worktree and its evidence remain available. Integration creates no Git commit and preserves pre-existing staged and unstaged changes. Main-checkout integration verification and the final decision are recorded in [the implementation record](mlflow-dashboard-implementation.md). Deployment remains `NOT_AUTHORIZED`.

## Daily use after this

1. Download a finished batch from Kaggle, as now.
2. Run the loader on that batch folder.
3. Start the dashboard and open it in the browser.

The exact commands go in `docs/mlflow-dashboard.md` (step 9).

## Not included

- Confidence intervals and paired comparisons. They stay in our evaluation code and docs.
- Live viewing during Kaggle training. That would need a server reachable from the
  internet, which the privacy rules do not allow.
- Any change to frozen files, protocol baselines or recorded results.

## Approvals

| Call | Decision (2026-11-09) |
|---|---|
| Install MLflow and add it to `requirements.txt` | Approved |
| One experiment for all batches | Approved |
| Load the 4 graph-check runs, leave out the 2 GPU checks | Approved |
