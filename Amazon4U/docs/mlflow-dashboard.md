# View training runs in MLflow

Use this guide to load the 64 existing Musical_Instruments training runs into one local experiment.
The importer reads downloaded `result.json` files. It does not train a model or open a training dataset.
Final test results stay in [final-test-results.md](final-test-results.md).

Pi imported and independently verified all 64 real runs, then integrated the reviewed files and local store into the main project with user approval.
A repeated import skipped all 64. The source hashes stayed unchanged.
The real browser table, CSV export, condition filter, description control, and both overlaid epoch curves passed verification.
The dashboard address is `http://127.0.0.1:5000`. The code and store are in the main project. No Git commit was created.
See [the implementation record](mlflow-dashboard-implementation.md) for review and test evidence.

## Select the checkout

Use the main project checkout and its existing Python environment.
These commands do not copy or change the source reports.

```sh
cd /home/sunf/FSB/Final/Amazon4U
export PROJECT="$PWD"
export PY="$PROJECT/.venv/bin/python"
export SOURCE_ROOT="$PROJECT/data/reports"
export STORE="$PROJECT/data/mlflow"
export MLFLOW_DISABLE_TELEMETRY=true
```

MLflow is pinned to `mlflow==3.18.0` in `requirements.txt`.
It is already installed for this task. No package installation is needed to follow this guide.
Keep the store outside the source reports. Symlinked source paths and store paths are rejected.

## Load the approved runs

The four historical batches are already loaded in the main project's `data/mlflow/mlflow.db`.
To check them again or populate a new local store, run this command.

```sh
"$PY" -B scripts/mlflow_import.py --source-root "$SOURCE_ROOT" --store "$STORE"
```

A fresh store returns `{"created": 64, "recovered": 0, "skipped": 0}`.
A second import returns `{"created": 0, "recovered": 0, "skipped": 64}`.
MLflow may also print database initialization messages.

To load batches separately, use these commands instead.

```sh
"$PY" -B scripts/mlflow_import.py --source-root "$SOURCE_ROOT" --store "$STORE" --batch training-mi-v1
"$PY" -B scripts/mlflow_import.py --source-root "$SOURCE_ROOT" --store "$STORE" --batch research-training-v1
"$PY" -B scripts/mlflow_import.py --source-root "$SOURCE_ROOT" --store "$STORE" --batch nomatrix-training-v1
"$PY" -B scripts/mlflow_import.py --source-root "$SOURCE_ROOT" --store "$STORE" --batch kg-gnn-graph-check-v1
```

The first three batches contain 20 runs each. Graph checks include only `run-3` through `run-6`.
The importer never opens the two GPU checks or graph-check runs 1 and 2.
Historical batch names keep these fixed ranges, even with an explicit profile.
Do not rename evidence folders to bypass this restriction.

## Load a new downloaded training batch

The approved correction separates a batch's folder name from its supported source and model profile.
Choose the profile matching the downloaded results. No registry source edit is needed.
For example, if the downloaded folder is `research-training-v2`, run this command.

```sh
"$PY" -B scripts/mlflow_import.py --source-root "$SOURCE_ROOT" --store "$STORE" --batch research-training-v2 --profile research-training-v1
```

The API equivalent is `import_runs(source_root, store, ("research-training-v2",), profile="research-training-v1")`.
A profile requires exactly one explicit batch. Supported profiles are `training-mi-v1`, `research-training-v1`, `nomatrix-training-v1`, `kg-gnn-graph-check-v1`, `attention-training-v1`, `time-training-v1`, and `kg-gnn-v3-training-v1`.

### Load protocol v3 step 4 runs

Use the `kg-gnn-v3-training-v1` profile for KG + GNN runs under protocol v3.
It accepts only the `no_matrices` design on the `kg_v3` graph, labelled "KG + GNN", and on the purchases-only `no_metadata` graph, labelled "KG + GNN no facts".
Seed 42 runs must be tuning runs and seeds 2026 and 3407 must be final runs, as the learning-rate tuning rule sets them.
It rejects the older graphs (`kg_v1`, `kg_v2_c`) and every other design, so retired v2 runs cannot enter under a v3 label.
Step 4 has no tuning round, so every seed, 42 included, must have stage `final`.
For example, if the downloaded folder is `kg-gnn-v3-training-v1`, run this command.

```sh
"$PY" -B scripts/mlflow_import.py --source-root "$SOURCE_ROOT" --store "$STORE" --batch kg-gnn-v3-training-v1 --profile kg-gnn-v3-training-v1
```

The historical verifier fails on a store that holds runs it does not expect, such as v3 runs. To repeat historical verification after loading them, use a separate store.
Profiles retain their existing schema, model labels, and training-setting checks.
Batch names contain only lowercase letters, digits, underscores, and hyphens, and start with a letter or digit.
The importer discovers immediate `runs/run-N/result.json` files with positive numeric IDs, including IDs beyond the historical ranges.
Empty batches, symlinks, unsafe names, and `gpu-ready-v1` are rejected.
Other JSON files and held-out results are not import sources.
New rows retain the batch identity and a `source_profile` tag.
Repeated imports preserve notes and recover interrupted writes under the same rules as historical imports.
Default imports still select only the original 64 runs and can coexist with these new rows.

## Verify the imported values

After all four batches are loaded, run the independent verifier before adding new batches.
This verifier checks exactly the 64 historical runs and fails if the store contains extra runs.
Exception (2026-11-12): when `attention-training-v1/` exists in the source root, it also requires exactly attention runs 2 to 11, with the `source_profile` tag, so the real store verifies at 74 runs.
Run 1 of that batch failed before training and has no result.
Use a separate store for other new batches if you need to repeat historical verification later.
It compares source hashes, model labels, parameters, tags, selected scores, and every stored history point.
It checks the labels against the dashboard plan and the model list in `final-test-plan.md`.

```sh
"$PY" -B scripts/verify_mlflow_dashboard.py --source-root "$SOURCE_ROOT" --store "$STORE"
```

A successful JSON report contains `"verified": true`, `"source_count": 64`, and `"stored_count": 64`.
It includes counts by batch, model, seed, and stage, plus one result per source identity.
A mismatch returns a nonzero exit code and a JSON error.
The verifier does not import, repair, or delete runs.

## Start the local dashboard

If the server is not already running, start it with this command.
Use an explicit SQLite backend, a local artifact directory, and the loopback interface.
Do not replace the host with `0.0.0.0` or configure a cloud tracking service.

```sh
MLFLOW_DISABLE_TELEMETRY=true \
MLFLOW_TRACKING_URI="sqlite:///$STORE/mlflow.db" \
MLFLOW_REGISTRY_URI="sqlite:///$STORE/mlflow.db" \
"$PY" -m mlflow server \
  --backend-store-uri "sqlite:///$STORE/mlflow.db" \
  --registry-store-uri "sqlite:///$STORE/mlflow.db" \
  --default-artifact-root "file://$STORE/artifacts" \
  --no-serve-artifacts \
  --host 127.0.0.1 --port 5000
```

Open `http://127.0.0.1:5000` on this machine.
Select **Model training**, open **Experiments**, and select **Musical_Instruments**.
The current store's runs table is at `http://127.0.0.1:5000/#/experiments/1/runs?workflowType=machine_learning`.
Close the MLflow Assistant panel if it occupies space. No assistant or cloud account is needed.
No cloud account is required. The importer uploads no artifacts, checkpoints, or datasets.
The importer sets both tracking and registry URIs itself and forces telemetry off before importing MLflow.
Ambient remote MLflow settings do not choose its destination.

## Compare scores and training curves

1. Add the `model`, `batch`, `condition`, and `stage` tags to the runs table.
2. Add the `seed`, `learning_rate`, and `batch_size` parameters.
3. Add `validation_ndcg_at_10`, `validation_hitrate_at_10`, `selected_epoch`, and `epochs_run` as metric columns.
4. Filter by condition before comparing model scores.
5. Select runs and open the comparison view.
6. In the comparison table's **Metrics** section, click `epoch_loss` or `epoch_validation_ndcg_at_10`.
7. Keep **X-axis** set to **Step** to compare the original epochs.

In **Columns**, tick each column's checkbox. Clicking its label alone does not select it.
Double-click a column's resize handle to fit its contents.
To filter, enter `tags.condition = 'all_ratings'` in the search box and press Enter. The current store shows 32 matching runs.
Use **Group by** to organize runs by a model, condition, or other imported column.

NDCG@10 is required. The other six allowed validation scores are imported when present.
Legacy results use `best_validation_NDCG@10` and epoch `score` as their primary scores.
Legacy `selected_validation` and epoch `validation` maps may be absent.
Secondary scores from the selected epoch and the selected summary are merged, with conflicting values rejected.
Graph-format results require NDCG@10 in both the selected summary and every epoch map.
Metric names use `ndcg_at_5`, `ndcg_at_10`, `ndcg_at_20`, `hitrate_at_5`, `hitrate_at_10`, `hitrate_at_20`, and `catalog_coverage_at_10`, each with a `validation_` prefix.
The extra `best_validation_ndcg_at_10` metric repeats the selected NDCG@10 for convenient sorting.
Epoch steps are the original one-based epoch numbers. Summary metrics have step zero.
Metric timestamps are deterministic import identifiers, not recorded training wall-clock times. Use **Step**, not the time axes.
Scores remain fractions. A displayed value of `0.0299` means about `2.99%`.
The epoch curve's last point is not necessarily the selected score.

The historical KG-v1 model is labelled **KG + GNN (KG-v1, earlier)**.
The graph checks have separate **(graph check)** labels.
The **New KG + GNN** labels identify the no-matrices design, not the earlier frozen design.
A `stage` value of `final` means final seed training, not final test evaluation.
Graph-check files have no stage, so their runs have no `stage` tag.

To build a bar, scatter, or parallel-coordinates chart, add a chart in the experiment or comparison view.
Choose the imported metric and parameter columns as axes.
To save a note, open a run and use **Edit description** in its **Description** section.
MLflow stores that text in `mlflow.note.content`. Reimport preserves it.
To export the runs table, open **More options** beside **Group by** and choose **Download 64 runs**.
The action's count changes when you filter the table. Each curve page also has **Download data** for its epoch values.
Keep the batch, condition, and model columns in exports so historical variants remain distinguishable.
These controls were checked in MLflow 3.18.0 on the real local store.
Screenshots are available for [the runs table](../data/reports/mlflow-dashboard-main-integration-v1/browser-main-v1/runs-table.png), [validation NDCG](../data/reports/mlflow-dashboard-main-integration-v1/browser-main-v1/epoch_validation_ndcg_at_10.png), and [loss](../data/reports/mlflow-dashboard-main-integration-v1/browser-main-v1/epoch_loss.png).

## Recover an interrupted import

Rerun the same import command with the same source root and store.
The importer uses a cooperative OS file lock to serialize imports.
It searches active and deleted runs across every search page before choosing a run.
A completed import is skipped only after its hash and stored values match.

If a process stops after run creation or a partial write, the next import uses that same run ID.
It checks persisted parameters, tags, and metric points, then appends only missing points.
Deterministic metric timestamps and steps prevent duplicate histories.
A crash after termination but before the completion tag is also recoverable.
Notes and other user tags are not overwritten.

If the importer reports a changed source hash, a duplicate identity, a deleted identity, or conflicting stored values, stop and investigate.
Do not edit source evidence, delete the store, or restore a deleted run merely to suppress the error.
Keep the original store and reports for review.
The importer will not silently replace evidence or create a second run for the same identity.
Do not edit imported metric histories or owned tags in the UI. Keep personal text in notes or separate user tags.

## Run the implementation checks

The tests generate fake results in temporary directories and use actual temporary SQLite stores.
They block outbound sockets and do not load real training runs.

```sh
"$PY" -B -m unittest discover -s tests -p test_mlflow_import.py -v
"$PY" -m compileall -q scripts/mlflow_import.py scripts/verify_mlflow_dashboard.py tests/test_mlflow_import.py
```

The implementation worker ran the focused suite successfully with 14 tests after the final hardening pass.
Read-only normalization also succeeded for all 64 approved source files without importing MLflow or creating a store.
Pi subsequently passed the complete 800-test suite, the corrected 24-test focused suite, and compilation.
Pi also verified the real store and browser. The earlier results remain part of the implementation history.
No merge, deployment, training, GPU job, or locked-test access is authorized by this guide.

## Rerun the browser check

The browser check uses existing Playwright tooling. It is not a runtime dependency of the importer.
On this machine, run these commands after starting the dashboard.
Each run creates a fresh evidence directory and refuses to overwrite an existing output directory.

```sh
export PLAYWRIGHT_PACKAGE=/home/sunf/.cache/ms-playwright-go/1.57.0/package
export CHROMIUM_EXECUTABLE=/home/sunf/FSB/Final/Amazon4U/.worktrees/mlflow-dashboard/Amazon4U/data/mlflow-browser/chromium-1200/chrome-linux64/chrome
export MLFLOW_SOURCE_ROOT="$SOURCE_ROOT"
node scripts/verify_mlflow_dashboard_ui.cjs
```

The development browser binary remains in the retained worktree. The importer and dashboard do not depend on that worktree.
On another machine, point these variables at its existing Playwright package and Chromium executable.
The script checks the 64-row table, CSV download, condition filter, description editor control, and two real overlaid curves.
It compares both exported curve histories with their source epochs and rejects non-loopback page requests.
It does not save descriptions or change imported runs.

## Correction verification

The correction addresses new downloaded batches and optional secondary metrics within the original plan.
The focused command above passed all 24 tests in 188.217 seconds after the correction.
The affected-file `compileall` command also passed.
The regressions cover explicit profiles through the API and CLI, repeats, IDs beyond historical ranges, historical reimports after new rows, unsafe paths, GPU exclusions, optional maps, contradictions, independent verification, notes, and recovery.
All imported test sources are generated fixtures in temporary directories, with outbound sockets blocked.
No real import or dashboard server ran during this correction.
The earlier 14-test result records the original implementation, not this correction.
Pi completed real-store and browser verification after this correction. Final acceptance is recorded separately in the implementation record.
Deployment remains `NOT_AUTHORIZED`.
