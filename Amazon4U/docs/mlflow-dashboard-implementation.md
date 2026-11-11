# MLflow dashboard implementation record

## Authority and scope

The user superseded the earlier self-implementation decision with "But can you help me implement it follow guide in plan." The approved dashboard plan remains the contract. Work stays in this isolated Amazon4U checkout. No merge, commit, push, training, locked-test access, or deployment is authorized.

## Design decision

Two read-only design candidates explored a single-module importer and a four-module adapter/store design. The independent cross-judge preferred the fidelity and retry specification of the adapter design. Pi selects the single-module organization for four known batches and two formats, with the stricter validation and retry rules from the adapter proposal. This avoids four files that share the same small domain.

The normalized immutable `RunRecord` owns batch/run identity, source SHA-256, tags, parameters, selected validation metrics, and epoch metric points. A batch registry owns historical model labels. Pure parsing stays separate from MLflow persistence within the module. MLflow types do not enter parsing.

Graph-check source files have no `spec.stage`. Omit the stage tag rather than invent a training stage. Batch and model tags identify those runs. Legacy selected metrics are nested in `selected_validation.overall_metrics`. Graph-format selected metrics are flat. MLflow metric names use safe explicit names rather than raw `@` keys.

Use MLflow 3.18.0, available from the package index at implementation time, with an explicit absolute SQLite URI and local artifact location. Disable telemetry before importing MLflow. Do not inherit a remote tracking URI. Bind the UI to loopback. Installation uses package-index network access, distinct from local dashboard runtime.

Retry rules are part of the chosen design. Serialize cooperating importers with an OS lock. Search all run lifecycle states with pagination. Reject duplicate identities, deleted identities, and source-hash conflicts. Reconcile interrupted imports without duplicating metric history. Skip only completed matching imports.

## Work checklist

1. `how` over the affected subsystem.
2. `architect` for parallel design exploration.
3. Write the throughput checkpoint as four todo items.
4. Delegate code-writing to a subagent.
5. Verify on the matching surface.
6. Rebase into small, ordered commits. Stack follow-ups. Skip because commits and rebases require user approval.
7. If the design is contested, `interrogate` before shipping. No shipping is authorized. Resolve review defects before acceptance.
8. Run Opening a PR. Skip because publication is not requested.

Architect phases are Ground, Sketch, Agree, Implement, and Scrap. Ground and Sketch are complete. Agree has no requested human checkpoint. Implement is next. Scrap applies only if implementation disproves the chosen shape.

Arena phases are Frame, Fan out, Cross-judge, Pick, Graft, and Verify. Both candidates were read. The cross-judge found the missing-stage and retry details important. The selection above grafts those rules into the smaller organization. Verification remains pending. Requested Claude and Grok models are unavailable in this harness. Separate GPT-6.1 contexts supplied the candidates and cross-judge, not model diversity.

### Throughput checkpoint

- Blocking first steps. Inspect real formats, preserve a 64-file hash manifest, create the isolated worktree, and install the approved pinned dependency before implementation.
- Independent workstreams. Read-only design candidates run in parallel. Source inspection and local tooling setup can proceed independently.
- Shared mutable state. One implementation owner writes the importer, tests, requirements, and usage guide. Pi does not edit these while that owner runs. Importers use an OS lock for a shared store.
- Smallest safe decomposition. One implementation owner is best because parsing, metric naming, and persistence share the same record contract. Independent review follows implementation.

## Requirement and evidence matrix

| Requirement | Preserved invariant or baseline | Required closure evidence |
|---|---|---|
| Isolated worktree | Main has unrelated staged and unstaged changes | Changed paths limited to Amazon4U in isolated checkout |
| Install and pin MLflow | Existing DuckDB and PyArrow constraints remain | Version import and exact requirements pin |
| Two source formats and eight labels | Source writers and final-test-plan model list | Fake fixtures for every mapping, real per-run comparison |
| Scores and epoch curves | Fractions remain fractions, selected epoch is not last epoch | All summary values and curve points compared with source bytes |
| Repeated import | Batch plus folder run ID is identity | Second import adds zero, interrupted retry converges, changed hashes fail |
| Evidence read-only | 64 source hashes recorded before work | Exact hashes unchanged afterward, no training or locked-test reads |
| Local-only | Explicit SQLite and local artifact URI | Telemetry forced off, hostile remote environment ignored, outbound attempts rejected in tests |
| Real dashboard | 20 + 20 + 20 + 4 existing runs, GPU checks excluded | 64 rows, browser table and curve screenshots |
| Usable guide | No main-checkout merge yet | Copyable commands with working-directory and store instructions |
| Review and approval | Pi retains acceptance, user retains merge authority | Independent source review and original verification commands, recorded task-only decision |

## Baseline and progress

The isolated checkout was created with `scripts/new_worktree.sh mlflow-dashboard` at `584a410`. Main remains unchanged by implementation. The approved plan was copied into the isolated checkout because it is untracked in main.

MLflow 3.18.0 installation completed in the existing main Amazon4U `.venv`. Installation output and the source hash manifest are under `data/reports/mlflow-dashboard-implementation/` in the isolated project.

A full baseline unittest discovery exceeded the tool's 300-second call timeout. This is incomplete evidence, not a passing baseline. The log is preserved. Focused importer tests and a complete regression run remain required. No performance claim follows from the timeout.

The user clarified that `delegate_task` is deprecated for their workflow and is not intended for use. Pi will not use agy or `delegate_task` for this task. The one attempted submission was rejected before Worker launch because the supplied working directory was outside the supplied project root. No agy implementation or acceptance receipt exists. The project policy permits direct implementation without such a receipt. The requested Feature playbook's separate implementation owner is a native Pi subagent. Pi retains review and task acceptance authority.

The native implementation owner returned five deliverables and reported no known limitations or unresolved issues. Pi independently ran the 14 focused tests successfully. Complete baseline discovery passed 776 existing tests with exit code zero in `baseline-rerun.log`. `compileall -q scripts tests` also passed. The earlier timeout remains preserved, not relabelled as a pass.

The report-only comment review identified six narration blocks. Pi removed those comments and the test-suite narration docstring. Public API contracts and the platform-specific `O_NOFOLLOW` explanation remain. No application behavior changed in that cleanup.

`pip check` reports existing shared-environment conflicts between Gradio and pandas, and between OpenCV and NumPy. The installation log records pandas 3.0.5 and NumPy 1.26.4 as already satisfied in the inherited Conda environment. Neither package was installed or changed by this task. The full baseline and focused tests passed despite these unrelated environment conflicts. Repairing unrelated shared-environment packages is outside this dashboard assignment and is not attempted.

Browser tooling uses the already installed Playwright package and a Chromium binary downloaded under this isolated project's ignored data directory. The browser install command timed out while downloading an additional headless-shell binary. The primary Chromium binary completed and launched successfully. Browser verification will use that observed working binary, not the incomplete extra download.

Review is open on two original-plan requirements. Daily use requires loading new downloaded training batches, not only the four historical names. Secondary scores are optional when absent, rather than requiring all seven metric keys. These must be resolved before acceptance. The independent correctness review confirmed both gaps and found no additional proved defect in historical source fidelity, recovery, or local-store configuration. A fresh native Pi correction owner is addressing the two gaps while preserving verified logic and tests.

Pi started the approved local dashboard server on `127.0.0.1:5000` using an explicit SQLite backend and local artifacts. The store currently contains no imported training runs. Browser automation opened the real MLflow 3.18.0 experiments page. A loopback-only request interceptor observed no outbound page requests. Model training mode must be selected for the training-runs view. These checks establish tooling readiness, not completion of the real table and curve checks.

## Closure and local verification

Both original-contract blockers are closed. The corrected importer accepts an explicitly named new batch with a supported source/model profile, safely discovers its numeric run IDs, and preserves the historical default ranges. Optional validation secondaries remain optional. Legacy primary scalar and epoch scores work without selected or epoch validation maps. Supplied invalid values and contradictions still fail. A fresh independent review found no remaining code issues.

Pi screened the changed test and setup code before executing it. Tests use synthetic temporary inputs, local stores, and blocked outbound sockets. They contain no real-data training or held-out evaluation workload. The full suite's existing fixture-model checks do not authorize or execute a new research run.

| Check | Actual result | Evidence under `data/reports/mlflow-dashboard-implementation/` |
|---|---|---|
| Corrected focused tests | 24 passed | `corrected-focused-tests.log` |
| Complete final regression | 800 passed, exit zero | `final-regression.log`, `final-regression.exit` |
| Compilation | `compileall -q scripts tests` passed | Parent command receipt |
| Browser script syntax | `node --check` passed | Parent command receipt |
| First real import | 64 created | `import-first.json` |
| Repeated real import | 64 skipped, zero created | `import-second.json` |
| Independent source/store comparison | 64 runs, eight model labels, 4,168 epoch metric points verified | `real-store-verification.json` |
| Original source bytes | All 64 SHA-256 values unchanged | `source-hashes-before.json`, `parent-source-check.json` |
| Spot checks | LightGCN run 1 is 0.029888261107583986 at epoch 100. Research KG + GNN run 1 is 0.02123221716489498 at epoch 6. | `parent-source-check.json` |
| Importer outbound traffic | No `connect`, `sendto`, or `sendmsg` calls, despite hostile remote tracking settings | `import-network.log` |
| Real browser | 64 rows exported, 32 all-ratings rows filtered, description editor visible, no outbound page requests or JavaScript errors | `browser-final-v1/browser-verification.json` |
| Browser curves | Both same-condition runs overlaid. All 116 exported points per curve match their source epochs. | `browser-final-v1/epoch_loss.csv`, `browser-final-v1/epoch_validation_ndcg_at_10.csv` |
| Screenshots | Real table, validation curve, and loss curve inspected by Pi | `browser-final-v1/*.png` |

The network trace also contains an IPv6 loopback bind used by an imported dependency. It is not an outbound connection. Browser request interception covers page requests, not a claim about all browser-process operating-system traffic. The server binds only to loopback and has telemetry disabled.

Initial browser-automation attempts used incorrect exact accessible names and assumed a Plotly chart implementation. Those checks did not pass and were not treated as evidence. Pi inspected the actual controls, corrected the selectors, and verified the exported chart data instead. The final rerunnable browser helper creates a fresh output directory and refuses to overwrite prior evidence.

The browser-tool reviewer found two narrow assertion gaps. Pi added an explicit check for **Edit description**, not just the Description label, and checks that both selected sources have `condition=all_ratings`. The final browser run passed after those changes. No descriptions were saved and no run values were edited.

The usage guide now contains the observed MLflow 3.18.0 controls, checked commands, the new-batch workflow, safe metric names, and screenshot links. Deterministic metric timestamps are import identifiers. The guide requires the Step axis, not training wall-clock claims.

## Decision

Pi records **ACCEPT** for the implementation and local-verification candidate. Acceptance scope is `task_only`. Both native Worker reports listed empty `known_limitations` and `unresolved_issues`, but acceptance rests on independent source inspection, fresh tests, real-store comparisons, and the browser evidence above, not those reports. The unrelated shared-environment package conflicts remain disclosed above and waive no dashboard requirement.

This acceptance does not merge the worktree. Plan steps 1 through 9 and the review portion of step 10 are complete. The user-approval gate before merge remains in force. No files were staged, committed, pushed, or merged. Main's pre-existing changes and Movie4U remain untouched.

Deployment decision is `NOT_AUTHORIZED`. No deployment policy or held-out evaluation was submitted. The approved local dashboard is not production deployment. No real-data training, Kaggle job, GPU job, locked-test access, scientific criterion change, or frozen-document edit was performed.

The machine-readable decision is `data/reports/mlflow-dashboard-implementation/acceptance.json`. The local server remained available at `http://127.0.0.1:5000` for user inspection at candidate acceptance.

## Main-checkout integration

The user approved integration with the exact instruction "ok, Merge worktree into the main project". This supersedes the earlier pending-merge gate for this candidate only. The isolated checkout has no implementation commits, so Pi integrates the reviewed files without creating a Git merge commit, staging files, or including unrelated staged changes.

The normalized domain remains unchanged. The integration data shape is the SQLite store plus its local artifact URI prefix. Code and tests are copied byte-for-byte from the accepted candidate. Only documentation changes to describe the main checkout. The existing requirements gain the reviewed MLflow pin. The original plan receives the ownership and integration amendments without replacing its original rules or mapping table.

Pi saved the staged diff, main status, and hashes of the pre-existing modified documentation before integration. The worktree and original evidence remain. Integration touches only Amazon4U. No archive, deletion, Git history change, commit, or push is performed.

The local server was stopped before store relocation. The one-shot `data/reports/mlflow-dashboard-main-integration-v1/migrate_store.py` uses SQLite's backup API to create the new main store. It updates only `experiments.artifact_location` and `runs.artifact_uri` to the main local artifact prefix. It compares every row in all 71 application tables, normalizing those two URI columns, and requires exact logical equality. All 64 run IDs are preserved. There were no notes in the source store, and notes would be preserved by the same table comparison. The original database hash remains unchanged.

The main store is `Amazon4U/data/mlflow/mlflow.db`. The first main-checkout verifier passed for all 64 runs. A reimport created zero and skipped 64. The original evidence report directory was copied to main without overwriting. The optional development browser binary stays in the retained worktree. Neither the main importer nor the dashboard runtime depends on it.

### Integration throughput checkpoint

- Blocking first steps. Verify accepted candidate hashes, destination collisions, staged changes, and the source store before writes.
- Independent workstreams. Main regression can run while a read-only reviewer checks integration and migration evidence.
- Shared mutable state. One integration writer owns main files. Stop the old UI before backing up its store. Preserve the Git index and source evidence.
- Smallest safe decomposition. Copy reviewed code without redesign. Relocate only local artifact URI prefixes and prove logical equality before starting the main dashboard.

### Main integration verification and decision

Pi completed the main-checkout checks and records **ACCEPT** for main integration with `acceptance_scope=task_only`. Deployment remains `NOT_AUTHORIZED`. This is file-level integration, not a Git merge commit.

| Main-checkout check | Result | Evidence under `data/reports/mlflow-dashboard-main-integration-v1/` |
|---|---|---|
| Complete regression | 800 tests passed, exit zero | `regression.log`, `regression.exit` |
| Compilation and browser-helper syntax | `compileall -q scripts tests` and `node --check` passed | Parent command receipts |
| Accepted implementation identity | All three scripts, tests, and requirements match the accepted candidate hashes exactly | `preservation-final.json` |
| Main store | All 64 runs and complete histories verified, original run IDs retained | `store-verification-final.json`, `store-migration.json` |
| Reimport | Zero created, 64 skipped | `reimport.json` |
| Main browser | 64 table rows, 32 all-ratings rows, description editor, both overlaid curves and exact CSV histories passed | `browser-main-v1/browser-verification.json`, CSVs, and screenshots |
| Source evidence | All 64 original result hashes unchanged | `preservation-final.json` |
| Existing user changes | Staged diff and both pre-existing modified docs unchanged | `staged-before.patch`, `unrelated-doc-hashes-before.txt`, `preservation-final.json` |
| Server | Health check passed at `127.0.0.1:5000`; process uses main's SQLite backend and local artifact root | `server.pid`, `server.log`, parent process inspection |
| Independent review | No issues found in integration or store-relocation logic. Pi independently closed the reviewer's pending verification gates above. | Native review run `35415dc1-d6b0-40ea-b5cc-617de22be150` |

The main usage guide now starts from `Amazon4U/`, names the main store, and links the new main-checkout screenshots. The optional browser-tool path explicitly points to the retained worktree binary. That tooling is not a runtime dependency. The source worktree, its original store, prior reports, and failed-attempt history remain preserved. No Git files were staged, no commit or push occurred, and no sibling-project files were changed.

The machine-readable main integration decision is `data/reports/mlflow-dashboard-main-integration-v1/acceptance.json`. No implementation requirements remain unresolved. The live dashboard address is unchanged.
