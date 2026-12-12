# Work plan

## Done condition

The task is done when `python -m rating_lstm.train --config rating_lstm/config.yaml` runs the audit, the 1% user sanity check, the full train/validation/test experiment, all baseline comparisons, the shuffled-history ablation, and the history-length report without changing files outside `rating_lstm/` in the experiment worktree. The outputs must include the audit, the seed-level and aggregate metrics, the per-bucket RMSE, and a plain verdict. The same warm validation and test rows must be used for every model.

## Work sequence

1. **Blocking first steps.** Locate and validate the existing split files, then audit all rows before model training. This is done. The three files match the requested columns and formats. The audit records the rating counts, timestamp units and anomalies, duplicate pairs, warm-start exclusions, and empty training histories.
2. **Independent workstreams.** `n/a`. The data shape and leakage rules are shared by sequence building, model training, and evaluation. One owner keeps those interfaces aligned. The current request does not authorize delegation.
3. **Shared mutable state.** The source CSVs stay read-only. Code and reports stay in this isolated worktree. Each completed or interrupted run keeps its results rather than overwriting an earlier run.
4. **Smallest safe decomposition.** `data.py` owns the interaction records, audit, and ragged chronological histories. `models.py` owns the pooled and LSTM encoders with the same embeddings and prediction head. `evaluate.py` owns the bias baseline, metrics, buckets, and verdict. `train.py` owns the ordered audit, sanity, training, and report run.

## Verification units

1. Test split loading, audit counts, strict-time histories, tie order, warm-start filtering, and event-level leakage on small fixtures.
2. Test both model outputs and prove that the pooled encoder ignores history order.
3. Run the audit and 1% user sanity check on the real Musical Instruments data. Do not start full training unless both neural models reduce training MSE and every sample passes the leakage assertions.
4. Run all six neural fits on the full training split. Select each checkpoint by validation RMSE. Evaluate the test split only after all checkpoints are selected.
5. Review every report, all changed paths, and the final test output. Do not treat a three-seed comparison as a significance test.

## Current checkpoint

The data audit and nine focused unit tests passed before the later one-layer change. The 1% sanity run selected 575 users, checked 4,499 samples, and reduced training MSE for both models under the earlier two-layer configuration. The three input files total 29,687,863 bytes. With the configured history cap, the full splits need 3,295,461 history steps. The five flat history arrays use 33 bytes per step, about 109 MB, before target arrays and temporary parsed rows. The first full CPU run exceeded its one-hour limit before all six fits completed. Full-data test scoring did not run.

## Kaggle execution plan

The user has authorized one full run and attested 30 current weekly GPU hours (2026-12-10): “it full 30hr please start train and have result.” This covers the planned test evaluation within the existing one-hour runtime and 30-minute queue caps. After the first attempt failed before training, the user explicitly authorized one replacement on 2026-12-11: “my current GPU is full 30hr fix the dataset attachment issue and retry.” The user later explicitly authorized one more kernel launch; no additional launch is authorized beyond that without another confirmation. The existing `rating_lstm/train.py` selects CUDA when available. Keep the training code unchanged except for fixes needed to run it in the Kaggle kernel. Put the packager and Kaggle-specific code under this directory. Attach a private dataset containing only the three existing CSVs. Keep internet disabled and use the published split files without edits.

1. Build a local bundle with the code, configuration, data hashes, and private kernel metadata. Do not read or print Kaggle credentials.
2. Test the bundle locally without making network calls. Confirm it contains only the rating-prediction package and the three approved CSVs.
3. The user attested that 30 current weekly GPU hours remain and authorized one replacement; use that attestation for this replacement. The local CLI cannot report remaining quota. Kaggle's current help points to the signed-in notebook Settings panel; the local CLI does not report remaining hours.
4. Use one kernel submission per unique run ID, with the passed 1% leakage/loss check before the six full fits. The user authorized one fresh replacement after the first failed before training. Set a 30-minute queue limit and a one-hour runtime limit; never retry a queued or unknown submission automatically.
5. Collect only the run outputs and verify the GPU, data hashes, leakage assertions, metrics, and summary before reporting results.

Before the user's 2026-12-10 quota attestation, no dataset upload or Kaggle job had started. The first run was launched after approval and failed before training; the user has since authorized one replacement, subject to the new local verification gates.

Live run checkpoint (2026-12-10): the 30-hour attestation is recorded in the local run
manifest. The private input dataset was created and the single kernel push was accepted,
but the installed CLI appended a progress URL to its success receipt, which the first
parser rejected. No replacement push was made. Read-only status checks pinned the unique
kernel version 1 and confirmed it was QUEUED. The parser and recovery flow now match the
installed CLI response; the updated adapter passed 22 focused/unit tests and compileall.
The 30-minute queue limit expired at 19:10 UTC. At 2026-12-11 01:55 UTC, status had
advanced to ERROR. Recovery downloaded only the Kaggle log, which reports
`RuntimeError: The attached split dataset is missing`; remote kernel metadata showed
`dataset_sources: []` even though the private dataset later reached `ready` with all three
files. The likely cause was pushing before dataset publication completed. The user has
since confirmed 30 current weekly GPU hours and authorized one replacement. The retry now
waits for dataset status `ready`, version 1, exact file names/sizes and private metadata,
then pulls the submitted kernel to verify its source hash and attached dataset before
polling. The kernel also discovers the uniquely attached split directory by its exact file
set. The real-data 1% sanity check passed before the first launch. The replacement bundle
`20261211T021418Z-455fcd74` is prepared offline and passes `_validate_prepared`; the three
pinned source SHA-256 values match the published files. The full local suite passes 22/22
and compileall is clean after the readiness/attachment fix. Dataset creation succeeded but
the immediate status lookup was not yet indexed; no kernel was pushed. Recovery has now
verified that this same private dataset is version 1, ready, has exactly the three expected
files/sizes, and remains private. That kernel was pushed once; its remote metadata confirmed
the private dataset attachment, but it failed before training because runtime mount discovery
did not identify the split directory. The log reports “Expected exactly one attached directory
containing the approved split files.” A local fix now accepts Kaggle-mounted file symlinks,
hashes only the three pinned CSVs, and logs observed input names if discovery still fails.
The new offline bundle `20261211T022547Z-5fe86e82` passes `_validate_prepared`; tests remain
22/22 and compileall is clean. The user subsequently confirmed “one more kernel launch.” That kernel (`dungsunf/mi-rating-lstm-1022547z5fe86e82/1`) reached ERROR before training; its remote metadata confirmed the attached private dataset, while the log showed `/kaggle/input/datasets` with no direct files. The candidate search missed the nested dataset directory. The latest local fix recursively searches mount directories, permits Kaggle's file symlinks, requires the exact CSV file set and then verifies hashes. Tests pass 22/22; compileall is clean. Fresh offline bundle `20261211T024018Z-a310e547` passes `_validate_prepared`. The user then confirmed “full 30hr still avaliable and one more kernel launch. continue.” The final authorized kernel `dungsunf/mi-rating-lstm-1024018za310e547/1` completed and outputs were collected to `results/runs/kaggle-20261211T024018Z-a310e547/`. Independent checks verified all 12 output hashes, the three source split hashes, the private GPU/internet-disabled remote metadata, CUDA Tesla T4 execution, and passing sanity/leakage assertions. Test RMSE: LSTM 1.09147 ± 0.00157, bias 1.09450, pooled history 1.09444; all three paired LSTM seeds beat both baselines. Warm-start coverage is 57,377/57,439 validation rows and 57,333/57,439 test rows. At that point, no further kernel push was authorized without another user confirmation. The user later authorized one private validation-only MSE-versus-Huber comparison, recorded at the end of this plan.

## Reusable model export

The user requested a reusable rating checkpoint for application use. The previous run's
weights were not persisted. Implemented a separate train/validation-only export mode:
run the sanity and leakage checks, train the existing LSTM with the configured seeds,
and select the checkpoint solely by validation RMSE. This does not rerun or retune on
the benchmark test set. The checkpoint includes the architecture settings and private
training IDs needed for CPU inference. No application or deployment code is changed.
The user confirmed 29 GPU hours remaining and authorized one private checkpoint-export
run. The bundle `20261211T031742Z-c77f6c6f` contained only train and validation. Kernel
`dungsunf/mi-rating-lstm-1031742zc77f6c6f/1` completed on a Tesla T4 and exported seed 3407,
epoch 1. The checkpoint at `results/runs/kaggle-20261211T031742Z-c77f6c6f/rating_lstm.pt`
was hash-verified and loaded locally on CPU. It reproduced validation RMSE 1.01710242 on
all 57,377 warm-start validation rows (MAE 0.71559818); 16 public API calls also matched
batch predictions. Test was not opened or scored for this export. No application or
deployment changes were made.

## Kaggle task checklist

Definition of done: one private Kaggle GPU kernel runs the latest independent rating-LSTM package on the three unchanged local split files, passes the 1% sanity/leakage checks before full training, completes the existing three-seed pooled/LSTM/baseline/ablation evaluation, and returns verifiable result files with source/data/config hashes and the actual device recorded. No recommendation code, raw source data, or existing result files are edited. A quota confirmation is required before any external job or dataset upload.

Scope and rigor: one package adapter, one small local test suite, a private 29.7 MB CSV dataset upload, and at most four Kaggle kernels total (three user-authorized replacements) with a 30-minute queue cap and 60-minute runtime cap. Rigor is high because this crosses a private-data boundary, consumes GPU quota, and runs held-out test evaluation. The latest one-layer configuration has passed focused tests, compilation, and the real-data 1% sanity/leakage gate; both sanity models reduced training MSE.

The throughput checkpoint is:

- **Blocking first steps.** Rechecked the package state, config and CLI. Focused unit tests pass (9/9) and `compileall` passes on the current one-layer source. The current one-layer 1% sanity training is not yet verified. Confirm the quota gate before creating any external artifact.
- **Independent workstreams.** One adapter owns Kaggle bundle, dataset, kernel and output collection. No other implementation workstream exists. Architecture candidates only write separate local sketches.
- **Shared mutable state.** Candidate sketches and generated bundles use distinct paths. The launch has one immutable run ID. Results write to a new run directory. Never overwrite old results or reuse a submitted kernel after an ambiguous result.
- **Smallest safe decomposition.** One code owner handles the adapter because bundling, dataset metadata, kernel metadata, status and output collection share one run manifest and need a single owner.

Synthesis note: The cross-judge marked both candidates strong on reusing the scientific pipeline, private exact split files, and output provenance. It marked Candidate 1 strongest on quota/one-shot lifecycle and GPU/runtime enforcement. It found Candidate 2's no-polling design did not enforce a CUDA requirement. Pi's independent review agrees Candidate 1 is the safer base, with less module depth than its original sketch. Candidate 1 is the base; Candidate 2 supplies exact-file/offline preparation. Rejected: Kaggle API logic inside `train.py` (transport leaks into science code), a generic retry/resume framework (the task approves one job), copying the full repository/results (unnecessary data exposure), and a one-shot-only status check (insufficient for bounded queue monitoring). Candidate sketches and judge review were all run on the same available model family due the rejected/unavailable configured model, so cross-model independence remains a limitation.

The chosen caller surface is `python -m rating_lstm.kaggle_job prepare`, `launch --quota-remaining-hours N`, and `recover`. Preparation is offline. Launch requires a fresh operator quota attestation, creates only a private dataset from the three exact CSVs, pushes one GPU-enabled/internet-disabled kernel, polls with the declared limits, and collects to a new result directory. Recovery may inspect and collect that same kernel but cannot submit again. A run manifest binds exact code/config/data hashes and records each one-way transition.

The workflow phases are:

- [x] **Ground.** Traced `run_pipeline`, strict split loading, sanity/leakage behavior, CUDA selection, result output ownership, Kaggle CLI 2.2.5 flags, private dataset defaults and quota visibility. Kaggle's signed-in notebook Settings panel reports quota; the local CLI does not.
- [x] **Sketch.** Compared two structurally distinct runner designs. Candidate 1 is the immutable run manifest with an explicit remote lifecycle. Candidate 2 is the offline-package/submit/collect flow with exact-file staging.
- [x] **Agree.** The synthesized design is selected below. No human design checkpoint was requested.
- [x] **Implement.** Added offline preparation and one-shot Kaggle adapter in `kaggle_job.py`, generated a CUDA/hash-checking kernel, and fake CLI tests. Three earlier kernel launches failed before training while correcting dataset publication and nested mount discovery. The final authorized kernel completed on a Tesla T4 and produced verified outputs at `results/runs/kaggle-20261211T024018Z-a310e547/`.
- [ ] **Scrap.** If the design causes repeated workarounds or cannot guarantee private input/output provenance, stop and redesign rather than layering more state.
- [x] **Frame.** Kept the acceptance predicate, quota gate, queue/runtime bounds, and one-shot limits explicit before live execution.
- [x] **Design the workflow.** Ran local tests, compilation, sanity/leakage checks, and bundle validation before the successful quota-consuming action.
- [x] **Run the loop.** Confirmed quota before each authorized launch and recovered the dataset/kernel lifecycle without resubmitting ambiguous jobs.
- [x] **Keep the audit trail.** Recorded source, config, data hashes, run identity, job status, device, and output checks in this plan and the run manifest.
- [x] **Verify and hand back.** Independently verified all actual outputs and report the completed evaluation with its seed-based limitations.
- [x] **Arena Frame.** Artifact: the smallest maintainable private Kaggle adapter for the existing rating experiment. Rubric: (1) reuses the current training/evaluation semantics, (2) stages exactly the three unchanged CSVs privately with hashes, (3) enforces a current quota gate and one-shot no-retry lifecycle, (4) disables kernel internet and proves actual CUDA use within bounded queue/runtime, (5) preserves prior results and records verifiable output provenance.
- [x] **Arena Fan out.** Independent sketches are in `.runtime/arena/candidate-1.md` and `.runtime/arena/candidate-2.md`. Both were generated with the only model exposed by this Pi registry, `openai-codex/gpt-6-luna`, because the configured/default Claude model was rejected and no pstack model settings file exists.
- [x] **Arena Cross-judge.** The read-only judge scored both candidates against the five criteria and recommended Candidate 1. Its full evidence is recorded in the session artifact, and the scoring is summarized below. The judge used `gpt-6-luna`, the same only model available to the candidates, so this is not family-diverse review.
- [x] **Arena Pick.** Candidate 1 is the base because it makes CUDA failure, quota, queue/runtime bounds, and ambiguous submission states explicit. Candidate 2's CLI/manifest API was less consistent about quota and did not force a CUDA check before training.
- [x] **Arena Graft.** Keep Candidate 2's byte-exact allowlist, offline local preparation, and separate data/source bundles. Simplify Candidate 1 to one `kaggle_job.py` module with a typed run manifest and enum-backed state machine. One-off orchestration does not justify separate facade, bundle, kernel-transport and status modules. Keep a generated standalone kernel entry inside the bundle, not as a second checked-in training implementation.
- [x] **Arena Verify.** Focused tests (22/22), compileall, real-data 1% sanity/leakage gate, full Kaggle execution, output hashes, CUDA device, and remote privacy/network settings all verified. The final result is recorded at `results/runs/kaggle-20261211T024018Z-a310e547/`.

## One-shot validation-MAE comparison

Supersedes the earlier no-more-launch hold: the user confirmed about 29 GPU hours remained and authorized exactly one private train/validation-only MSE-versus-Huber run. The corrected bundle `20261211T041001Z-7de0e91d` staged only train and validation. The kernel completed on a Tesla T4; a local launch-process timeout was recovered with `kaggle_job recover` without resubmission. The run finished and all output hashes were verified.

All six trials used seeds 42, 2026, and 3407, with each epoch selected by validation MAE on 57,377 warm-start rows. MSE MAEs: 0.691802, 0.688139, 0.693686 (mean 0.691209). Huber MAEs: 0.641880, 0.637807, 0.632975 (mean 0.637554). Huber-minus-MSE paired differences were -0.049922, -0.050332, and -0.060711; all three Huber seeds also beat the previous checkpoint's 0.715598 validation MAE. The comparison did not stage or load test.

Exported the selected Huber seed 3407, epoch 3 checkpoint. CPU inference from the main package reproduced validation MAE 0.6329750755 and RMSE 1.0437886156 on all 57,377 warm rows; `RatingPredictor` spot checks matched batched inference. The MAE gain is accompanied by higher validation RMSE than the earlier checkpoint (1.017102). Main-folder artifact and report: `results/runs/kaggle-20261211T041001Z-7de0e91d/`; checkpoint SHA-256 `428f03b1549bb1bfaf37460bb9949cabf49f4435cf96a72d3be3171a97d0e58a`. This is a validation-only development result, not a new test score. No additional Kaggle launch is authorized.
