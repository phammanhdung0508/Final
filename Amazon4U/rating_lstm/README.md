# Amazon rating prediction with an LSTM

This experiment predicts the 1–5 star rating a user gives a specified product. It is separate from the KG/GNN recommendation model. It does not import that model, edit its files, or use the knowledge graph, review text, or product metadata.

## Data and audit

From the worktree's nested `Amazon4U/` directory, the experiment reads the existing Amazon Reviews 2023 Musical Instruments CSVs from the enclosing checkout at `../../../data/raw/benchmark/5core/last_out/`:

- `Musical_Instruments.train.csv`
- `Musical_Instruments.valid.csv`
- `Musical_Instruments.test.csv`

Each file has only `user_id`, `parent_asin`, `rating`, and `timestamp`. `config.yaml` pins each published split's SHA-256; local preparation refuses to bundle a changed file. The audit found 396,958 train rows, 57,439 validation rows, and 57,439 test rows. All timestamps are milliseconds. The train split has six tied user-timestamp groups. There are no duplicate user-item pairs within or across splits.

Validation excludes 62 rows, or 0.11%, because the user or product is absent from train. Test excludes 106 rows, or 0.18%. Three validation timestamps equal the user's latest train timestamp. Each target history still uses only train ratings with a strictly earlier timestamp. See [`results/audit.md`](results/audit.md) for rating counts, file paths, timestamp details, and the complete warm-start audit.

The published split assignments remain unchanged. The experiment retains all 396,958 training targets. For the 57,440 targets with no strictly earlier train rating, both neural models use a learned empty-history vector.

## Models

All models use the same train, warm validation, and warm test targets.

1. The global-mean baseline predicts the train rating average.
2. The user/item bias baseline adds L2-regularized user and product biases to the train average.
3. The pooled model averages the embeddings for each history's product and rating pairs. It does not use their order.
4. The LSTM reads the same embedded pairs in time order. The target product goes through a separate embedding, not through the LSTM.

The pooled and LSTM models share the product and rating embeddings and prediction head. The head uses the history vector, target-product vector, and their element-wise product, then predicts a bounded rating. Training uses MSE and Adam. Validation RMSE selects the checkpoint. The test split is evaluated only after all checkpoints are selected.

Histories use only train ratings earlier than the target timestamp. They sort by timestamp and then by the train CSV row number, and keep the last 50 events. The data loader checks every sample for strict chronology, training-only history sources, and target-event exclusion. The three neural seeds are `42`, `2026`, and `3407`.

## Run the full experiment

From the `Amazon4U/` directory, run:

```sh
.venv/bin/python -m rating_lstm.train --config rating_lstm/config.yaml
```

The command audits the data, runs the 1% user sanity check, and then trains all six neural models. It stops before full training if either sanity model fails to reduce training MSE or if any history fails a leakage assertion. It uses CUDA when available and CPU otherwise. If the data lives elsewhere, pass `--data-dir /path/to/last_out`. Use `--sanity-only` to run the audit and sanity check without full training.

A run writes to `results/` only when no earlier sanity or training output exists there. Otherwise, it uses a new timestamped directory under `results/runs/` rather than replacing earlier results. The command prints the result directory.

## Kaggle GPU execution

`rating_lstm.train` already selects CUDA when available. The Kaggle adapter packages only the runtime code and the three unchanged CSV splits. It waits for private dataset version 1 to be ready, verifies its exact file names/sizes and privacy before pushing, then checks the remote kernel still has the approved dataset attached and matches the staged source hash. The kernel finds the unique mounted directory by its exact split-file set and verifies all three SHA-256 values. It disables kernel internet, requires CUDA, and preserves the existing 1% sanity/leakage gate before full training.

Prepare the local bundle from the `Amazon4U/` project root:

```sh
.venv/bin/python -m rating_lstm.kaggle_job prepare
```

Before uploading data or starting a kernel, check the current weekly GPU quota in Kaggle notebook Settings. The local CLI cannot report remaining quota. Then launch exactly once with the current remaining hours:

```sh
.venv/bin/python -m rating_lstm.kaggle_job launch rating_lstm/.runtime/<run-id> --quota-remaining-hours <hours>
```

If the local process is interrupted after submission, inspect or collect the same kernel without resubmitting:

```sh
.venv/bin/python -m rating_lstm.kaggle_job recover rating_lstm/.runtime/<run-id>
```

The adapter caps queue time at 30 minutes and kernel runtime at 60 minutes. A queued timeout must be handled in Kaggle's website and is never retried automatically. Successful outputs are copied to a new `results/runs/kaggle-<run-id>/` directory. No prior result is replaced.

## Reusable checkpoint for a Python application

### Latest validation-only comparison (2026-12-11)

One private Kaggle run compared MSE and SmoothL1 (Huber, beta 1.0) with seeds 42, 2026, and 3407. It used only train and validation; no test file was staged or loaded. Epochs and loss were selected using validation MAE on 57,377 warm-start rows. Huber's mean MAE was 0.637554 versus 0.691209 for MSE; its paired improvements were 0.049922, 0.050332, and 0.060711 stars across the three seeds. Every Huber seed also beat the previous checkpoint's 0.715598 validation MAE.

The selected Huber checkpoint is `results/runs/kaggle-20261211T041001Z-7de0e91d/rating_lstm.pt` (seed 3407, epoch 3; validation MAE 0.632975, RMSE 1.043789; SHA-256 `428f03b1549bb1bfaf37460bb9949cabf49f4435cf96a72d3be3171a97d0e58a`). The MAE improvement comes with higher validation RMSE than the previous checkpoint (1.017102); this remains a validation result, not a test score. The current `prepare --export-only` command below describes the earlier MSE/RMSE export path; the comparison implementation and run bundle are preserved in `Amazon4U/.worktrees/rating-lstm-experiment/Amazon4U/rating_lstm/`. The checkpoint was loaded with this package's `RatingPredictor` and independently reproduced the reported MAE on CPU.

The benchmark notebooks did not save weights. To produce `rating_lstm.pt`, prepare a separate **export-only** run:

```sh
.venv/bin/python -m rating_lstm.kaggle_job prepare --export-only
```

Use the launch command above with a fresh quota confirmation and authorization. This bundle attaches **only train and validation**. After the sanity and leakage checks, it trains the same LSTM with the three configured seeds, exports the checkpoint with the lowest recorded validation RMSE (lower seed breaks exact ties), and never reads or evaluates test. The collected directory contains the checkpoint plus sanity, selection and provenance reports. The older benchmark test score is not a score for this newly exported checkpoint.

At runtime the app needs PyTorch and the `rating_lstm` package on its Python path, but no GPU, CSVs or YAML config. The app supplies the known user's rating history:

```python
from rating_lstm.checkpoint import HistoryRating, RatingPredictor

predictor = RatingPredictor("rating_lstm/results/runs/kaggle-20261211T041001Z-7de0e91d/rating_lstm.pt")  # load once, on CPU
score = predictor.predict(
    user_id,
    parent_asin,
    as_of_timestamp=prediction_time_ms,
    history=[HistoryRating(item_id, stars, event_time_ms) for item_id, stars, event_time_ms in user_ratings],
)
```

Supply only this user's events, with integer timestamps in milliseconds and integer ratings 1–5. The predictor ignores events at or after the requested time, sorts earlier events stably (input order breaks ties), and retains the newest configured number. Empty history is allowed for known users; unseen users/items and unseen items in the retained history are rejected. Use the same train-only history to reproduce benchmark inputs. This is a rating estimator, not a cold-start or top-K recommendation model. Keep the checkpoint private: it includes the training ID vocabularies as well as model weights. Do not load untrusted checkpoints or expose the file through the client app.

## Results

Each full benchmark run writes:

- `audit.md` and `audit.json` with split, chronology, duplicate, and warm-start findings.
- `sanity.json` with the 1% run and leakage-check counts.
- `metrics.csv` and `metrics.md` with validation and test MAE and RMSE. Neural metrics show mean and sample standard deviation over three seeds.
- `metrics_by_seed.csv` with each seed's scores.
- `rmse_by_history_length.csv` and `rmse_by_history_length.md` with RMSE for history lengths 0, 1–2, 3–5, 6–10, and 11+.
- `rmse_by_history_length_by_seed.csv` with each seed's bucket scores.
- `training_runs.json`, `verdict.json`, and `summary.md` with training curves, the paired-seed comparison, shuffled-history ablation, and final interpretation.

The verdict compares test RMSE. It requires every seed to favor the LSTM and the mean gain to exceed one sample standard deviation against both the bias and pooled baselines. This is a practical three-seed check, not a significance test. The shuffled-history ablation applies a reproducible random permutation to each test history. If its RMSE is within paired seed variation of the ordered LSTM, this run does not show a clear benefit from sequence order.

## Tests

From `Amazon4U/`, run:

```sh
.venv/bin/python -m unittest discover -s rating_lstm -p 'test_*.py' -v
```
