# Fretline

Fretline is the Amazon4U shopping demo. The P2 store runs locally and does not run training or call a language model.

| Path | Purpose |
|---|---|
| `frontend/` | React storefront and JavaScript dependencies. |
| `frontend/tests/` | Playwright browser tests. |
| `backend/` | FastAPI backend and optional shopping agent. |
| `tests/` | Python application tests and the ignored local Chromium download. |
| `data/` | Local catalog and approved, versioned model exports. Git ignores the contents. |

The application reads prepared artifacts from `app/data/`. It does not read raw research data or training run directories while serving requests. Keep credentials and generated artifacts out of Git.

## Install the development tools

Use Linux with Node.js 22.12 or later in the 22.x series, npm, and Python 3.13. The setup was tested with Node.js 22.23.1, npm 10.9.8, and Python 3.13.11. Use `npm ci` to install the versions in `frontend/package-lock.json`.

From `app/`, install the frontend tools and run the browser smoke test:

```sh
cd frontend
npm ci
npm run browser:install
npm run test:browser
cd ..
```

Both scripts use the same app-local Chromium path. If Chromium reports missing Linux libraries, install the Playwright browser system dependencies for your distribution and rerun the smoke test.

Create the isolated Python environment and install the locked development dependencies:

```sh
python3.13 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements-dev.lock
backend/.venv/bin/python -m pip check
```

`backend/requirements.txt` and `backend/requirements-dev.txt` list direct dependencies. When they change, install them in a fresh Python 3.13 environment, run `pip check`, and regenerate `backend/requirements-dev.lock` with `python -m pip freeze` from that environment. Verify the new lock in another fresh environment.

## Build the local catalog

From the main workspace root, use the Fretline worktree's Python environment to read the existing archived metadata and review extract:

```sh
APP=Amazon4U/.worktrees/fretline-app/Amazon4U/app
"$APP/backend/.venv/bin/python" "$APP/backend/import_catalog.py" \
  --catalog Amazon4U/data/raw/raw_meta_Musical_Instruments/full-*.parquet \
  --reviews Amazon4U/data/processed/app-reviews-mi-v1 \
  --training Amazon4U/data/raw/benchmark/5core/last_out/Musical_Instruments.train.csv \
  --output "$APP/data/catalog-musical-instruments-v2.sqlite"
```

The command imports the full Musical Instruments metadata and every review in the existing local app extract. The review extract covers electric guitars, strings, and headphones. It is not the full category review corpus. The importer uses only product IDs from the training CSV. The database stores no training interactions, user IDs, or validation or test data.

`products.in_training_catalog` marks membership in the training split, not support by a specific model checkpoint. Check checkpoint coverage separately before ranking. Metadata-only items can be displayed as catalog items but must not be presented as scored by the model. The import does not change the reviewed guitar allowlist.

The importer streams reviews, caps DuckDB memory at 512 MB, and refuses to overwrite a database. Use a new filename to rebuild. Omit `--training` to create a guitar-only database without training membership. Git ignores the database. Keep the database local unless sharing the archived content is approved.

`products.listing_status` distinguishes the four prototype guitars, known parts, and unreviewed listings. Do not include `known_part` or `unreviewed` listings in the featured demo shortlist. `archived_price_cents` records parseable source amounts. The source does not provide a currency field, so `currency` stays unset. Do not treat these amounts as verified dollar prices until the app adopts an approved currency rule. `reviews.parent_asin` points to a listing. A review can cover a different variant. `import_metadata` records the source revision and input checksums.

## Prepare and run the store

From the main workspace root, prepare a new store catalog from the imported archive, the catalog list approved in the build decisions, and the Musical Instruments training CSV. The preparer only reads input files. It refuses to overwrite output.

```sh
RESEARCH="$PWD/Amazon4U/data"
cd Amazon4U/.worktrees/fretline-app/Amazon4U/app
backend/.venv/bin/python -m backend.prepare_store \
  --source data/catalog-musical-instruments-v2.sqlite \
  --catalog-review "$RESEARCH/reports/fretline-catalog-draft-v3/draft.json" \
  --training "$RESEARCH/raw/benchmark/5core/last_out/Musical_Instruments.train.csv" \
  --output data/fretline-p1-v5.sqlite \
  --report data/fretline-p1-v5-report.json
make demo
```

If `data/fretline-p1-v5.sqlite` already exists, run `make demo` without the prepare command. Open `http://127.0.0.1:8766`. The app serves the built React files and API from one FastAPI process. It opens the prepared catalog read-only and saves carts in a separate SQLite file. It does not read research files while serving. Prices use USD for the approved demo calculations. The source does not verify that currency, and the UI discloses the convention.

Run `make test` to build the frontend and run Python and Playwright tests against the prepared catalog. The command fails if the catalog is missing. It starts a temporary loopback server with a separate state file and prints the path to the logs and screenshots under `data/`. Use `make test-smoke` for the Chromium tooling check alone.

Exact catalog search uses the selected listing brand and model aliases derived from the leading listing name. It does not match arbitrary words elsewhere in titles. Search context IDs in the address identify words stored only in the current session. A copied address does not expose those words to another browser.

The store shows sourced review quotes and links to archived reviews. It does not show automated pros and cons counts. Listing photos use placeholders until downloads are separately approved. The app can read approved files named `data/photos/<parent_asin>.jpg`. It never fetches remote images. The assistant is offline. There is no real checkout or model provider call.

## Verify review counts before reintroducing them

The catalog classes, included items and short names were confirmed by the user on 2026-11-30 in `Amazon4U/data/reports/fretline-catalog-draft-v3/review.md` in the main checkout. Pros and cons stay deferred. The local `data/p1-review-v1/` packet contains the draft audit, proposed keyword file, and 50 reviews for human labeling. Keep the review text local. The audit checks the draft scores and totals, not whether each listing is classified correctly.

Save a separate `keywords.reviewed.json` with `status` set to `reviewed` only after someone reviews the entries. Fill the `human_labels` column without using the keyword matcher. From `app/`, run:

```sh
backend/.venv/bin/python -m pytest tests
backend/.venv/bin/python backend/review_keywords.py \
  data/p1-review-v1/keywords.reviewed.json data/p1-review-v1/review-labels.csv
```

The second command rejects incomplete labels and reports differences by review ID. Resolve differences before using the rules to precompute pros and cons in any later release. P2 does not use this checker at runtime.

P1 and P2 use one process and SQLite. They do not require Redis or Docker Compose. Pydantic AI is installed without a provider extra and stays unused in P1 and P2.

The canonical `Amazon4U/PRODUCT.md` and `Amazon4U/docs/help-me-choose-build-plan.md` live in the main checkout. Review the design and get implementation approval before adding application code.
