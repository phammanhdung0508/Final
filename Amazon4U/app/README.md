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
  --output data/fretline-p1-v6.sqlite \
  --report data/fretline-p1-v6-report.json
make demo
```

If `data/fretline-p1-v6.sqlite` already exists and matches the current rules, run `make demo` without the prepare command. If startup reports a rules mismatch, prepare a catalog under a new filename and point `FRETLINE_CATALOG` at it. Do not overwrite an existing artifact. Open `http://127.0.0.1:8766`. The app serves the built React files and API from one FastAPI process. Browse uses `data/catalog-musical-instruments-v2.sqlite`; set `FRETLINE_ARCHIVE` to point at another full local import. The guitar guide uses the prepared store catalog. Both files open read-only, and carts go in a separate SQLite file. It does not read research files while serving. Prices use USD for the approved demo calculations. The source does not verify that currency, and the UI discloses the convention.

Run `make test` to build the frontend and run Python and Playwright tests against both local catalogs. The command fails if either catalog is missing. It starts a temporary loopback server with a separate state file and prints the path to the logs and screenshots under `data/`. Use `make test-smoke` for the Chromium tooling check alone.

The main search matches all search words in a listing title or looks up an exact listing ID. The guitar guide's exact-model filter uses the verified brand and model aliases instead. Search context IDs in the address identify words stored only in the current session. A copied address does not expose those words to another browser.

The store shows sourced review quotes and links to archived reviews. It does not show automated pros and cons counts. All 144 guitars available in the prepared demo catalog have one locally downloaded photo from their archived 2023 listings. The photos are ignored by Git and are for the local class demo only. The app can read approved files named `data/photos/<parent_asin>.jpg`. The operator asked to remove repeated source labels. The photo source and currency note now appear together under About this catalog. It never fetches remote images by default. The assistant is offline in `make demo`. There is no real checkout or external model call.

## Store catalog scope

Browse and the main search cover the full local Musical Instruments archive, 24 listings at a time. Category filters use the archive's category paths. A listing with no recognized category stays available under Other or unclassified. Listings may have no archived price, photo, or review coverage. The guitar guide and demo cart stay on the separate verified electric-guitar catalog. The operator first approved photos for the first Browse page, then approved trying one archived listing photo for every item. Keep the photos local for the class demo. Leave missing images blank rather than borrowing a different listing's photo. This does not authorize public sharing or changes to recommendation rules.

## Non-guitar listing details

The archive detail page shows category, listed specs, descriptions, features, and archived reviews when available. It does not infer missing specs or import new reviews. Build the optional spec index from `app/` to show fields such as connectors, key counts, dimensions, and included components without changing either catalog database:

```sh
backend/.venv/bin/python -B -m backend.archive_specs \
  --archive data/catalog-musical-instruments-v2.sqlite \
  --metadata ../../../../../Amazon4U/data/raw/raw_meta_Musical_Instruments/raw_categories/meta_Musical_Instruments.jsonl \
  --output data/archive-specs-v1.sqlite
```

The store opens this index read-only. If it is missing, the detail page uses the specs retained in the catalog import.

## Use direct image URLs

Run `FRETLINE_PHOTOS=direct make demo-assistant` to load archived photo URLs directly from Amazon's image CDN. The browser sends no page referrer, but the CDN receives the normal network information for image requests. This mode needs internet access. The app uses a local copy when there is no approved URL and shows a placeholder if an image fails to load. The app doesn't save new photo files.

Direct mode reads the photo URL index at `data/photos/archive-photo-queue.sqlite`. If it does not exist, run the downloader command below with `--prepare-only` to build the index from the local metadata without making any image requests. Omit `FRETLINE_PHOTOS=direct` to use local files only. Neither mode authorizes public sharing.

Product detail pages can show a photo gallery in direct mode. Browse still shows one photo per item. Galleries use distinct archived listing photos and omit swatches and videos. Build the gallery link index without downloading any images:

```sh
backend/.venv/bin/python -B -m backend.photo_gallery \
  --archive data/catalog-musical-instruments-v2.sqlite \
  --metadata ../../../../../Amazon4U/data/raw/raw_meta_Musical_Instruments/raw_categories/meta_Musical_Instruments.jsonl \
  --output data/archive-photo-gallery-v1.sqlite
```

Restart the demo in direct mode after building the index. Offline mode continues to show a single local photo per listing, when available.

## Download archived photos

The downloader records one photo per listing in `data/photos/archive-photo-queue.sqlite` and saves JPEGs as `data/photos/<listing-id>.jpg`. It prefers the main photo, then another product photo from the same listing. It never overwrites an existing image. Downloads run separately from the store, which serves the files as soon as they are ready.

From `app/`, pass the local Musical Instruments metadata file to start or resume. The queue reports listings without a photo source separately from failed downloads. The downloader pauses on CDN throttling or when less than 20 GiB of free disk remains.

```sh
backend/.venv/bin/python -B -m backend.download_archive_photos \
  --metadata ../../../../../Amazon4U/data/raw/raw_meta_Musical_Instruments/raw_categories/meta_Musical_Instruments.jsonl
backend/.venv/bin/python -B -m backend.download_archive_photos --status
```

## Storefront layout

The storefront uses the desktop Penpot v3.1 prototype as its reference. Browse leads with product photos and the Help me choose entry. The shortlist separates the listing price from the setup total and keeps the comparison controls beside the results. On narrow screens, cards stack and the comparison table scrolls inside its own keyboard-focusable region, not across the page. These layout changes do not change which guitars appear or how they rank.

## Try the local assistant

Run `make demo-assistant` from `app/`. Open `http://127.0.0.1:8766`, run the $250 demo search, and choose **Ask the assistant**. The local adapter uses fixed patterns. It is not a frontier model.

- Ask **What pickups does the first guitar have?** to get a listing reference. Open an individual guitar and ask **What do buyers say about tuning?** to look for an archived review.
- Ask **Compare the first two guitars** to open Compare. Choose **Undo Compare** to return.
- Ask **Make my budget $230** and apply the proposed filter yourself. Ask **Add the second guitar to my cart** and choose **Yes, add it** to change the cart.

Chat stores the latest 30 turns in the existing local SQLite session database. Reopening the panel reads saved turns without rerunning the assistant. Saved proposals do not execute on restore. Use the local demo only. No external provider, GraphRAG, payment, or publishing is enabled. `make test` checks the store with chat off and then runs the local assistant flow in separate temporary state.

## Start the private ChatGPT demo

From `app/`, stop any demo using port 8766 and run `make demo-chatgpt` in your terminal. This mode is only for you playing the buyer. It requires an eligible ChatGPT account, a local browser, and `openssl` to verify the sign-in. It needs no API key.

1. Approve the message-sharing prompt in the terminal.
2. Authorize Fretline on OpenAI's sign-in page, then return to the terminal and pick a model. Set `FRETLINE_CHATGPT_MODEL` to an eligible model slug if you already know which one you want.
3. Open `http://127.0.0.1:8766/` in the same browser. The shopping sidebar has no sign-in button. Other browser sessions use the local assistant.

The launcher saves the registration ID under `data/.chatgpt-operator/` and keeps the session credentials in memory. Stop the demo to end the local session. If the token expires, the plan reaches its limit, or the model fails, the local assistant takes over. Run `make demo-assistant` to skip sign-in entirely.

Only the current message goes to the [plan-usage Responses API](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference), and only when the local assistant cannot classify it. Fretline resolves products, prices, evidence, and cart actions locally. Tests use fake OpenAI responses. They do not establish eligibility for any live account.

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

## Demo shopper login

The top bar has **Sign in as demo shopper**. When signed in, the Account page shows the shopper's 22 past purchases from the Amazon4U training split, and the home page and Account page show **Recommended for you**. Those four guitars come from the saved step 4 KG + GNN model (run 1), scored offline. The app never runs the model. Guests see only **Most popular electric guitars**, the Popularity order, and the archive browser is labelled as not ranked.

The shopper is fixed by rule before any score is read: the training shopper with the most training interactions on the 159 confirmed guitars, ties by `user_id`. To rebuild `data/demo-shopper-v1.json`, run `../data/reports/fretline-demo-shopper-v1/score_demo.py` from `Amazon4U/`, then `backend.export_demo_shopper` (usage is in its docstring). Validation and test data are never read. Without the file, the sign-in button is hidden.
