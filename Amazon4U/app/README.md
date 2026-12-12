# Fretline

Fretline is the Amazon4U shopping demo. The P2 store and its recommendation orders run locally from prepared artifacts; live chat sends submitted messages to ChatGPT after operator sign-in.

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

`make` reads an optional, ignored `.env.make` for machine-local settings such as a Node 22 path. Keep credentials out of it. If it sets direct photo URLs for a demo target, pass `FRETLINE_PHOTOS=local` on the command line to use local photos instead.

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

## Run the staff VOC dashboard

From this directory, run `make` to build the frontend and start the staff-only VOC dashboard. The command prints a temporary staff key; enter it on the login screen. A new key is generated after each restart unless `FRETLINE_VOC_STAFF_KEY` is already set. Before serving, the launcher offers a separate ChatGPT sign-in for Ask VOC. Accepting sends staff questions, dashboard scope and chart settings, retrieved review excerpts, aggregate metrics, supported graph facts, and bounded recent conversation context to ChatGPT. Declining starts the dashboard locally with Ask VOC disabled. Press Ctrl+C to stop the server. Use `make demo-voc-customers` (or `make demo-voc-shoppers`) to open the anonymous customer directory; the former `preferences` URL remains a compatibility route to that directory. Use `make demo` to start the storefront.

The VOC launcher prefers `Amazon4U/.venv` when available because on-demand estimates require the existing CPU PyTorch runtime and approved checkpoints; it falls back to `app/backend/.venv` otherwise. If that environment lacks PyTorch, the dashboard and training-only rating history still work, but on-demand estimates are unavailable. The dashboard does not train models.

Ask VOC is a separate staff-only, read-only assistant; it does not use shopping-agent tools, account/cart state, predicted ratings, arbitrary SQL, writes, or external actions. Its bounded backend tools search VOC products, read analytics and original reviews, and optionally read direct facts from the approved graph artifact. Answers cite returned evidence. Review and catalog text is treated as untrusted input. Staff conversation history stays in process memory and is separated by staff browser session.

The launcher uses this app's `data/` directory when it contains `voc.sqlite`; otherwise, it falls back to the main checkout's `Amazon4U/app/data/` artifacts. The recommendation-preference artifact defaults to the ignored `data/recommendation-preferences-v1.json` and can be changed with `VOC_PREFERENCES_ARTIFACT`. Customer-directory artifacts default to `data/customer-profiles-v2.json` and the separate mode-`0600` `data/customer-profile-users-v1.json`; the private user map is server-only and is never returned or served as a static file. Session state defaults to the ignored `data/voc-demo-session.sqlite` file. The VOC review database is opened read-only. When the checked `kg-v3-graph-mi-v8` source is available, `make` verifies its manifest and checksum and copies it into `app/data/voc-graph-mi-v8/`; the running app reads only that prepared copy. If the source is absent, graph facts are reported unavailable rather than inferred.

The staff-only customer directory contains opaque references for the 57,439 users represented in the Musical Instruments test cohort; the test split determines membership only. It lists each user's training-split rating history with product links (the dataset contains ratings and timestamps, not written review text). Test ratings and source shopper IDs are never shown or used as model inputs. For an anonymous user without saved estimates, the app generates a KG+GNN ranking and LSTM rating estimates on demand from training-only data; those estimates are cached in memory, not saved. The existing saved recommendation order and ratings remain unchanged. VOC comments stay separate from user histories, and the Ask VOC panel is hidden on directory/details pages so individual histories are not sent to that assistant.

## Enable Langfuse traces

Langfuse tracing uses Python SDK 4.18.0. Install the locked backend dependencies after upgrading. Langfuse is optional, and the app uses a no-op trace sink when either key is absent. `make demo` loads these variables from the ignored `app/.env` file, or you can export them in the shell:

```sh
export LANGFUSE_PUBLIC_KEY=pk-lf-...
export LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_BASE_URL=https://cloud.langfuse.com
```

`LANGFUSE_HOST` defaults to `https://cloud.langfuse.com`. Set it for a local Langfuse server. By default, traces contain operational metadata, counts, outcomes, tool names, latency and random trace IDs, without shopper text or provider output. To opt in for future live ChatGPT turns, run `make demo LANGFUSE_CAPTURE_CONTENT=1`. Only the exact value `1` enables it. Langfuse receives the current validated shopper message as the root observation input and the final assistant reply as output. A terminal model error can include the message without an output. Local actions, preview turns, provider generations, tools, and separate history, page, tool, or card payloads are not exported. The text is unredacted. Names or IDs inside the message or final reply can still be captured. Old traces are not backfilled, and disabling capture does not remove text already sent. Keyword filtering cannot reliably remove secrets or personal information. Cart confirmation and undo are separate metadata-only traces. View traces in your Langfuse dashboard.

## Build the local catalog

From your `app/` checkout, set `RESEARCH` to the absolute path of the main checkout's `Amazon4U/data` directory. Use the app's Python environment to import the archived metadata and review extract:

```sh
RESEARCH=/absolute/path/to/main/Amazon4U/data
backend/.venv/bin/python -B -m backend.import_catalog \
  --catalog "$RESEARCH"/raw/raw_meta_Musical_Instruments/full-*.parquet \
  --reviews "$RESEARCH/processed/app-reviews-mi-v1" \
  --training "$RESEARCH/raw/benchmark/5core/last_out/Musical_Instruments.train.csv" \
  --output data/catalog-musical-instruments-v2.sqlite
```

The command imports the full Musical Instruments metadata and every review in the existing local app extract. The review extract covers electric guitars, strings, and headphones. It is not the full category review corpus. The importer uses only product IDs from the training CSV. The database stores no training interactions, user IDs, or validation or test data.

`products.in_training_catalog` marks membership in the training split, not support by a specific model checkpoint. Check checkpoint coverage separately before ranking. Metadata-only items can be displayed as catalog items but must not be presented as scored by the model. The import does not change the reviewed guitar allowlist.

The importer streams reviews, caps DuckDB memory at 512 MB, and refuses to overwrite a database. Use a new filename to rebuild. Omit `--training` to create a guitar-only database without training membership. Git ignores the database. Keep the database local unless sharing the archived content is approved.

`products.listing_status` distinguishes the four prototype guitars, known parts, and unreviewed listings. Do not include `known_part` or `unreviewed` listings in the featured demo shortlist. `archived_price_cents` records parseable source amounts. The source does not provide a currency field, so `currency` stays unset. Do not treat these amounts as verified dollar prices until the app adopts an approved currency rule. `reviews.parent_asin` points to a listing. A review can cover a different variant. `import_metadata` records the source revision and input checksums.

## Prepare and run the store

From `app/`, with `RESEARCH` still set, prepare a new store catalog from the imported archive, the catalog list approved in the build decisions, and the Musical Instruments training CSV. The preparer only reads input files. It refuses to overwrite output.

```sh
backend/.venv/bin/python -m backend.prepare_store \
  --source data/catalog-musical-instruments-v2.sqlite \
  --catalog-review "$RESEARCH/reports/fretline-catalog-draft-v3/draft.json" \
  --training "$RESEARCH/raw/benchmark/5core/last_out/Musical_Instruments.train.csv" \
  --output data/fretline-p1-v6.sqlite \
  --report data/fretline-p1-v6-report.json
make demo
```

If `data/fretline-p1-v6.sqlite` already exists and matches the current rules, run `make demo` without the prepare command. Create `data/browse-order-kg-only-v1.sqlite` before the first run as described under Demo shopper login and home picks. If startup reports a rules mismatch, prepare a catalog under a new filename and point `FRETLINE_CATALOG` at it. Do not overwrite an existing artifact. Open `http://127.0.0.1:8766`. The app serves the built React files and API from one FastAPI process. Browse uses `data/catalog-musical-instruments-v2.sqlite`; set `FRETLINE_ARCHIVE` to point at another full local import. The guitar guide uses the prepared store catalog. Both files open read-only, and carts go in a separate SQLite file. It does not read research files while serving. Prices use USD for the approved demo calculations. The source does not verify that currency, and the UI discloses the convention.

Run `make test` to build the frontend and run Python and Playwright tests against the local catalogs and VOC database, including a fake-model Ask VOC browser flow that makes no provider calls. The command fails if required local artifacts are missing. It starts temporary loopback servers with separate state files and prints the path to the logs and screenshots under `data/`. Use `make test-smoke` for the Chromium tooling check alone.

The main search matches all search words in a listing title or looks up an exact listing ID. The guitar guide's exact-model filter uses the verified brand and model aliases instead. Search context IDs in the address identify words stored only in the current session. A copied address does not expose those words to another browser.

The store shows sourced review quotes and links to archived reviews. It does not show automated pros and cons counts. All 144 guitars available in the prepared demo catalog have one locally downloaded photo from their archived 2023 listings. The photos are ignored by Git and are for the local class demo only. The app can read approved files named `data/photos/<parent_asin>.jpg`. The operator asked to remove repeated source labels. The photo source and currency note now appear together under About this catalog. Local photos are the default unless a local Make setting enables direct URLs. The assistant is open when you run `make demo`. There is no real checkout.

## Store catalog scope

Browse and the main search cover the full local Musical Instruments archive, 24 listings at a time. Category filters use the archive's category paths. A listing with no recognized category stays available under Other or unclassified. Listings may have no archived price, photo, or review coverage. The guitar guide still uses the separate electric-guitar catalog. The demo cart accepts any archived listing, even if its price isn't listed, with up to 10 of each item. It does not place orders or take payments. The operator first approved photos for the first Browse page, then approved trying one archived listing photo for every item. Keep the photos local for the class demo. Leave missing images blank rather than borrowing a different listing's photo. This does not authorize public sharing or changes to recommendation rules.

## Non-guitar listing details

The archive detail page shows category, listed specs, descriptions, features, and archived reviews when available. It does not infer missing specs or import new reviews. Build the optional spec index from `app/` to show fields such as connectors, key counts, dimensions, and included components without changing either catalog database:

```sh
backend/.venv/bin/python -B -m backend.archive_specs \
  --archive data/catalog-musical-instruments-v2.sqlite \
  --metadata "$RESEARCH/raw/raw_meta_Musical_Instruments/raw_categories/meta_Musical_Instruments.jsonl" \
  --output data/archive-specs-v1.sqlite
```

The store opens this index read-only. If it is missing, the detail page uses the specs retained in the catalog import.

## Use direct image URLs

Run `make demo FRETLINE_PHOTOS=direct` to load archived photo URLs directly from Amazon's image CDN, or `make demo-voc FRETLINE_PHOTOS=direct` for the staff VOC dashboard. The browser sends no page referrer, but the CDN receives the normal network information for image requests. This mode needs internet access. The app uses a local copy when there is no approved URL and shows a placeholder if an image fails to load. The app doesn't save new photo files.

Direct mode reads the photo URL index at `data/photos/archive-photo-queue.sqlite`. If it does not exist, run the downloader command below with `--prepare-only` to build the index from the local metadata without making any image requests. Run `make demo FRETLINE_PHOTOS=local` to use only local files, even if `.env.make` selects direct mode. Neither mode authorizes public sharing.

Store and VOC product detail pages can show a photo gallery in direct mode; VOC dashboard and product-finder thumbnails use the gallery's main image. With direct images disabled, detail pages and thumbnails fall back to an available local photo or show a placeholder. Browse still shows one photo per item. Galleries use distinct archived listing photos and omit swatches and videos. Build the gallery link index without downloading any images:

```sh
backend/.venv/bin/python -B -m backend.photo_gallery \
  --archive data/catalog-musical-instruments-v2.sqlite \
  --metadata "$RESEARCH/raw/raw_meta_Musical_Instruments/raw_categories/meta_Musical_Instruments.jsonl" \
  --output data/archive-photo-gallery-v1.sqlite
```

Restart the demo in direct mode after building the index. Offline mode continues to show a single local photo per listing, when available.

## Download archived photos

The downloader records one photo per listing in `data/photos/archive-photo-queue.sqlite` and saves JPEGs as `data/photos/<listing-id>.jpg`. It prefers the main photo, then another product photo from the same listing. It never overwrites an existing image. Downloads run separately from the store, which serves the files as soon as they are ready.

From `app/`, pass the local Musical Instruments metadata file to start or resume. The queue reports listings without a photo source separately from failed downloads. The downloader pauses on CDN throttling or when less than 20 GiB of free disk remains.

```sh
backend/.venv/bin/python -B -m backend.download_archive_photos \
  --metadata "$RESEARCH/raw/raw_meta_Musical_Instruments/raw_categories/meta_Musical_Instruments.jsonl"
backend/.venv/bin/python -B -m backend.download_archive_photos --status
```

## Storefront layout

The storefront uses its desktop Penpot prototype as a reference. Browse leads with product photos and Help me choose. Shortlists separate listing price from setup total and keep comparison controls beside results. On narrow screens, cards stack and the comparison table scrolls inside its own keyboard-focusable region.

## Chat status

For offline testing, run `make demo-shopping-preview`. To use ChatGPT, run `make demo`, approve sign-in in the terminal, and open `http://127.0.0.1:8766/` in the same browser. Live mode requires an eligible ChatGPT account and local sign-in registration. The Fretline demo shopper has a separate sign-in under **Account**.

The live assistant keeps up to four recent provider turns per browser session and receives validated current-page context. It can search listings, inspect product details and reviews, show sourced cards, and open Compare. Each message you submit is sent to ChatGPT with the recent provider conversation, current page, and matching archive details. Account and cart data stay local; local account, recommendation, compare, and cart actions remain in the browser. Cart proposals require your exact confirmation before changing the cart, and confirmed changes can be undone.

The original `home-picks-v1.json` and run-19 `home-picks-v2.json` exports remain untouched. The app uses `home-picks-v3.json`, which adds a complete training-only Popularity order for local recommendation fallback. A signed-in shopper can ask ChatGPT for recommendations: Fretline first filters the local run-19 ranking, then tries KG-only PPR and Popularity while preserving category and price constraints. If all three miss, it searches the full archive using the item, category, and price hints; if necessary, it retries fallbacks without the optional title-word filter. ChatGPT receives no product IDs, scores, cards, or tool results; it receives only a sanitized outcome so it can write a natural reply. Cards are assembled from archive rows locally. Follow-ups retain uncorrected needs and avoid products already shown; broad requests can be clarified before searching. On the Compare page, best-fit answers are limited to the compared products and their listing evidence. Signing out removes the recommendation capability. Exact saved-picks requests stay local.

Try these questions:

- On a product page, ask `What product am I looking at?`.
- Ask follow-up questions about products and preferences. Live chat does not send account history or saved recommendations.
- On Browse, ask `Compare the first two` to compare the first two catalog results on the current page, or select two to four products and ask `Compare my selection`. Use **Undo Compare** to return.
- To test a cart proposal, open a product listing and ask `Put two of these in my basket`. Review the item and exact quantity, then choose **Confirm cart change** if you want to apply it. Use **Undo cart change** to reverse a confirmed change.

Archived prices and reviews do not establish current offers or stock. The shopping assistant has no verified product-relationship graph and must not infer compatibility. Ask VOC can report only direct, explicitly supported facts from the separately checked training-only graph artifact; it does not infer accessory links, compatibility, sentiment, or quality from graph relations.

`make demo` defaults to `gpt-5.6-luna` with medium reasoning. The terminal shows the selected model after sign-in. If your account does not list Luna, the launcher stops and shows eligible model names instead of switching silently. Choose a different eligible model with `FRETLINE_CHATGPT_MODEL=<model-slug> make demo`.

To try the scripted assistant, search for `Shure SM7B` and send `Compare the first two`. Select **Undo Compare**, then send `Show me the first one` to see listing evidence. The scripted assistant does not contact ChatGPT.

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

The canonical `Amazon4U/PRODUCT.md` and `Amazon4U/docs/help-me-choose-build-plan.md` live in the main checkout. The run-19 recommendation update is approved for the main checkout; see the current export steps below.

## Demo shopper login and home picks

The top bar has **Sign in as demo shopper**. When signed in, the Account page shows the shopper's past purchases (newest 24 first, with **Show all**), and the home page and Account page show **Recommended for you**: eight products from anywhere in the store, scored offline by the saved Musical Instruments KG v3 hill-climb run 19 checkpoint. The app never runs that model. Everyone sees **Most popular**, the store-wide popularity order. Browse all instruments uses KG-only PPR order for unseen products in the training graph, then the demo shopper's past purchases, then archive-only listings in stable listing-ID order. Filters and pagination cover the full archive.

The shopper is fixed by rule before any score is read: the training shopper with the most training interactions, ties by `user_id`. To create a fresh run-19 report, run from `Amazon4U/`: `.venv/bin/python -B -m scripts.export_fretline_ranking --output data/reports/fretline-demo-shopper-v4/demo-shopper.json`. Then from `Amazon4U/app/`, run `backend/.venv/bin/python -B -m backend.export_home_picks --version 3 --report ../data/reports/fretline-demo-shopper-v4/demo-shopper.json --archive data/catalog-musical-instruments-v2.sqlite --prior-picks data/home-picks-v2.json --output data/home-picks-v3.json`. The output commands intentionally use fresh paths; both exporters refuse to overwrite existing files. The v3 export carries full training-only Popularity order alongside run-19 ranking; no training occurs and validation/test targets are not read. The app requires the v3 artifact for live recommendations, and every listed product must be in the archive.

The Browse order uses the core KG-only PPR settings: `all_ratings`, restart 0.3, fact weight 2, and no series/accessory links. It scores the same fixed demo shopper from the training graph, leaves all listings browseable, and moves training-history items after unowned graph products. From `Amazon4U/`, export the local order with a fresh output path:

```sh
.venv/bin/python -B -m scripts.export_kg_only_browse_order \\
  --archive app/data/catalog-musical-instruments-v2.sqlite \\
  --output app/data/browse-order-kg-only-v1.sqlite
```

The exporter refuses to overwrite, validates graph product IDs against the archive, and writes no shopper ID or scores to the app artifact. It reads training interactions and pinned KG graph inputs only; it does not train or read validation/test targets. `make demo` and `make demo-shopping-preview` require this artifact, or use `FRETLINE_BROWSE_ORDER` to point to a matching local export.
