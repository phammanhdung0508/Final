# Fretline VOC dashboard

Staff-only, read-only feedback analytics for the Musical Instruments review extract. VOC data lives in a separate SQLite database; it is not added to the recommendation catalog, shopper state, or shopping-agent inputs. Ask VOC is a separate optional assistant and receives only the scoped evidence returned by its validated read tools after its own ChatGPT sign-in.

## Data source and scope

The loader reads `reviews.jsonl.gz` and `manifest.json` from `Amazon4U/data/processed/app-reviews-mi-v1/`, plus product titles from the two `full-*.parquet` files under `Amazon4U/data/raw/raw_meta_Musical_Instruments/`. The checked-in manifest identifies Amazon Reviews 2023 revision `2b6d039ed471f2ba5fd2acb718bf33b0a7e5598e` and records a filtered extract of 119,491 reviews across electric guitars, guitar strings, and headphones (1,222 products). This is not the complete source review corpus. The extract retains rating, title, text, timestamp, verified-purchase flag, and helpful-vote count; it omits reviewer IDs. The loader does not read benchmark CSVs or fabricate feedback.

## Ingest

From `Amazon4U/app/`, run:

```sh
backend/.venv/bin/python -m backend.voc.ingest \
  --reviews ../data/processed/app-reviews-mi-v1 \
  --metadata ../data/raw/raw_meta_Musical_Instruments/full-00000-of-00002.parquet \
             ../data/raw/raw_meta_Musical_Instruments/full-00001-of-00002.parquet \
  --output data/voc.sqlite
```

For a small development import, add `--limit 500`. Re-running against the same source and topic config is safe: review rows are upserted with deterministic source IDs. The database records source and config hashes and refuses a changed source revision, extract, or topic config; use a new output database for a new data/config version. A limited import is not reset by a later limited run; it can be completed by running the command without `--limit`.

## Staff access and app startup

No staff identity/role system exists in this app. VOC uses a separate shared staff key as a minimal `is_staff` gate; shopper demo sessions and live-chat operator cookies do not grant VOC access. Keep the key private and at least 32 characters long. For convenient local use, put `FRETLINE_VOC_STAFF_KEY=<private-random-key>` in the ignored `app/.env`; the Makefile exports it to the app process. From `app/`, run:

```sh
make demo-voc
```

This builds the frontend, prepares the checked training-only product graph under `app/data/voc-graph-mi-v8/` when its source is available, and starts the local app. The launcher prints a temporary staff key, then offers an independent ChatGPT sign-in for Ask VOC. Accepting sends the staff question, current dashboard scope and chart settings, retrieved metrics, relevant original-review excerpts, and supported graph facts to ChatGPT. Declining still starts the local dashboard with Ask VOC disabled. Open `http://127.0.0.1:8765/?view=voc-login` and enter the staff key. For a manual offline launch, export `FRETLINE_VOC_STAFF_KEY` in the shell and run `backend/.venv/bin/python -m uvicorn backend.store_api:demo --factory --host 127.0.0.1 --port 8765` from `app/`.

Staff API data routes are under `/api/voc/`; without a valid signed, HTTP-only, eight-hour staff cookie, they return HTTP 403. If the staff key is unset or too short, sign-in is disabled. Keep the app on a trusted network; this shared-key gate is not user-specific SSO or an authorization audit trail. The ChatGPT OAuth flow for Ask VOC uses a separate callback and does not issue or reuse the shopping-agent cookie.

## Ask VOC

`POST /api/voc/assistant` is available only to a staff session when the separate Ask VOC model is configured. It accepts a strict question and validated current-screen context, rejects oversized or cross-origin browser requests, and returns a bounded answer with evidence citations and an optional validated navigation suggestion. It does not accept SQL, model-generated queries, arbitrary tool names, or write actions.

The assistant can search products in the VOC extract, read aggregate dashboard metrics and rising-issue comparisons, compare periods, read a product-period summary, find bounded pages of original reviews and open a longer excerpt only for a review found during the same turn, read bounded aggregate chart data, and read direct facts from the checked graph artifact. Dashboard scope is always retained; tool filters may only narrow review search. Every factual answer must cite evidence returned during that turn. The prompt distinguishes aggregate ratings, original customer text, and graph facts; it treats review and catalog text as untrusted and forbids claims about causation, sentiment, compatibility, quality, recommendations, or predicted ratings without supporting evidence.

When staff ask for a chart, Ask VOC chooses a suitable 2D form and returns a short JavaScript Canvas drawing script plus the evidence ID for the bounded aggregate dataset it used. The chat renders the chart in an opaque sandboxed iframe using a worker with a 600 ms time limit. The frame has no network, storage, or parent-DOM access; staff can inspect the script in a disclosure. This is not TypeScript execution or arbitrary React code. Chart data comes from the read-only tool result and the citation shows the active scope and sample sizes.

The graph loader verifies the exact approved `kg-v3-graph-mi-v8` table checksum, schema, source manifest, training-product count, and exclusion of held-out products. It excludes accessory relations and exposes at most 24 direct facts per product. The Make target copies the checked artifact into `app/data/voc-graph-mi-v8/`; runtime reads that prepared copy, not the research/training directory. Missing graph coverage is reported honestly. No graph traversal is supported.

The operator can decline ChatGPT sign-in to run the dashboard offline. When signed in, the user question, current dashboard context, selected-chart settings, bounded recent question/answer turns, retrieved aggregate values, selected original-review excerpts, and supported graph facts are sent to the existing ChatGPT integration. Prior turns are fenced as untrusted context. The model has no access to the shopping assistant or its tools. Recent question/answer turns are held in process memory per staff browser cookie, not persisted, and are cleared on logout. The app has no per-staff identity or audit trail beyond the shared key.

## Filters, periods, and ranking

All data endpoints accept the same filters: inclusive `date_from` / `date_to`, `source`, `topic`, `product_id`, repeated `rating` values, `verified`, and literal case-insensitive text search `q`. Lists are read-only and paginated (default 25, maximum 100). Date filters apply consistently to overview, topic-summary, trend, issues, products, and original comments. If dates are omitted, the current period defaults to the 90 days ending on the newest review date in the selected extract; the previous period is the immediately preceding interval with the same inclusive number of days. With only one date boundary supplied, the other boundary is completed using that rule.

- **Volume change:** `current_count - previous_count`; percent change is `(current - previous) / previous * 100`, and is unavailable when the previous count is zero.
- **Average rating:** arithmetic mean of the 1–5 source star ratings; change is current mean minus previous mean, in rating points.
- **Low-rating share:** percentage of reviews rated 1–2 stars. Show the difference from the previous period in percentage points. This is a rating measure, not sentiment.
- **Rising issues:** for each topic, compute `low_rating_share = 1–2★ reviews tagged with topic / all reviews tagged with topic` within each period and the active filters. Rank by the positive percentage-point change `(current share - previous share) * 100`, then by current topic-review count. A topic is shown only when it has at least `minimum_count` reviews in **both** periods. The configurable default minimum is 5. Top affected products are ordered by tagged-review count. Staff can sort the overview by biggest increase or most current 1–2★ reviews. Current and previous low-star counts open the matching topic, period, and rating-filtered reviews.
- **Product triage:** volume, mean rating, and 1–2★ share are computed from the filtered current-period reviews. Volume change is the current count minus the previous-period count. No proprietary marketplace score is inferred.

Trend buckets are Monday-based weeks or calendar months. A selected point links to the exact inclusive date range represented by that bucket. The chart uses calendar spacing and breaks the line across periods with no reviews; rating-axis ticks match the 1–5 star scale. The overview keeps the line chart and provides one switchable chart area for topic frequency, topic counts across current and previous periods, rating distribution, and products for a selected topic. In topic-change view, each period's count opens reviews tagged with that topic in that exact period. Topic bars count each review once per topic ID; topic counts can exceed the review sample because reviews may match multiple topics. Rating and topic chart views use the active dashboard filters. Product-by-topic bars appear only when a topic filter is selected and link to product investigation. All KPI cards and charts display sample sizes; issue and product tables expose counts alongside shares/ratings.

## Product investigation

The staff product route uses `voc_page=product`. Existing Explorer links with `voc_page=explorer&product_id=...` remain Explorer pages. The overview's "Read matching reviews" action opens the Explorer with its current filters. Product links from the overview, issue detail, and review cards open the product route with those filters intact. Issue detail's sample comments are helpful-vote-sorted 1–2★ reviews from the current period; separate links open low-star reviews from either comparison period or all current-period comments.

The product finder searches the titles and ASINs returned by `/api/voc/options`. It does not change review filters until you choose a product.

`GET /api/voc/products/{product_id}/investigation` accepts the product ID, optional inclusive date bounds, and optional source. It returns the canonical title, resolved date range, review count, counts for each 1–5 star rating, and nonzero topic counts. A known product with no reviews in the selected period returns zero counts. An unknown product returns HTTP 404.

The summary counts reviews for the selected product, period, and source. Rating, topic, verification, and text filters apply only to the original comments from `/api/voc/feedback`. The product page requests 20 comments per page and supports newest-first and most-helpful sorting. It shows the full archived title and review text. Any comment-filter change resets the list to page 1.

A review counts once per topic ID, even when multiple keyword rules match it. The product page lists every nonzero topic in count order. Topic counts describe keyword matches, not positive or negative sentiment. The summary always covers the selected product period, not only the current comment page or its filters.

## Topic rules and limitations

`topics.json` is the transparent v1 taxonomy. Matching is case-insensitive whole-word/phrase matching against the original review title and text. Each stored match includes its topic, rule ID, and matched term; a review can have multiple topics. The staff-only `GET /api/voc/topic-summary` endpoint returns current and previous period counts under the active filters. The overview rating distribution returns one count for each rating from 1 to 5, including zero-count ratings. The current topics are:

- Setup instructions unclear
- Sound quality
- Build quality and durability
- Shipping and packaging
- Price and value
- Fit and compatibility
- Missing parts

Keyword tags can miss paraphrases and can match a word in a positive or unrelated context. Rising-issue ranking therefore describes changes in **star ratings among keyword-tagged reviews**; it does not establish causation or sentiment. The source is historical review text only. V1 does not include AI summaries, sentiment models, alerts, exports, in-app feedback, reviewer identity, or additional Amazon categories. No chart library is installed; the dashboard uses an accessible SVG trend chart, labeled horizontal bar lists, and HTML tables.

## Recommendation-preference estimates

**Status.** The first local release is an offline, staff-only estimate view. It does not change the shopper recommendation row, the run-19 ordering, VOC review data, or model inputs.

The versioned local artifact is `app/data/recommendation-preferences-v1.json` (ignored by Git). Generate it from the main Amazon4U data checkout with:

```sh
cd /path/to/worktree/Amazon4U/app
/absolute/path/to/main/Amazon4U/.venv/bin/python -B -m backend.export_recommendation_preferences \
  --source-root /absolute/path/to/main/Amazon4U \
  --output data/recommendation-preferences-v1.json
```

The exporter verifies the pinned hashes of the existing `home-picks-v3.json`, timestamped run-19 demo-shopper report, Musical Instruments training CSV and rating checkpoint; it also checks that the read-only archive catalog contains titles for the exact history and recommendations. It resolves the shopper by an exact unique match on `(parent_asin, timestamp_ms)`, checks the reported most-interactions/tie-by-user-id rule and the saved dates/ratings, then uses the exact training ratings and timestamps. It refuses a different run-19 ranking or KG+GNN checkpoint, and pins the MSE rating-LSTM checkpoint by SHA-256. It does not train, read validation/test data, or infer event times from rounded dates.

Schema v1 stores generation/prediction timestamps; run-19 and rating-LSTM model identities and checksums; source-file and exact-history checksums; history event counts and latest timestamp; supported/unavailable counts; and exactly eight ordered product estimates. The artifact never contains the shopper's user ID or raw history events. Writes are atomic and refuse to overwrite an existing output. A missing or invalid artifact makes only this VOC page unavailable; it does not prevent app startup or change recommendations.

The staff-only `GET /api/voc/recommendation-preferences` route validates the local artifact, adds coverage from a read-only query of the existing VOC database and returns `Cache-Control: no-store`. The API reads JSON only and does not import or require PyTorch; checkpoint inference is offline. VOC filters are not prediction inputs. Products absent from the review extract are labeled “No VOC coverage in this extract”; that says nothing about complaints or shopper preference. The customer details page keeps the original KG+GNN order and labels rating-LSTM estimates of 4.0 or higher “Expected to like”, estimates of 2.0 or lower “Expected to dislike”, and other available estimates “No clear signal”. Missing estimates remain separate. These display rules are not probabilities or claims about observed customer feelings, and they do not re-rank products. The page links covered products to the existing investigation page with active evidence filters intact. VOC topics and comments are separate observed evidence and do not explain an individual model estimate.

## Anonymous customer directory

The staff-only directory lists opaque references for the 57,439 users represented in the Musical Instruments 5-core last-out test cohort. The test split determines membership only: its product IDs, ratings, and timestamps are never returned or used as model inputs. Directory cards show each user's training-history count, 1-to-5-star distribution, and latest rating date. The “Open example profile” action opens the one profile with saved recommendation estimates. The directory's rating history is built exclusively from the matching user's training-split events and shows date, product, and star rating. The benchmark has no written review text; Amazon links point to product pages, not user-authored reviews. VOC comments remain a separate dataset and are not attributed to these anonymous users.

For a user with saved estimates, the details page preserves the original run-19 order and rating estimates. For other users, opening details generates a KG+GNN ranking and LSTM estimates from the latest 50 training events strictly before prediction time. Generated results are cached in memory only and do not alter saved recommendations. The page shows the customer's history summary while estimates load or fail. The full training-history table starts collapsed and opens on request. The Ask VOC panel is not shown on customer-directory or history pages.

The staff-only `GET /api/voc/customers` route returns bounded pages and reference-prefix search. `GET /api/voc/customers/{profile_ref}` returns profile details, and `GET /api/voc/customers/{profile_ref}/rating-history` returns paginated training-only events. These routes and per-user generated estimates require the staff cookie and return `Cache-Control: no-store`. The public profile artifact contains opaque references and aggregate metadata only; the separate source-ID map is mode `0600`, read only by server-side inference, and never returned or served statically.

Generate the directory in an isolated feature worktree from the read-only main data checkout:

```sh
cd /path/to/worktree/Amazon4U/app
/absolute/path/to/python -B -m backend.export_customer_profiles \
  --source-root /absolute/path/to/main/Amazon4U \
  --output data/customer-profiles-v2.json \
  --user-map-output data/customer-profile-users-v1.json
```

The exporter pins the training and test source hashes and expected cohort size, reads test `user_id` values only for membership, aggregates history from the training CSV, writes both outputs atomically with mode `0600`, and refuses overwrite. It does not train or evaluate a model.

## Recommendation context in Feedback Explorer

Feedback Explorer can compare one selected anonymous profile's existing top-eight recommendations with archived review counts under the active VOC filters. Each row shows KG+GNN rank, the Rating LSTM estimate, and how many reviews from other customers match the filters. The view preserves recommendation order and does not treat archived reviews as evidence about the selected profile. It distinguishes no archive coverage from zero matching reviews. The feature uses the existing customer recommendation and feedback endpoints. It does not train models or add backend routes.

See [Recommendation context in Feedback Explorer](../../../docs/voc-feedback-explorer-context.md) for the state shape, filter behavior, and design tradeoffs.
