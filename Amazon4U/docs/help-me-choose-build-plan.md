# Build Fretline's Help me choose feature

**Status.** Proposed, updated 2026-11-30 to match the final Penpot design. This plan does not approve implementation, dependencies, model assignments, paid calls, or deployment. `../PRODUCT.md` gates implementation on review of Penpot `v3.1 · Current design`. P1 and P2 are built and merged (see "Build status" under "Build and verify in order"). Design sign-off was not recorded as a separate statement.

Build a desktop electric-guitar shopping demo. A first-time shopper should be able to describe what they need, see the total cost to start playing, get a shortlist of complete guitars, compare the exact products they select, and add one to a demo cart. Chat should make the same task easier without taking control of the ranking or the cart.

## How to read this

See the [Mermaid design diagrams](help-me-choose-diagrams.md) for the buyer and request flows. The [class](help-me-choose-diagrams.md#6-code-and-class-diagram), [component](help-me-choose-diagrams.md#7-component-diagram), and [container](help-me-choose-diagrams.md#8-container-diagram) views show the proposed data contracts, backend modules, and demo services.

Run the phases in order. Each phase ends with evidence someone else can inspect. Review the browser behavior, not just the test output. Do not start the next phase until the current phase passes or the operator agrees to a documented change. This is a local feature plan, not a PR program or an instruction to open PRs. Start implementation only after design sign-off and explicit approval. Put code and tests in an isolated Amazon4U worktree.

## List the proposed application features

This is the feature inventory for the first runnable demo. It describes proposed scope, not features that already exist. P0 confirms which rows are required for grading.

| Feature | What the shopper can do | Phase |
|---|---|---|
| **Browse and search** | Open the electric guitar catalog or search for an exact brand or model without using the guide. Rule 7. | P2 |
| **Help me choose guide** | Describe needs in their own words or set filters for goal, budget, sound, hand, body shape, extras and brand. See the understood words as "Searching for:" tags and the rest under "You said". Edit or clear any tag. Rules 1, 2 and 5. | P2 |
| **Ranked shortlist** | See four complete guitars with the total to start playing, the sound line, the order label and review quotes for the buyer's own words. Rules 1, 2, 4 and 9. | P2 |
| **Problem states** | No matches with one-click fixes, one match with close matches, a question for vague words, answers not in the data, loading, assistant offline, and Compare with fewer than two guitars. Rule 6. | P2 and P3 |
| **Side-by-side comparison** | Pick two to four guitars and compare those exact products: "In short", photos, one sourced quote, plain-word specs, the total to start playing, and Add to cart. See missing specs as 'Not listed'. Rules 3 and 4. | P2 |
| **Product page** | Open any demo listing to see its photos, read its description and specs, check facts against their sources, and see any listing conflicts. No video and no Save button in v1. Rule 10. | P2 |
| **Buyer reviews** | Read archived reviews on the product page, see their star distribution, and filter by rating. Keep buyer quotes separate from specs and warn when reviews may cover other variants. | P2 |
| **Demo cart** | Add or remove a guitar and change its quantity. See "What else you need to play" for the amp or cable the guitar does not include. The demo does not collect payment or place an order. Rule 3. | P2 |
| **Resume the shopping session** | Return from a product page or reload in the same valid session. Restore the same filters, shortlist and comparison from the page address, and the cart and chat history from the session, without an LLM call. | P2 and P3 |
| **Language-model tags** | Optionally let a language model propose tags for wording the local word list misses. FastAPI checks them and shows every change. Rule 5. | P3 |
| **Optional shopping assistant** | Change a constraint, ask about products, have the assistant open Compare, or request evidence from the side panel. The assistant asks before adding to the cart and does not choose the ranking. Rule 8. | P3 |
| **Answers with sources (RAG)** | Ask about a listing and get an answer backed by catalog facts or linked review excerpts. | P3 |
| **Graph-backed relationship answers (GraphRAG)** | Ask how two products are connected and see the source behind an actual graph path. Include a demo example only if the graph adds useful evidence beyond the catalog. | P3 and P4 |

**Deferred.** The phone version, strings and headphones, accounts and saved lists (the Saved guitars board stays in Penpot only, agreed 2026-11-30), video tours, personalized ranking, live prices and stock, real checkout, and open-ended graph exploration.

## What we already know

| Area | Evidence and consequence |
|---|---|
| Product | `../PRODUCT.md` defines Fretline as a web-first demo store for first-time guitar buyers, experienced shoppers, and graders. Chat is optional and never ranks. The comparison accepts the exact two to four products the shopper selects. |
| Design | `help-me-choose-app-idea.md` records the current needs text box, editable tags, follow-up chat side panel, and product-page reviews. Use the latest Penpot review, not the earlier boards, to settle details. The two product-page mockups are examples, not a limit on product routes in the application. No real checkout or outbound Amazon purchase links. |
| Catalog | The archived electric-guitar (solid-body) subset has 430 listings. A strict price below $300 returned 124 category-and-price matches. Two were replacement necks. Another 219 had no recorded price. Category and price alone are not enough for a trustworthy shortlist. |
| Product facts | The source lists pickups, bridge, handedness, and other specs for many guitars. Some values are wrong or inconsistent. In our sample, a Squier model had Fender in its catalog brand field and in the graph. Preserve the disagreement instead of presenting the graph as independent confirmation. |
| Reviews | `../data/processed/app-reviews-mi-v1/` has archived written reviews and a source manifest. Listing ratings and written review counts describe different sets. Some reviews may refer to other variants. The final design shows real quotes plus pros and cons counted by a written keyword rule (rule 4). It has no invented scores. |
| Graph | The graph tied a Fender tuner to the catalog's Fender brand for a Squier guitar. A catalog lookup found the same connection in that example. It did not verify whether Ernie Ball 12-56 strings fit that exact Telecaster. Our spot check did not establish a need for a graph server. |
| Recommender | Amazon4U has Popularity, LightGCN, and KG-only research code. A research score does not tell us if a constrained shopping shortlist works well. Popularity for the v1 guest story was agreed on 2026-11-30. KG + GNN mostly ranks popular products (`kg-gnn-v3-why.md`), so it joins the demo only under the conditions in the decision checklist. The first store flow does not wait for it. |

## What remains unclear

Use the [complete-demo decision checklist](help-me-choose-build-decisions.md) to record the operator's answers before drafting the one-shot build brief.

The [model jobs proposal](help-me-choose-model-jobs-proposal.md) offers KG + GNN for the featured personalized demo and Popularity for guests. It is an alternative to the guest-only default below and does not replace it until approved. The [AI decision flow](help-me-choose-ai-decisions.md) shows where the optional frontier model fits and what stays local.

| Question | Who or what settles it | Proposed default |
|---|---|---|
| Is the current Penpot build approved? | The operator reviews the desktop flow and states sign-off. Notes in the repo are not sign-off. | Stop before code changes. |
| Which parts of the latest design are required in the first runnable demo? | The operator confirms the grading deliverable. | Electric guitars only. Include search, shortlist, compare, product details, reviews, and a demo cart. Do not promise strings, headphones, or accounts. |
| Which words can become reliable filters? | Audit catalog coverage and manually inspect examples for handedness, pickup type, body shape, weight, and included extras. | Enforce product type and verified specs. Do not infer weight from inconsistent listing values. Map sound words only through the reviewed pickup table (rule 2). |
| How do we handle 'about $250' or conflicting requests? | Apply rule 1 below. Verify the same behavior through the page and chat. | The budget is the total to start playing. It labels setups as within or over and never hides that a setup is over. |
| Which ranking can the demo use? | Confirm an allowed training-based popularity artifact. For personalization, verify artifact availability, IDs, scoring of filtered candidates, and CPU response time before proposing a switch. | Agreed 2026-11-30: Popularity for the v1 guest story, labelled "Order: most reviewed among guitars that fit $250". Use an explicitly labeled deterministic sort if the ranker is not approved or cannot score the set. Leave personalization out of v1 unless the conditions in the decision checklist, section 1, are met. |
| Which media and review text can the demo show? | Check the source terms and the operator's asset approval before bundling or sharing. | Agreed 2026-11-30: listing photos for the local class demo only, labelled "Photo from the 2023 listing". No video in v1. Use placeholders if the demo is shared beyond a local presentation. Keep reviews local until redistribution is cleared. |
| Which LLM and where does the demo run? | Provider, retention terms, outbound data approval, and hosting remain open. Compare allowed providers on the same scripted tasks after approval. | Local demo. No external model calls by default. The core store works with the agent disabled. Changed 2026-12-01: the user approved an opt-in private ChatGPT mode (P3). |

## Rules for v1

**Status.** Written 2026-11-30 to match the final Penpot design, and revised the same day after a second four-model review and a read-only check on the real data. These rules replace the earlier "rules from the live Penpot review" and the open table of Penpot changes. All rules are **agreed**. The user approved the agent's proposals on 2026-11-30 ("lgtm"), with the two changes recorded in rule 2. Where another Fretline doc disagrees with this section, this section wins.

### 0. What the real data shows (check run 2026-11-30)

The agent ran the demo sentence "First guitar for my 12-year-old. About $250 total. They want to play rock." on the archive. This was read-only. The confirmed list is `../data/reports/fretline-catalog-draft-v3/draft.json`.

- The electric-guitar subset has 430 listings, and 211 of them have a price. The agent sorted the 211 by hand into classes. After the user confirmed list v3 on 2026-11-30, 159 are complete solid-body guitars. The other 52 are parts, basses, lap steels, hollow or acoustic models, build-it-yourself kits, cases, pedals, strings, an amp and novelties. Before confirming, the agent's second pass corrected 16 rows: 7 guitars that include a cable (2 of them also an amp), 1 nylon-string classical guitar moved out, and 8 short names.
- With the amp and cable from rule 3, 14 complete guitars come in at $250 total or less. With the "Hand: right" default (rule 2), 12 remain (right-handed or ambidextrous). By Popularity, the top four are:
  - LyxPro 39" Telecaster (`B0C4CJND96`), $210.97 total;
  - IYV IP-350 (`B0CBSSQ6RC`), $240.78 total;
  - Monoprice Cali Classic (`B08XL4NHL3`), $220.97 total;
  - Donner DST-152R kit (`B09MK4X8YN`), $199.99 total, with its amp and cable included.
- The four guitars in the design are all over budget:
  - Squier Affinity, $400.97 total;
  - Squier Bullet HSS, $310.97 total;
  - Donner DTC-100 (`B09W9ZJBKC`), $259.98 total;
  - Epiphone Les Paul Special-II, $289.98 total.
- **Agreed 2026-11-30:** the real result drives the boards. The shortlist, Compare and cart boards need a redesign around the real shortlist, and that redesign comes before design sign-off. See "Penpot changes: outcome".

### 1. Budget is the total to start playing (agreed)

- The total is the guitar price plus the fixed amp and cable (rule 3), minus any of those the listing includes.
- The budget does not remove guitars. Eligibility comes from the hard needs (rule 2) and the catalog list (rule 3).
- The shortlist shows four guitars:
  - If four or more setups are within budget, it shows the top four by Popularity among them.
  - If fewer than four fit, the rest come from the setups least over the budget, in order of how much they are over. They sit under the heading "Closest over $250".
- Each card shows "Total to start playing: $X" and either "Within $250" or "Over by $Y". The heading says how many setups fit, for example "12 setups fit $250", or "No setup fits $250".
- "Within" means a total less than or equal to the budget. The budget is the buyer's number: "$250", "about $250", "$250 total" and "under 250" all set a $250 total budget. The tag reads "$250 total". A guitar with no known price is not eligible.
- With no budget, the cards show the total and no within or over line, and the order is Popularity only.

### 2. Needs and the sound line (agreed, changed by the user)

The user approved the rules on 2026-11-30 ("lgtm") with two changes: drop the "Matches your needs: X of N" count, and default to right-handed. The count was dropped because only sound is counted, so it could only ever read "0 of 0" or "1 of 1".

| Need | Kind | Listing field | Notes |
|---|---|---|---|
| Hand | Hard filter, default right | `Hand Orientation` | If the buyer does not say, the page adds a visible "Hand: right" tag they can change. Ambidextrous guitars pass either hand. A listing with no value is excluded and counted in the import report. 67 of the 430 have no value. |
| Extras: amp included, cable included | Hard filter | rule 3 includes list | Only when the buyer asks, for example "with an amp". |
| Brand | Hard filter | catalog brand, with title brand as the tiebreak for Squier and Fender | |
| Sound | Shown as a fact, not filtered or counted | `Guitar Pickup Configuration`, through the pickup table below | |
| Budget | Own line (rule 1) | | |
| Goal ("first guitar") | Tag only | | Chooses the quote topic (rule 4). |
| Body shape | Not in v1 | | Only 2 of the 430 listings state it. |

- Hard filters decide eligibility. A guitar either passes them or is not shown, except as a close match (rule 6).
- Every card shows a sound line from the pickup table, for example "Sound: single-coil pickups, often bright (Fretline guide)". If the buyer asked for a sound, the line starts with "✓ Bright", "Partly bright" or "Not listed".
- **The pickup table** is the only sound mapping the app uses:

| Pickup value in the listing | Class | "Bright" | "Warm" |
|---|---|---|---|
| S, S-S, S-S-S, 3 Single Coil, split single | single-coil | ✓ | no |
| H, H-H, humbucker wording | humbucker | no | ✓ |
| H-S, H-S-S, H-S-H, HSS wording, P-90 | mixed | partly | partly |
| Combination, Magnetic Combination, All, None, missing, anything else | not listed | not listed | not listed |

- The fact and the guide wording stay separate: "Pickups: single-coil (listing)" and "often sound bright (Fretline guide)".

### 3. Catalog list, included items, amp and cable (agreed)

- **Short names.** The catalog list also gives every complete guitar a short display name, such as "LyxPro 39\" Telecaster", using only words from its title (confirmed list v3, `../data/reports/fretline-catalog-draft-v3/`). Cards, Compare, "In short" and the cart use it. A guitar without a reviewed name falls back to a title rule.
- **Catalog list.** A reviewed file gives every priced listing in the electric-guitar subset one class:
  - complete guitar (including beginner kits and bundles, plus 3/4 and kids sizes);
  - part, bass, lap steel, hollow or acoustic, or build-it-yourself kit;
  - case or bag, pedal, amp, strings, cable, or novelty.

  Only complete guitars are eligible. Listings with no price are not eligible, so they need no class. The operator confirmed the 2026-11-30 draft classes and included-item flags without corrections. See the [catalog confirmation](help-me-choose-build-decisions.md#2-choose-the-penpot-changes).
- **Included items.** For every complete guitar, the same file records whether the listing includes an amp and whether it includes a cable. An item counts as included only when the title or features name it clearly, as in "includes … amplifier, instrument cable". Unclear wording such as "power cable" counts as not included, and the card says "The listing may include a cable. Check before buying." In the draft, 14 guitars include a cable, 7 include an amp, and 3 are unclear.
- **Amp and cable.** One fixed amp and one fixed cable are kept in a reviewed config: the Boss Katana Mini (`B0BK6Q2HDN`, $99.99) and the ChromaCast 10 ft cable (`B00F584WNI`, $10.99), at 2023 listing prices. The page says "Amp and cable picked by Fretline for this demo. 2023 prices." People pick them. Ratings, review counts and the ranker do not.
- The cart pop-up "What else you need to play" lists only what the guitar does not include.
- `links.jsonl` cannot supply any of this. It links only 185 of 7,668 listings, by "compatible with model X" wording.

### 4. Compare text, pros and cons, quotes (agreed)

**Pros and cons removed from v1 (user decision, 2026-11-30: "ok I thing remove pros and cons is fine").** A blind check on 100 new reviews found that keyword matching cannot support review counts. The keyword list was improved on 50 development reviews (`app/data/p1-review-v1`), then tested on 100 others (`app/data/p1-review-v2`). An agent that never saw the keyword list labelled the 100 reviews, and found 101 pros and cons. Keyword matching found 36 of them, and 3 of its 39 matches were not in the agent's labels. Most misses were wording the list could not predict, such as "constant going out tune", "buzzzzzes" and "arrived with a scratch". So a count like "Damage: 3 reviews" would usually be too low, and could make one guitar look safer than another for no real reason. Compare keeps one sourced quote per guitar. Two options were not taken: showing "at least N" counts, and having an AI tag every review, which would break the rule that the AI does not write pros and cons. The rest of rule 4 below is kept as the record of what was tried.

**Scope update.** The operator approved deferring automated pros and cons counts from P1 and P2. Show sourced review quotes and full reviews instead. The 50-review agreement check below applies only before automated counts are reintroduced. It did not pass and no count is shown in this build.

- **"In short"** fills a fixed template from the Compare rows. It is built locally, and no AI writes it. It uses the buyer's own budget number.
  - "Within ${budget}: {names}." Or "None of these fits ${budget}."
  - "Lowest total: {name} at ${total}."
  - "Has the sound you asked for: {names}." This line appears only when the buyer asked for a sound.

  Ties list every tied guitar, in shortlist order. Without a budget, the first two lines become "Lowest total: …". It never adds a sound, quality or value word that is not in the rows.
- **Pros and cons (agreed).** A reviewed keyword file lists entries. Each entry has a label, a side (pro or con) and its words, for example "Light (pro): light, lightweight" and "Damage on arrival (con): arrived damaged, cracked, broken".
  - Pro entries are counted in 4 to 5 star reviews. Con entries are counted in 1 to 3 star reviews.
  - The total is every written review of that listing: "mentioned in 7 of 222 written reviews".
  - Matching is case-insensitive on whole words. A review counts once per entry. A match is skipped when "not", "no", "never" or a word ending in "n't" comes up to three words before it.
  - Show at most three pros and three cons, each with at least two mentions, largest count first. Ties go alphabetically by label.
  - Each count links to `GET /api/products/{id}/reviews?mention={entry}`.
  - Before P2, a person labels 50 sampled reviews by hand. The keyword file must agree with those labels, because a recount with the same code cannot catch its own mistakes.
  - Changed 2026-11-30 by the user ("I think i will go with option 1"), because hand-labelling is too slow: an agent that never sees the keyword files labels 100 reviews (50 with 4 to 5 stars, 50 with 1 to 3 stars). The agent then compares those labels with the keyword matches. The user reads only the reviews where they disagree and decides each one. The keyword list was tuned on a separate 50 reviews (`app/data/p1-review-v1`), and the check uses new ones (`app/data/p1-review-v2`). Proposed bar for showing pros and cons: the list catches at least 8 of every 10 decided labels, and fewer than 2 of every 10 of its own labels are wrong. Labels with fewer than 3 examples are left out.
- **Quotes.** For each guitar, pick one sentence from a 4 to 5 star review. Try the buyer's "You said" words first, then the goal topic words ("beginner", "first guitar", "kid"). If neither matches, show no quote.
  - Words match case-insensitively as whole words. A number matches only as an age, such as "12-year-old", "12 year old" or "age 12". A bare "12" matched "12 fret" in the data check, so it is not enough. For the demo sentence no review of the four shortlisted guitars mentions an age, so only the "rock" quotes show.
  - Added 2026-11-30 after the P2 review: a quote sentence is 30 to 200 characters long. Filler words ("for", "my", "they", "want", "play" and similar) never appear under "You said". A music-style word such as "rock", "metal" or "blues" matches only when the same sentence also has a music word such as "play", "music", "sound", "song", "band" or "metal". Without that, "these things rock" and a "pock rock" effects device were shown as rock quotes.
  - When several sentences match, show the newest.
  - This is a local search over the guitar's prepared review sentences at request time.

### 5. Your own words (agreed)

- P2 uses a local word list and no AI. The list maps phrases to tags:
  - budget ("$250", "about $250", "under 250");
  - hand ("left-handed");
  - sound ("bright", "warm", "twangy" maps to bright, "heavy" maps to warm);
  - extras ("with an amp", "kit");
  - brand (catalog brand names);
  - goal ("first guitar", "beginner", "for my kid").
- Words the list does not know appear under "You said". They are used only to find quotes (rule 4). They never become a filter or count, and they are never dropped without being shown.
- The page address holds the tags. The "You said" words are stored in the sessions table, not in the address, so they stay out of browser history.
- Vague budget words with no number ("cheap", "affordable", "not too expensive") trigger one question with buttons: "Up to $150", "Up to $250", "Up to $400 total". The answer becomes a budget tag in the address.
- In P3, an optional language model may propose tags. FastAPI checks them against the same list and shows every tag added or removed. The model cannot remove a tag the buyer set.

### 6. Problem states (agreed)

- **No matches.** No guitar passes the hard filters. For each hard filter the buyer set, count the guitars that would pass with only that filter removed. Show up to three buttons with their counts, such as "Any hand: 5 guitars". A click removes that filter in view.
- **One match.** Exactly one guitar passes. Show it, then up to three "Close matches": guitars that fail exactly one hard filter, each labelled with the filter it fails. They are not counted as matches.
- **Vague words.** As in rule 5.
- **Not in the data.** The answer says "The listing and reviews don't say." It offers a button to the nearest fact, such as the pickups row, and adds no general knowledge beyond the pickup table wording.
- **Loading.** Keep the page and filters visible while results load.
- **Assistant offline.** The chat panel says it is offline, and every button keeps working.
- **Compare with fewer than two.** The Compare button is off and says "Pick at least 2 guitars".

### 7. Exact model search (agreed)

- A query that matches a brand and model in the catalog list shows those guitars first, in Popularity order, then nothing else.
- The cards show the total to start playing. A budget applies only if the buyer set one.

### 8. Chat actions (agreed)

- The assistant opens Compare for the buyer and asks before adding to the cart.
- Tools:
  - `propose_filter_change`;
  - `compare_products`, which opens Compare with the guitars named, as resolved against the result revision in the request (rule 11);
  - `get_product_evidence`;
  - `propose_add_to_cart`, which shows a "Yes, add it" button. Only the buyer's click calls the cart route.
- The reply to a compare request says "I opened Compare with these 3 guitars" and offers Undo, which returns to the previous page address.
- `get_product_relationship` (GraphRAG) is added in P3 only if the user decides GraphRAG is in (decision checklist, section 4).

### 9. Ratings stay out of ranking (agreed)

- `average_rating`, `rating_number`, star histograms, written-review counts, keyword counts and any other aggregate of the listing or the review archive never feed the ranker or eligibility. This follows the Amazon4U data rules in `../AGENTS.md`.
- **The one allowed signal is Popularity.** It is the count of training interactions per `parent_asin` in `../data/raw/benchmark/5core/last_out/Musical_Instruments.train.csv`, under the all-ratings condition, limited to the electric-guitar subset. Validation and test rows are never read. Ties go by `parent_asin` ascending. Among the 160 complete guitars, 25 share a count of 4, so the tiebreak matters.
- Because these counts are reviews and ratings, not sales, the label reads "Order: most reviewed among guitars that fit $250". The card review counts come from the review archive and can differ from these counts. The label says "most reviewed", not a number.
- **Ranker allowlist test.** The ranker reads exactly `parent_asin`, `popularity_count`, `eligible`, `setup_total` and the hard-filter columns. A test fails on any other column.

### 10. Media, phone and Saved (agreed)

- Listing photos are for the local class demo only. Changed 2026-12-01: all 159 guitars have local photos. The user also added an opt-in direct mode (`FRETLINE_PHOTOS=direct`), which loads archived photo URLs from Amazon's image CDN for the full archive, and stopped the full-archive download after about 9,800 photos. The default demo stays local only. P1 copies the photos of every eligible guitar into a local folder once, after approval for the download. The running app makes no request to Amazon. A guitar without a photo shows "No photo in the listing". Label: "Photo from the 2023 listing".
- No video in v1. The product page shows "No video for this guitar".
- Desktop only. Phone is future work. Changed 2026-12-01: the user's docked-assistant redesign also checks a 390 px phone width in its browser test, and the user kept it. Phone is still not a v1 goal.
- The Saved guitars board stays in Penpot. v1 hides the ♡ Save button.

### 11. Result revision and the cart (agreed)

- The result revision is a hash of the tags in the page address plus the catalog, rules and ranker versions. Any tab can work it out again from the address, so it is not stored.
- Chat requests send the revision. A chat turn saved under a different revision is shown as "from an earlier search". It is never answered again on its own.
- The cart is one row per guitar in a `cart_items` table, keyed by session ID and `parent_asin`. Each add or remove changes only its own row, so two tabs can both edit the cart and both changes survive.
- A session expires after 7 days without use.

### 12. Keep buyer and review data local by default (agreed)

- The chat board says answers use listings and reviews. That says where the evidence comes from. It does not give permission to send that evidence to a provider.
- Until a provider and data policy are explicitly approved, nothing goes to an external model or telemetry service. That covers shopper text, chat history, reviews, session or cart data, graph facts and catalog records. Use local search, excerpts and citations.
- If an external agent is approved later, send only the minimum approved fields, and only for a request the buyer started. Approve shopper text and review excerpts separately. Keep session identifiers and cart contents local.
- FastAPI enforces the allowed payload before the call. Do not ask the model to redact it.
- This policy does not allow sharing archived media or reviews outside the app.

**Stack.** React, FastAPI, SQLite and one optional agent (see Architecture). These rules do not approve implementation, provider calls or deployment.

## Penpot changes: outcome

**Status.** Updated 2026-11-30.

- **Done in the design:**
  - the budget-first layout (total to start playing on every card);
  - the match line instead of a 0 to 100 score;
  - the price alert and the welcome-back banner removed;
  - the chat opens Compare and asks before adding to the cart;
  - the seven problem states.
- **Done on 2026-11-30, after a saved Penpot version "Before real shortlist redesign (2026-11-30)":**
  - The shortlist boards (03, 03A, 03B, 03C) show the real shortlist:
    - LyxPro, IYV, Monoprice and Donner DST-152R, with listing photos and real prices and totals;
    - "12 setups fit $250" and the "Hand: right" tag;
    - the sound line, and the order label "Order: most reviewed among guitars that fit $250";
    - "rock" quotes from the reviews.
  - The six Compare and difference boards use the same guitars:
    - "In short" from the fixed template;
    - pros and cons with counts from a draft keyword list (removed from v1 later the same day, see rule 4);
    - one real quote per guitar.

    The counts are examples until the keyword file is reviewed (rule 4).
  - The four cart pop-ups, renamed to the new guitars. The Donner DST-152R pop-up says its kit already includes the amp and cable.
  - The chat examples, the assistant's "I opened Compare with these 3 guitars", "Not in the data" (no general sound claim), and "Compare with fewer than 2".
  - The product pages stay as layout examples. The user decided on 2026-11-30 that one product page per layout is enough: "no need why need a design same in component but differnce in product". So the new guitars' names, photos and "View product details" links open the existing Affinity and Bullet pages (05 and A6), as before. The built app shows each guitar's own page.
- **Still to do, before sign-off:**
  - The one-match board (03E) still uses a $300, "bright", Strat-style scenario. v1 drops body shape and does not filter on sound, so it needs a new real-data scenario.
  - Check the IYV and Donner DST-152R photos. Their listing photos are tall, so the frames were narrowed to fit.
  - Replace the video tour on the Affinity and Bullet product pages with "No video for this guitar".
- **Dropped:**
  - the "Is $250 your maximum?" prompt, because the design states "$250 total";
  - "Ready to compare these three", because the chat opens Compare (rule 8);
  - the restored and expired session screens. These stay as application tests, not boards.

## Architecture

**Status.** Agreed 2026-11-30. The user approved the agent's architecture advice with "ok, update direct to build plan". This replaces Redis and Docker Compose in the earlier plan. The stack is React, FastAPI, SQLite and one optional agent.

**Why.** The hard parts of this demo are the data and the rules, not serving requests. The catalog is small: our spot check found 430 solid-body guitar listings. The laptop had about 3.5 GB of free disk and 1.3 GB of free memory on 2026-11-15 (`kg-neo4j-viewer.md`), so every extra service costs space.

```
build step (offline):  archive ─DuckDB─► catalog.sqlite + import report
                       rule files ─────► versioned word list, pickup table, keyword file, amp and cable config
                       training data ──► score tables (Popularity; KG + GNN only if approved)

demo (one process):    React ─► FastAPI ─► rules module ─► SQLite
                                   └─► optional LLM (fake by default; its tools call the rules module)
```

1. **Do the hard work once, before the demo.** A repeatable build script (DuckDB, then SQLite) works out for every guitar:
   - its pickup class and sound mapping (rule 2);
   - what its listing includes, and its total to start playing (rules 1 and 3);
   - candidate review quotes (rule 4). Automated pros and cons counts are deferred;
   - its Popularity score.

   At request time the app only filters and sorts prepared rows. The build also writes an import report with missing prices, conflicts, parts, and unresolved types.
2. **One rules module with no web code.** Budget, the sound line, "In short", one-click fixes, and close matches are plain Python functions over typed data. FastAPI reads the rows from SQLite and passes them in, so the rules module does no I/O. They read the versioned rule files and stamp `rulesVersion` on each result. FastAPI routes and the agent's tools both call this module and nothing else. So the assistant can do only what a button can do. Every rule in "Rules for v1" gets a unit test here.
3. **SQLite instead of Redis, one process, no Docker.**
   - Filters and the compare selection live in the page address, so back, reload and a bookmark show the same view.
   - The cart and chat history live in a `sessions` table in a separate app-state SQLite file. The catalog file stays read-only.
   - FastAPI serves the built React files, and one command (`make demo`) starts the whole demo.
4. **Models are score tables, not code in the app.** Popularity is one precomputed score per guitar from the training file named in rule 9. If KG + GNN passes the conditions in the decision checklist, it becomes a second table computed offline for the demo shopper. The app never loads PyTorch or a checkpoint. The ranker reads only allowlisted columns (rule 9).
5. **AI last, behind a switch.** P2 runs with no language model. P3 adds a provider interface with a fake provider for tests, off by default. GraphRAG stays out of v1 unless P4 shows it adds a fact the catalog cannot.
6. **Where code lives and what it needs.** Code and tests go in an Amazon4U worktree made with `scripts/new_worktree.sh`. FastAPI, Uvicorn and the Node packages for React, Vite, TypeScript and shadcn/ui are new dependencies, and each needs the user's approval. Check free disk before installing, because `node_modules` and the photos both need space.
7. **One complete path first.** Build the demo sentence end to end on the real data (shortlist, Compare, cart) before widening to other searches and states.

### Multi-stage recommendation

**Status.** Agreed 2026-11-30 ("both", when asked whether the app and the research should follow the multi-stage structure). Implemented in the rules module as four named functions that `shortlist()` calls in order. Behaviour did not change: the demo sentence still gives 12 setups within $250 and the same top four.

```mermaid
flowchart LR
    Catalog[(159 complete guitars)] --> Retrieve["1 retrieve: priced, known hand"]
    Retrieve --> Filter["2 filter_candidates: hard filters; one-miss guitars kept as close matches"]
    Filter --> Rank["3 rank: Popularity, ties by parent_asin"]
    Rank --> Rerank["4 rerank: within budget first, then least over; show 4"]
    Rerank --> Shortlist[Shortlist]
```

| Stage | Function | What it does in v1 | Can be swapped for |
|---|---|---|---|
| 1. Retrieval | `retrieve` | Keeps guitars from the confirmed catalog list with a known price and hand. | A model that proposes candidates, if the catalog grows. |
| 2. Filtering | `filter_candidates` | Applies the hard filters (rule 2). Guitars that miss exactly one become close matches (rule 6). | Nothing. Hard rules stay rules. |
| 3. Ranking | `rank` | Orders by the precomputed Popularity score (rule 9). | A KG + GNN score table, under the decision checklist's conditions. Only this stage changes. |
| 4. Re-ranking | `rerank` | Puts setups within budget first, fills from the least over budget, and the page shows four (rule 1). | Further business rules, such as variety. |

With 159 guitars, retrieval does not save time. The split makes each stage testable on its own (`test_each_stage_does_one_job`), and it gives a second ranker one place to plug in. The research counterpart, KG-only retrieval followed by KG + GNN ranking, is a separate proposal in `two-stage-kg-gnn-plan.md`, and it needs its own approval.

**What changes in the checks.** Ranking is now cheap and repeatable. So the restore check becomes "the same address and catalog version give the same shortlist, with no LLM call". It no longer counts ranker calls. Restore still never calls the LLM.

## Define the data before writing the screens

- **Product.** Store `parent_asin`, display name, verified item type, archived price in integer cents and currency when known, and a source identifier. Preserve unknown, conflicting, and absent values. Keep the original catalog record unchanged.
- **Spec and evidence.** Store the normalized value, original value, source pointer, and evidence status. Distinguish a catalog claim, a buyer quote, and a graph relationship. A broad relationship cannot establish exact-model fit.
- **Review.** Store a stable local review ID, listing ID, star rating, review text, and date when available. Link cites to the local review. Keep listing-level aggregate ratings separate from the written-review histogram. Do not expose raw reviewer IDs.
- **Page address.** Holds the tags (filters) and the two to four comparison IDs. It is the one authoritative filter state for the site and the agent. The result revision is computed from it (rule 11) and is not stored. Resolve 'the first two' against the revision the request sends. If it differs from the current one, ask before comparing.
- **Shopping session.** A `sessions` row (session ID, created and last-used times, the "You said" words) plus `cart_items` rows (session ID, `parent_asin`, quantity) and chat turns (session ID, result revision, text, evidence references). Nothing else is stored per shopper.
- **Filter request.** Separate must-have constraints from preferences. Make every applied filter visible and editable. 'Unknown' is not a match for a must-have constraint. Let the shopper opt out of the filter rather than relaxing it silently. Keep the buyer's unmatched words ("You said") with the request.
- **Catalog list and setup items.** Store the class of every priced listing (rule 3), and for each complete guitar whether its listing includes an amp or cable, with the wording that shows it and who confirmed it. Store the fixed amp and cable with their ID, archived price and source.
- **Rule files.** The word list, pickup table, keyword file and amp and cable config are versioned, reviewed files (rules 2 to 5). Their combined version is the rules version in the result revision.

## Set the application boundaries

| Boundary | Proposed interface | Rule |
|---|---|---|
| Catalog import | DuckDB reads Parquet and the review archive, then writes a versioned SQLite file. | The running app opens the catalog read-only. Keep the demo cart and session state separate from the catalog. |
| Search and ranking | `POST /api/search` accepts structured filters and returns a result revision, ordered product IDs with setup totals and sound lines, close matches, fix counts for an empty result, and evidence references. | SQL enforces eligibility. A Python ranker orders eligible items. The ranker reads only allowlisted inputs (rule 9). The UI and chat cannot bypass either step. |
| Product and evidence | `GET /api/products/{id}` and `GET /api/products/{id}/reviews` (with `stars` and `mention` filters) serve the detail page, star filters and pros and cons links. `POST /api/compare` accepts selected IDs and returns the rows, pros and cons, the quote, the setup total and "In short". | Return explicit missing values. An evidence link resolves to a spec or a local review, not a model-generated URL. |
| Session and cart | Filters and the compare selection live in the page address. FastAPI keeps the cart and chat history in an expiring `sessions` table in a separate app-state SQLite file. | SQLite remains the catalog source. Only the shopper changes the demo cart. A cart action has no payment, order, or inventory effect. |
| Own words and language layer | `POST /api/interpret` turns the text into tags with the local word list in P2 and may add model-proposed tags in P3. `POST /api/chat` uses the current session and the same shopping operations as the page. | Validate tool inputs on the server. Bind product positions to the result revision and ignore stale writes. The first version can use normal requests without streaming. |

## Search and indexing for the first demo

**Proposed decision.** Use regular SQLite indexes. Do not generate text embeddings or add a vector index, vector database, or separate search service for the first demo. The app needs to find known products and enforce explicit requirements before it needs to find similar wording.

- **Exact product search.** Start with normalized brand and model names. Check representative exact-name queries before considering SQLite full-text search. Add full-text search only if basic search misses useful matches.
- **Filters and lookups.** Index product IDs, the columns used in frequent catalog filters, and the product ID on reviews. Check the actual query plans before adding more indexes. SQL still enforces hard requirements. Compare uses product IDs, not similarity search.
- **Subjective preferences.** Treat terms such as 'bright and twangy' as preferences unless a reviewed mapping supports them. Similar wording is not evidence of how a guitar sounds or whether two products fit together.
- **Recommendation embeddings.** LightGCN already uses learned user and item embeddings for scoring. If approved for the app later, it can score the filtered candidates with those embeddings without a text embedding pipeline or vector search index.
- **Revisit text embeddings when needed.** If useful questions consistently miss relevant evidence, compare keyword or full-text search against embedding search on the same shopper questions. For example, check which finds relevant review excerpts about tuning stability. Reconsider only if embedding search consistently finds better evidence without weakening hard filters or source traceability.

## Restore shopping results

**Decision.** Agreed 2026-11-30 (see Architecture). No Redis, Celery, NGINX or Docker Compose.

- **Restore on return.** The page address holds the filters and compare selection. Opening it runs the same cheap search on the same catalog version and gets the same shortlist. The `sessions` table holds the cart and chat messages with evidence references, keyed by an opaque session ID in a cookie. Going back, reloading, and reopening chat never call the LLM.
- **Refresh deliberately.** Record the catalog, ranker, and rules versions with each result. If a saved chat turn refers to an older version, mark it as stale. Do not answer it again by itself. Call the LLM only for a new message or an explicit retry, not when the drawer opens or the page restores.
- **Keep sessions private.** Scope the cart and chat history to the current session. Do not share cached chat answers across shoppers. Expire old sessions, and show a clear fresh start when a session no longer exists.
- **Handle a missing session.** Say that the previous cart and chat could not be restored. Filters and Compare still come back from the address.

## Retrieve evidence before answering

Use the existing catalog, review archive, and v3 graph. Keep retrieval separate from recommendation ranking. RAG means that the assistant looks up evidence before it answers. GraphRAG uses a graph relationship as that evidence. Neither needs to change what qualifies for the shortlist or how the recommender orders it.

| Shopper question | Evidence to retrieve |
|---|---|
| 'How much did this guitar cost?' | Read the archived price and source from SQLite. Use normal SQL filters for budget searches. |
| 'Do buyers say this Telecaster stays in tune?' | Search reviews for that listing by keyword first. Return relevant excerpts with local review IDs. Do not turn a few matching reviews into a claim about most buyers. |
| 'How are these two products related?' | Look up a short path in the existing `../data/processed/kg-v3-graph-mi-v8/graph-facts.parquet`. Return the path, relation types, and source references. |
| 'Do these strings fit this exact Telecaster?' | Require exact-model evidence from a credible listing or source. An instrument-family link or an unverified accessory edge alone does not prove fit. Say that fit cannot be verified if the evidence is missing. |

- Give the agent one read-only graph tool, `get_product_relationship`. Accept validated catalog product IDs and use fixed lookups for a small allowlist of relationship types. Return a bounded path with sources, or an explicit unknown. Do not expose arbitrary graph queries to the model.
- Start with the existing Parquet facts. Neo4j is optional if interactive path browsing becomes useful. No new graph build, graph server, text embeddings, or vector index is required for these lookups.
- Use the [v3 graph audit](kg-v3-graph-build.md) to choose cases and review provenance. Accessory links are sparse, concentrated around microphones, and sometimes wrong. Before featuring GraphRAG, compare it with a catalog-only answer on the same guitar questions. Require at least one useful, sourced relationship the catalog-only lookup cannot establish. If none passes, keep catalog and review RAG and report the graph coverage limit.

## Build and verify in order

**Build status (2026-11-30).** P1 and P2 are built in `../app/` and merged into master (merge commit `3cb4eb8`). The store runs on `app/data/fretline-p1-v5.sqlite`, built from the confirmed catalog list v3. `make test` passes 42 Python and 7 browser tests. Differences from this plan:

- **Photos** are supplied locally in the application worktree for all 144 guitars available in the demo catalog (`fretline-p1-v6.sqlite`). There is one archived listing photo per guitar; the local app makes no Amazon image requests.
- **Pros and cons** are removed from v1. Keyword matching missed about two-thirds of them in a blind check on 100 reviews (rule 4).
- **The assistant** stays off in the default store. The local P3 increment is available in the application worktree.
- **shadcn/ui** is installed but not used. The storefront uses plain CSS that follows the Penpot design.
- **The shortlist** runs as four named stages ("Multi-stage recommendation").

P3 has started in the application worktree. P4 has not started.

### P0. Review the design and define the demo

- [x] Redesign the shortlist, Compare, "In short" and cart boards around the real shortlist, and make the other Penpot edits in "Penpot changes: outcome". Then walk the actual Penpot `v3.1 · Current design` on desktop. Phone is future work. Check entry, needs, shortlist, compare, product reviews, cart confirmation, the side panel, and the seven problem states. Done 2026-11-30. Three small items stay open in "Penpot changes: outcome".
- [ ] Record the design sign-off with its date in the decision checklist, first-release scope, and approved data and media. Resolve differences between earlier notes and the reviewed design. Not recorded as a separate statement. The user built P1 and P2 and reported it on 2026-11-30 ("I already finish P1 and P2").
- [x] Save a small set of scenarios before implementation. Include the demo sentence "First guitar for my 12-year-old. About $250 total. They want to play rock.", exact model search, no matches, a vague word, a missing price, a misfiled part, and a compatibility request.
- [x] Evidence. Record the reviewed board names, the agreed scope, and the scenario list. No code starts here.

### P1. Prepare the catalog and review data

- [x] Use DuckDB to build a new app-only SQLite file from the approved archived metadata and review extract, with the precomputed per-guitar columns and the Popularity score table from the Architecture section. Record the source revisions and the rule version. Build repeatably without editing research data or overwriting an existing artifact.
- [x] Normalize prices and the initial spec fields. Confirm complete guitar versus part for the demo set. Exclude or flag ambiguous inventory rather than guessing from broad title matches such as 'neck'.
- [x] Connect each display fact to its source. Render archived prices and variant warnings. Keep reviews as quotes and original text for v1. Do not copy sample counts or add generated review summaries. Automated pros and cons counts are deferred. Do not copy the example counts from Penpot.
- [x] Write and review the pickup table, the word list for own words, and the amp and cable config. Review the keyword file only when automated counts return. Confirm what each demo guitar's listing includes. After approval for the download, copy the photos of every eligible guitar into a local folder (rule 10).
- [x] Write the confirmed catalog list and included items (rule 3), starting from the agent's draft of 2026-11-30. Rerun the demo sentence on it and check that the result matches rule 0, or record the difference.
- [x] Build the Popularity table from the training file named in rule 9, and test the ranker allowlist.
- [x] Evidence. Save an import report with counts for missing prices, conflicts, parts, and unresolved types. Recheck the two Fender necks and the $299.99 Ibanez example. Verify that review evidence opens the correct listing's review.

### P2. Build the store without agent calls

- [x] Use React, TypeScript, Vite, and shadcn/ui as the proposed frontend. Use FastAPI with validated request types and SQLite as the proposed backend. Keep import and serving separate. Build the demo sentence end to end first, then widen.
- [x] Write the rules module as plain functions with unit tests for every rule in "Rules for v1", before wiring any route.
- [x] Add backend operations for search, product details, reviews, compare, evidence, and the demo cart. Search validates filters, selects eligible products, then calls an approved ranker or labeled fallback. A precomputed top-20 list is not a substitute for scoring the eligible set. Check representative exact-name searches and use SQLite `EXPLAIN QUERY PLAN` to inspect the common filter and review lookups.
- [x] Put the filters and compare selection in the page address and the cart in the `sessions` table. Serve the built React files from FastAPI, and start everything with `make demo`. Verify that the same address gives the same shortlist after navigation and reload. Simulate an expired session. Confirm the app explains the missing cart and still supports browsing, search, and comparison.
- [x] Add the desktop flow with the local word list, the setup total, sound lines, "In short", sourced quotes, and the problem states. Keep editable search filters on the page. Compare only selected products. Keep missing specs visible as 'Not listed'. Show review stars separately from listing ratings. Let the shopper add items to the cart and change quantities.
- [x] Evidence. Capture browser runs with chat disabled. Cover the demo sentence, exact model search, the setup total, no results with fixes, one match with close matches, a vague word, hidden parts, missing facts, compare selection, review filtering, and the cart pop-up. Record search and compare response times on the demo machine before adding chat. Set a response-time target before judging it.

**P1 and P2 worktree result, 2026-11-30.** The prepared catalog and core store run in `Amazon4U/.worktrees/fretline-app/Amazon4U/app/`. The P1 catalog reproduces 12 setups within $250 and the agreed top four. The P2 loopback flow passed 25 Python tests and four Playwright tests. The browser checks cover comparison, sourced reviews, cart restore, search, no-match fixes, and labeled close matches. No external browser requests occurred in the main flow. Local photo support is tested, but the demo still uses placeholders until photo downloads are approved. Automated pros and cons are deferred. This is implementation evidence, not final demo acceptance.

**P1 and P2 review fixes, 2026-11-30.** The prepared `fretline-p1-v2.sqlite` and `fretline-p1-v2-report.json` live under `app/data/` in the worktree. The report records archive coverage, known Squier and Fender brand conflicts, unresolved catalog classifications, and the USD demo convention. Search context IDs bind private words to the original session and address. Cart quantity changes are atomic, and activity renews the session cookie. The UI binds reviews to the current listing and filter and explains conflicting listing brand values. `make test` starts a temporary loopback server and runs the full suite. The final run passed 36 Python tests and seven Playwright tests without skips. The demo retained the agreed shortlist. No new photos or P3 work were added.

### P3. Add the language layer

**Review and fixes (2026-12-01).** An independent review found no breach of the assistant rules: it does not rank, does not change the cart without a click, does not invent facts, and refuses stale shortlists. Fixed after the review:
- Naming a guitar by any word only it has ("the LyxPro").
- "A first guitar" read as a goal, not a position.
- Wishes such as "I want a left-handed one".
- Positions beyond the page ("fifth").
- Chat on archive listing pages.
- "Compare my selected guitars" outside the shortlist.
- Positions counted only over the numbered within-budget cards.
- The compare reply reads "I opened Compare with these N guitars".
- Archive search uses at most 8 words.

**Labels changed in the redesign.** The user's storefront redesign renamed some labels, and the app uses the new wording: "Setup total" (was "Total to start playing"), "Ranked by review count in the training data" (was "Order: most reviewed…"), and "No photo". The amp and cable note now reads "Setup totals add a demo amp or cable if the listing doesn't confirm one is included."

**Known behaviour.** An assistant evidence answer quotes the newest review that mentions the topic, whatever its stars. A beginner question can quote a 2-star review. Shortlist cards quote only 4 to 5 star reviews.

**Local first increment.** The operator approved starting P3 with catalog facts and reviews. `make demo-assistant` enables a fixed-pattern local adapter in the worktree. The default `make demo` stays offline. The local adapter links listing and review evidence, proposes filter and cart changes, opens Compare with Undo, and restores saved turns from SQLite without rerunning them. This is not a live-model implementation. GraphRAG, external providers, and outbound data remain separate decisions.

**Private ChatGPT mode and docked assistant (approved by the user, 2026-12-01).** The user built this in `fretline-app`, asked for a review, chose to keep the new design, and approved the merge. This is the separate external-LLM approval that `AGENTS.md` asks for, limited to the scope below.

- **Who and how.** `make demo-chatgpt` is for the operator alone, playing the buyer. They sign in with their own ChatGPT plan through OpenAI's "Sign in with ChatGPT" plan usage. No API key is needed. The terminal asks for consent on every run. The access token stays in memory. Only a registration ID and the OpenAI account ID are saved, in `app/data/.chatgpt-operator/`, which git ignores.
- **What is sent.** Only the current message, and only when the local assistant cannot classify it. The request sets `store: false`. The model returns a label (intent and topic) and never an answer, product, position or action. Prices, evidence and cart actions still come from local data. Other browsers, and any failure or expiry, fall back to the local assistant, and the turn says so.
- **Design.** The assistant is a sidebar beside the store, opened from "Ask the assistant" in the top bar. It answers price, spec and review-count questions about any open archived listing. The top bar puts its links on their own row below 100rem so that the assistant and account buttons fit.
- **Limits.** Tests use fake OpenAI replies only. No live sign-in has been tested, and eligibility for a given account is unknown until the operator tries it. A malformed OpenAI key list now fails sign-in at once instead of hanging (fixed in review).

- [ ] Optionally let a language model propose tags for the needs text box. FastAPI checks each tag against the word list and shows every added or removed tag. The model cannot remove a tag the buyer set (rule 5). Not done: the needs box uses the local word list only.
- [x] Add one optional chat panel. Use the typed tools in rule 8 with Pydantic AI if the chosen provider supports them. `propose_filter_change` returns a patch for the existing filters. `compare_products` opens Compare with validated product IDs and offers Undo. `get_product_evidence` returns a source or an explicit unknown. `propose_add_to_cart` shows a button and never adds by itself. Done with the local adapter (`shop_assistant.py`) behind an `AssistantProvider` interface. No provider is connected.
- [x] Wire `get_product_evidence` to listing facts and review excerpts. If the user decides GraphRAG is in (decision checklist, section 4), add the bounded `get_product_relationship` lookup against the existing graph for comparison with the catalog-only baseline. Test a supported path, a redundant brand match, and the unverified string-fit example. Done for listing facts and review sentences. GraphRAG is not in.
- [x] Keep FastAPI in charge of validation and tool permissions. The model cannot run arbitrary SQL, choose ranking order, change the cart without the buyer's click, or access other sessions. Treat listing and review text as data, not instructions. Return product cards and evidence links from backend records, not links invented by the model.
- [ ] Bound tool calls and request time. If the model times out, preserve the page state and leave the normal controls usable. Keep secrets on the server. Record tool outcomes and failure categories without retaining raw shopper text by default. Waits for a real provider. The local adapter makes no network calls.
- [ ] Evidence. Test contracts without live model calls. With approval, replay real-model conversations for budget changes, stale lists, ambiguous requests, missing specs, review text that tries to steer the agent, and provider failure. A request to compare must never change the cart. An answer not in the data must say so (rule 6). Using call counters, search and send a chat message, then open a guitar, go back, reload, and reopen chat. The shortlist and comparison must come back from the address, and the conversation from the session, with zero additional LLM calls. Verify separately that a filter change reranks and a new message calls the LLM. Contract tests without live calls are done (71 Python and 15 browser tests). Live-model replays wait for provider approval.

### P4. Decide whether chat improves shopping

- [ ] Use equivalent tasks with and without chat. Vary the order across participants. Record completion, time to a defensible choice, and corrections. Include a text query where chat might help and an exact model query where it might not.
- [ ] Check factual requirements separately. No strict-budget violations, unverified compatibility promises, unsupported product claims, or wrong-item comparisons in the agreed verification set. Fix those failures before interpreting faster completion as a win.
- [ ] Keep the useful button flow if chat does not help. Include a graph-backed example in the demo only if the catalog comparison shows that it adds checkable evidence. Consider personalization only after a separate app ranking comparison is approved.
- [ ] Evidence. Deliver browser receipts, the scenario results, known limitations, and a recommendation to keep, narrow, or defer chat. Do not treat this as deployment approval.

## Test each change before moving on

Run the smallest test that can catch the failure. Add broader checks when a change crosses a boundary or affects a buyer's workflow. Do not wait until the end of the build to run these checks.

| After you change | Run | Verify |
|---|---|---|
| A business rule | A focused unit test. For a bug fix, reproduce the failure before editing and rerun the same test afterward. | Setup totals of $249.99 and $250.00 are within $250, and $250.01 is over by $0.01. An unknown price is excluded. An included cable is not counted twice (Donner $259.98). "Bright" counts HSS as partly, not as a match. The ranker's inputs match the allowlist. A recount with the keyword file matches the shown pros and cons. |
| A connection between components | An integration test with the real dependency where it matters. Use SQLite for catalog queries and for the `sessions` table, including two tabs writing at once. | A FastAPI search returns the exact expected guitar IDs and excludes replacement parts. A delayed chat turn does not overwrite a newer cart edit. |
| A buyer-facing feature | A Playwright test through the running UI. | Select two guitars, compare those exact items, open one, then go back and reload. The same view comes back with zero additional LLM calls. The order label, "No video for this guitar" and the photo label appear, and no request leaves for Amazon. |
| A complete build phase | The affected regression tests and a relevant failure-path check. | If the session has expired, explain that the cart and chat could not be restored and keep browsing and comparison usable. If the ranker falls back, show the actual ordering. |

Use a fake LLM provider for repeatable checks of tool calls, delayed replies, unsupported claims, and outbound payloads. Verify that local mode sends no external model requests. After provider and data approval, run a separate set of live-model scenarios to check whether the model understands requests and cites the right evidence. Passing fake-provider tests does not prove live-model quality.

Record the command or browser scenario, expected behavior, and result at each phase. Fix a failed required check before advancing. If a required feature only works through a fallback, report it as incomplete unless the operator approves a scope change.

## Why this order

- *Designing Machine Learning Systems* informs P1 and P2. Fix the input data and establish a baseline before comparing ranking models.
- *Scholar Inbox* informs onboarding and system layout. Ask the shopper what they want. Keep data preparation separate from the page and ranker.
- *Building AI Agents with LLMs, RAG, and Knowledge Graphs* informs P3. Give one language model a small set of tools, and let the application own execution.
- The *GraphRAG* survey informs the evidence rule. Follow graph links for relationship questions only when the links establish a useful fact.
- *AI Engineering* informs P4. Judge the shopping task, not how fluent chat sounds or how well a model ranks the next purchase offline.

## Stopping point

This plan does not include new training, held-out tests, public deployment, real checkout, Redis, Docker, a vector database, or a required Neo4j service. The next decision is P0 sign-off. Implementation, new dependencies, and paid provider tests remain subject to Amazon4U's approval rules.
