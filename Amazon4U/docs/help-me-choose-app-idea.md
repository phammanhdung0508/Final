# Idea: "Help me choose" shopping app with reasons you can check

> **Document status: design log.** Labelled a proposal on 2026-11-22. P1 and P2 were built in `../app/` on 2026-11-30. See the [docs index](README.md).

Status: **proposal, not started (2026-11-22).** The user agreed on the direction in
discussion and asked for it to be written down before any design or code: "go ahead with
step 1". The user approved the LLM text box, web first and the first product types on
2026-11-22 (see Decisions so far). Nothing here approves code, new packages, an LLM
provider or API key, new data downloads, hosting or deployment. Deployment stays `NOT_AUTHORIZED`. Each open item below needs its own approval.

## Why this app

The project is graded as an **application**, not only as research. The user: "my project
is inclined more about application, not research. So i think i should help or cover
shopper pain point." The audience is the people grading the project.

The pain point comes from the user's own story. They wanted a laptop for work and for
learning AI, already knew the specs they needed and their budget, and still had to
research models and brands by hand, which took a long time. The question: can an app cut
research time but still give enough information to decide?

## Decisions so far

| Decision | Status | Source |
|---|---|---|
| Build an application that solves a shopper pain point, for the graders | agreed by the user | quote above |
| Pain point: research before buying takes too long | agreed by the user | the laptop story |
| Use Musical_Instruments, not a new laptop / Electronics app (option B) | agreed by the user | "B. The laptop is just my story." |
| Position against Amazon "Help Me Decide": works before browsing, every reason is a checkable fact | agreed by the user; framing superseded 2026-11-25 (see next row) | "Yes, it promise." |
| Help me choose is a feature inside a shopping website, not a separate app. The flow ends with "Add to cart". Pitch: needs to a short list, checkable reasons, no paid placement | agreed by the user 2026-11-25 | "Let assume we have shopping website. and \"Help me choose\" is another feature to it", then "ok, do so please" |
| Web first, also usable on phones; no separate mobile app yet | agreed by the user 2026-11-22 | "web first is ok" |
| Option 2: buttons plus an LLM text box. The LLM only turns the shopper's words into filters and phrases reasons from KG facts | agreed by the user 2026-11-22 | "I will go with Option 2" |
| First product types: electric guitars, guitar strings, headphones | agreed by the user 2026-11-22 | "ok to start with electric guitars, strings and headphones" |
| No "Behind the scenes" research screen (agent proposal, model lists and result charts for graders) | rejected by the user 2026-11-25 | "we dont need this. this sever no purpose" |
| Chat agent in a side panel, replacing the single LLM call (agent proposal 2026-11-25) | agreed by the user 2026-11-25 | "chat agent. yes" |
| Review pros and cons on the Compare screen | agreed by the user 2026-11-25; download (1.56 GB, streamed) approved 2026-11-26 and done | "Review pros and cons: yes" |
| Model jobs: LightGCN "Best match", New KG + GNN "More like what I own", Popularity for new shoppers, KG for reasons | agent recommendation, not confirmed | see Model jobs |
| A settings file maps jobs to models; the user switches a model only after a proper test | agent recommendation, not confirmed | see Model jobs |
| Draw the 4 screens in Figma | agreed by the user 2026-11-25 | the user answered the two layout questions to start drawing |

Why not laptops: the Electronics data has 32,945 laptops, but only 31% have a price, the
data ends in 2023, and the trained models cover Musical_Instruments only. Option B reuses
the trained models, the extended KG and the Neo4j viewer.

## How it differs from Amazon's decision helper

Amazon launched "Help Me Decide" in October 2025. After a shopper views several similar
items, it picks one product, with an AI-written reason and an upgrade and a budget option.
It uses browsing, search and purchase history. This shows the pain point is real.

| | Amazon "Help Me Decide" | This app |
|---|---|---|
| When it works | After browsing several similar items | From the start: the shopper states needs |
| Where the reason comes from | AI-written text | Facts in the knowledge graph, each one checkable |
| What the shopper gets | One pick, plus upgrade and budget options | A shortlist of 3 to 5, a comparison and a "familiar ↔ explore" switch |

Pitch: "Like Amazon's Help Me Decide, but it works before you browse, and every reason it
gives is a real fact you can verify."

Sources: [Amazon announcement](https://www.aboutamazon.com/news/retail/amazon-things-to-buy-help-me-decide-gen-ai),
[TechCrunch](https://techcrunch.com/2025/10/23/amazons-new-ai-shopping-tool-tells-you-why-you-should-buy-a-recommended-product/),
[TechRadar](https://www.techradar.com/ai-platforms-assistants/amazons-new-help-me-decide-button-picks-what-you-were-going-to-buy-anyway-just-faster).

## Shopper story

Minh bought a Fender guitar tuner and wants a beginner electric guitar under $300 with a
bright sound. He opens the app, taps "Electric guitar", "Beginner", "Under $300" and
"Bright sound", and gets 5 guitars instead of 430. Each card shows reasons such as
"single-coil pickups: matches 'bright'" and "same brand as your tuner". He compares 3 of
them side by side, taps a reason to see where it comes from, and picks one in a few
minutes.

## Screens

1. **Start.** Pick a product type, then need buttons (budget, level, sound or use), plus
   a "describe it in your own words" box. The LLM fills in the buttons from the text, and
   the shopper can see and change them.

   A chat panel sits beside every screen. What the chat finds also shows up in the normal
   screens.
2. **Shortlist.** 3 to 5 cards. Each shows price or "price unknown", key specs and 2 or 3
   checkable reasons. A "familiar ↔ explore" switch on top.
3. **Compare.** Side-by-side spec table; rows that match the shopper's needs are
   highlighted. Below it, "What buyers say": pros and cons summarized from review text,
   each one linked to the reviews it came from.
4. **Why this?** Tap a reason to see the graph path behind it, such as
   Guitar → pickups → single-coil, or Guitar → brand → Fender ← Tuner (bought).

## How it works

1. **Filter** the catalog by product type and the stated needs (price, specs).
2. **Rank** what is left. For a shopper the models know, use a saved model (New KG + GNN
   or LightGCN, to be chosen). For an unknown shopper, fall back to a non-personal order
   and say so on screen.
3. **Explain** each item with facts: KG links to the shopper's purchases, and spec
   matches to the stated needs.
4. **Familiar ↔ explore** reorders the list toward or away from product types the shopper
   already bought. RQ1 in [`final-test-results.md`](final-test-results.md) shows models
   differ a lot here (KG-only 86.7%, LightGCN 24.3%, real next purchases 19.3%).

Rules:

- The models rank. Neo4j and the LLM never rank.
- The app layer reads product details (price, specs) for filtering and display only. This
  does not change the research KG, the model inputs or any frozen result.
- For LightGCN, a "same brand" link is labelled as a link found afterwards, because
  LightGCN never saw brands.

## Platform (agreed)

Web first, laid out so it also works on a phone. Graders can open a link or watch a laptop
demo, comparison tables need width, and a Python backend (FastAPI) fits the existing
models. Movie4U's Expo mobile app is a separate project and is not reused without
approval.

## AI rules (agreed)

| The LLM may | The LLM must not |
|---|---|
| Turn "beginner electric guitar, bright sound, under $300" into filters the shopper can see and edit | Invent facts or reasons |
| Write a reason sentence from KG facts, with each fact linked | Rank products |
| Later, answer "why not the Yamaha?" from the comparison data | Hide which text came from the LLM |

The user chose option 2 (buttons plus the LLM text box) on 2026-11-22: "I will go with
Option 2 and it is what we intentional previous discuss." On 2026-11-25 the user upgraded
it to a chat agent ("chat agent. yes"). This replaces the earlier note that one LLM call
is enough and no agent is needed.

The agent talks; the system does the work. It gets every fact through tools:

| Tool | Answered by |
|---|---|
| `find_products(needs)` | Price and spec filters on the product data |
| `rank(shopper, mode)` | The model assigned to the job (see Model jobs) |
| `explain(product)` | KG facts and the Neo4j path |
| `compare(products)` | The spec table and review pros and cons |

The rules in the table above apply to the agent too: it never ranks, never invents facts,
and every reason links to a fact.

Build order (agent recommendation): build the screens and buttons first, then the agent
last. The screens keep working without a network connection or an API key, so a failed
LLM call never breaks the demo. Which LLM provider to use, and its API key and cost, is
still open.

## Model jobs (agent recommendation, not confirmed)

Test results show LightGCN beats or ties every KG model for every shopper group, so the
app does not pick a model per case. Each model gets a fixed job instead:

| Job (what the shopper sees) | Model | Test evidence |
|---|---|---|
| "Best match" | LightGCN | NDCG@10 2.52, the best |
| "More like what I own" | New KG + GNN | ties LightGCN (2.43); 31.6% same type and 30.9% same brand for loyal shoppers |
| "Popular with other shoppers" | Popularity | new shoppers the models do not know |
| Reasons and "Why this?" | KG | KG-only ranks poorly (0.50), so it explains and does not rank |

The screens show job names, never model names. A settings file maps each job to a model.
If a model improves, compute its lists and change one line. The user decides a switch,
and only after a proper test like the final test; the app never switches on its own.

## Report point: GEO

Generative Engine Optimization (GEO) is sellers writing text so AI answer engines
recommend them (Aggarwal et al., KDD 2024). A GEO app was considered and rejected as a
poor fit: the models learn from purchases, and there is no data on AI answers. For the
report: AI shopping tools that rank by reading descriptions can be gamed this way. This
app ranks with a model trained on purchases and explains with KG facts, so marketing text
cannot push a product up.

This is a new, limited LLM use in a new app. The paused KG-only GraphRAG MVP
([`kg-graphrag-mvp.md`](kg-graphrag-mvp.md)) and its decision file
`configs/kg-neo4j-application-scope.json` stay as they are.

## Data checked (2026-11-22, training products only)

Of the 24,556 products the models know, 67% have a price and 95% have a feature list.

| Product type (leaf category) | Products | Price known | Specs in product details |
|---|---|---|---|
| Electric guitars (solid body) | 430 | 49% | strings, body wood, pickups, bridge, fretboard (85 to 95%) |
| Acoustic guitars | 81 | 41% | top and back wood, body, neck (80 to 88%) |
| Keyboards | 189 | 51% | number of keys (about 60 to 70%) |
| Guitar strings | 695 | 76% | gauge, material (80 to 94%) |
| Headphones | 97 | 66% | form factor, connectivity (87 to 89%) |

First product types: electric guitars, guitar strings and headphones, chosen for their
spec coverage. Agreed by the user on 2026-11-22.

## Limits and corrections

- **Missing prices.** About half of the guitars have no price. Show "price unknown"
  instead of hiding them; otherwise a budget filter drops half the catalog.
- **Specs not in the KG.** The extended KG has brand, category, 414 attribute values and
  instrument family. Pickups, body wood and string gauge are in product details but not
  in the graph. Adding them to the graph for "Why this?" paths is new KG work and needs
  approval.
- **Review text (correction, then downloaded 2026-11-26).** Earlier in the discussion the agent suggested
  pros and cons from reviews, citing 70 to 320 reviews per product type. That figure is
  the metadata `rating_number`. The downloaded benchmark files hold ratings and
  timestamps only, not review text. Review pros and cons need a new download of the
  review collection. The user approved it on 2026-11-26 ("ok, go ahead"); see
  "Review text" below.
- **Known shoppers only for personal ranking.** The models score users and products they
  were trained on. New shoppers get the non-personal order.
- **Data ends in 2023.** Fine for a graded demo, not for real buying.

## Relation to other app ideas

[`model-explorer-app-idea.md`](model-explorer-app-idea.md) is a research explorer that
shows each model's lists side by side. This app is for shoppers. The explorer idea is
unchanged and could later become an "about the models" page in this app.

## Open questions for the user

Answered: the LLM text box (option 2), web first and the first product types
(2026-11-22); the chat agent, review pros and cons, and no research screen (2026-11-25);
the review text download (2026-11-26).
Still open:

1. Confirm the model jobs and the switching rule (see Model jobs).
2. Which LLM provider, and who supplies the API key?

## Figma design (first draft, 2026-11-25)

File: [Help me choose, app screens](https://www.figma.com/design/xDO58m2SIuURDALk8fPO84),
in the user's own Figma team. Frames: 1 Start, 2 Shortlist, 3 Compare, 4 Why this?, and
a phone Shortlist. Local components: Chip, Reason, Product card, Chat panel.

- Products, prices, ratings and specs are real Musical_Instruments listings: Squier
  Affinity Stratocaster, Squier Bullet Stratocaster HT HSS and Donner DTC-100.
- Minh and his Fender tuner purchase are an example shopper, not a real user from the data.
- Review pros and cons are sample text, labelled on the screen, until review data is
  downloaded.
- Product photos are grey placeholders.
- The "Why this?" pickups path uses product details, which are not in the KG yet (see
  Limits).

## Visual design, draft 2 (agent proposal, built in Penpot)

On 2026-11-25 the user asked to improve the design with Anthropic's `frontend-design`
skill (github.com/anthropics/skills, `skills/frontend-design/SKILL.md`). Review of draft 1
against it: warm off-white background, Inter, identical rounded cards with one shadow,
"A · B · C" strings, arrows and sparkles on buttons, and system names in the chat
("find_products → rank"). Nothing said "guitar shop".

Plan for draft 2:

- **One memorable element: the hang tag.** The reasons hang off the #1 product like the
  paper tag on a guitar in a shop. Everything else stays quiet.
- **Colors from guitar materials:** ebony `#1E2422` text, rosewood `#7A3324` actions and
  rank, maple `#EFD9A0` tags and matches, steel `#5E6662` secondary text, lines
  `#D9DCD6`, nickel-paper background `#F3F4F1`.
- **Type:** Archivo Narrow for headings, Instrument Sans for body text.
- **Layout:** #1 gets a large featured row with its hang tag; #2 to #5 are compact ranked
  rows, not identical cards. Steps are tabs with an underline.
- **Copy:** plain words, no arrows, sparkles or dot strings. The chat says "Checked:
  pickups and price", not tool names. Buttons say what they do ("See my 5 guitars").

Status: the first build attempt stopped at the Figma Starter plan's MCP call limit
(2026-11-25). Draft 1 in Figma is unchanged. A Figma page named "Draft 2" may hold partly
built components and can be deleted.

Built in Penpot instead (2026-11-25), at the user's request: file "New File 1" on
design.penpot.app, page "Draft 2". Frames: 1 Your needs, 2 Shortlist, 3 Compare,
4 Why this, and a phone Shortlist. Each frame was exported and checked. The parts are
built with flex layouts but are not saved as library components yet. Same data caveats as
draft 1: real listings, an example shopper, sample review text and placeholder photos.

## Usability fixes to draft 2 (agreed 2026-11-25)

The user asked to review draft 2 against *The Design of Everyday Things* (Norman) and
*About Face* (Cooper), then approved the fixes: "lgtm, please apply fixes". Applied in
Penpot and checked by export:

| Principle | Fix |
|---|---|
| Signifiers | Fact boxes on "Why this" are underlined with an open mark |
| Feedback | "Compare" is a checkbox; a tray shows "2 of 3 picked to compare" |
| Feedback | Needs the assistant set from the shopper's text get a gold outline |
| Mapping | The mode switch says what "More like what I own" changes |
| Constraints | "75 more guitars match but have no listed price" notice with "Show them" |
| Excise (Cooper) | The chat stays open on Start and Shortlist and folds to a button on Compare and Why this |
| Posture (Cooper) | Finished steps in the top bar are links with a check mark |

Numbers in the copy now come from the data (training products, solid-body electric
guitars): 430 in total, 136 with single-coil pickups, 29 of those under $300 and 75 of
those with no listed price. The shortlist shows the best 5 of the 29.

Open issue: the product data has no beginner or skill-level field. The "Level" buttons
are labelled "From reviews and titles, not a listed spec" until a source is chosen.

## Product page (agent proposal, drawn 2026-11-25)

The user asked whether the app needs a product detail page, then asked to see it. The
agent's recommendation: no copy of Amazon's page, which would be excise, but one page per
product that ends the flow. "Why this" became the product page, frame "4 Product page" in
Penpot. The old frame is kept below it, marked as replaced.

Top to bottom: photo, rank, name, 2023 price, rating, "View on Amazon" and "Add to
compare"; the hang tag; where each reason comes from (fact paths); key specs for the
shopper's needs; what buyers say (sample text); and a closing "Ready to choose this
guitar?" bar. The flow is now Your needs, Shortlist, optional Compare, Product page,
then Amazon.

- "View on Amazon" used the product ID from the data (example: `B07J9JR6VP`) and said
  to check the current price there, because the listed price is from 2023. Removed on
  2026-11-26, see below.
- Only facts in the data are shown. Explanations not in the data were removed
  ("Squier is Fender's lower-priced line", what a tremolo does).
- Item weight is left off: this listing says 0.176 ounces, which is wrong. Spec fields
  need a sanity check before the app shows them.

## Store framing (agreed 2026-11-25)

The user reframed the app as one feature of an online shop: "Let assume we have shopping
website. and \"Help me choose\" is another feature to it". This supersedes the earlier
framing of an independent app "on the shopper's side". The earlier pitch and the Amazon
comparison above are kept as history.

Why it helps:

- The flow ends with "Add to cart" in the store's own catalog. This replaces the
  "View on Amazon" ending and the "Save my choice" and search-link ideas, which existed
  because product links in 2023 data may be dead.
- No link to Amazon anywhere (user, 2026-11-26: "remove the view on Amazon thing, we
  are just demo a prototype not a real product"). Draft 2's product page now ends with
  "Add to cart" as well, and its "Opens Amazon in a new tab" note is gone.
- In the demo the store's catalog is the dataset. The report still states that the data
  is a 2023 snapshot and that a real store needs live prices and stock.
- A logged-in shopper's past orders are the store's own data, which the model uses.
  Shoppers who are not logged in get the Popularity list.

What it costs: the app is now the store's own helper, close to Amazon's Help Me Decide.
The differences that remain are that it starts from stated needs, every reason is a
checkable fact, and ranking comes from purchases, not paid placement. The screens say
"Not sponsored. Ranked by what shoppers like you bought."

New pitch: "A Help me choose feature that turns your needs into a short list, with
reasons you can check and no paid placement."

Screens: a store header around every screen, an entry point on the category page, the
needs, shortlist and compare steps inside the store, and the store's product page with
the hang tag and fact paths added. Drawn in Penpot as draft 3.

Draft 3 (2026-11-25), Penpot page "Draft 2", row titled "Draft 3": 0 Category page,
1 Your needs, 2 Shortlist, 3 Compare, 4 Product page, and a phone Shortlist. The store
is called Fretline, an invented placeholder name. A dark "Help me choose" bar with the
steps, "Not sponsored" and "Exit Help me choose" sits under the store header during the
flow. "Add to cart" replaces "View on Amazon"; "Sold by Fretline" replaces the 2023 price
note. Each frame was exported and checked.

Redundant parts removed from the needs screen (user request, 2026-11-26: "remove
redudant component"):

- The product-type tabs. A shopper who starts from the electric guitars page has already
  chosen the type, and the dark bar names it. The heading now reads "What do you need in
  an electric guitar?"
- The "Describe it in your own words" box. The chat panel took the same sentence and
  filled the same need buttons, so the shopper had two places to type one thing. The
  chat now fills the buttons; the hint reads "Gold outline: set from what you told the
  assistant."

This replaces step 1 of "Screens" above for the store version: need buttons plus the
chat, with no type picker and no separate text box.

## What we borrow from spec sites (agreed 2026-11-26)

The user asked whether the app can learn from gsmarena.com and notebookcheck.net, and
agreed to the agent's proposal ("ok go ahead"). Those sites are where shoppers spend
the research time this app tries to save, so the app borrows how they lay out facts,
not how much they show. Not copied: lab scores and benchmark charts (the app has no
measurements, and a made-up score breaks "every reason is a checkable fact") and dense
pages.

Borrowed, drawn in draft 3:

- **One spec sheet per product type** (GSMArena). Every electric guitar shows the same
  rows in the same order: Pickups, Bridge, Body, Neck, Fretboard, Strings, Handedness,
  Brand. A missing value shows as "Not listed", not a hidden row. Product page: "Specs".
- **Show only differences** (GSMArena compare). On the Compare screen, rows that are the
  same for all picked guitars are hidden, and a line names them ("Hidden, same for all
  3: body (poplar), 6 strings, right-handed").
- **Compared with its class** (Notebookcheck). Under the price on the product page:
  "Among the 29 single-coil guitars under $300, only 1 other costs this much. The
  middle price is $199.99." Only catalogue facts, no score.

Spec rows were chosen from how often the seller filled each `details` field, for the
430 solid-body electric guitars among training products (counted 2026-11-26 from
`data/raw/raw_meta_Musical_Instruments` joined to `Musical_Instruments.train.csv`):

| Field | Filled |
|---|---|
| Number of Strings | 95% |
| Brand | 95% |
| Body Material | 94% |
| Guitar Pickup Configuration | 89% |
| Guitar Bridge System | 88% |
| Fretboard Material | 85% |
| Neck Material Type | 85% |
| Hand Orientation | 84% |
| Scale Length | 57%, left out |
| Item Weight | 96%, left out: values seen to be wrong (0.176 oz for a guitar) |

The rule used: a row needs at least 80% filled. Values are seller-entered and sometimes
wrong (seen: body "Wood" or "Metal", bridge "Single-Coil"), so the app will need a
small clean-up map before showing them.

Correction made while drawing: the Compare screen showed "Poplar, laurel" for all 3
guitars. The data gives the Squier Bullet HT HSS a rosewood fretboard and the Donner a
poplar neck. Compare now has separate Fretboard and Neck rows with the listed values.

## Next steps

1. The user reviews this doc.
2. Draw the 4 screens, with the chat panel and the reviews section, in a new Figma file in the user's own team: web layout first, plus a
   phone version of the Shortlist screen. Figma is on the Starter plan, which has tight
   MCP call limits, so draw from this doc rather than by trial and error.
3. After the design is agreed, write an implementation plan. Code goes in a worktree
   (`scripts/new_worktree.sh`).

## Review text (downloaded 2026-11-26)

The user asked to use ratings and reviews so the pages are more convincing and the LLM
has more to cite, and approved the download ("ok, go ahead").

- **Star ratings** were already shown from product metadata (`average_rating`,
  `rating_number`). They are display and filter values only. They stay out of every
  ranking model (AGENTS.md leakage rules), which keeps "Not sponsored: ranked by what
  shoppers like you bought" true.
- **Review text** comes from `raw/review_categories/Musical_Instruments.jsonl` (1.56 GB,
  dataset revision `2b6d039e`). The disk had 591 MB free, so the file was streamed and
  never saved. Only reviews of the app's 1,222 training products were kept, without user
  IDs or images: 119,491 reviews (electric guitars 18,250, guitar strings 74,316,
  headphones 26,925), every product has at least one. Output, local and ignored by git:
  `data/processed/app-reviews-mi-v1/` (16 MB, with a manifest holding the source hash).
  Script `scripts/extract_app_reviews.py` and its test are in the worktree
  `.worktrees/app-reviews` (branch `app-reviews`), not committed.
- **Product types** for the app, by leaf category: electric guitars = Solid Body;
  guitar strings = electric, acoustic, bass and classical guitar strings; headphones =
  Headphones, DJ Headphones, Pro & DJ Headphones.
- **First real use.** The draft 3 product page now shows real points for the Squier
  Affinity (`B07J9JR6VP`, 155 written reviews, 2018 to 2023), counted by keyword
  matching: liked, good value (35), good for beginners (34), sounds good (23); disliked,
  arrived damaged or with a faulty part (11 of the 30 reviews rated 3 or lower), does not
  stay in tune (7). The "Sample text" label is removed there. Compare and the
  shortlist still show sample review text.
- **Limits.** The page shows "4.7 stars from 1,229 ratings" but only 155 written
  reviews: many ratings have no text. One listing groups several colours and pickup
  versions, so some reviews are about a different version (one mentions an HSS model).
  Keyword counts are rough; the app's summaries still need a method (LLM or phrase
  counts), which depends on the open LLM provider question.


## Chat side panel and pop-up clean-up (agreed 2026-11-29)

The user pointed out that the review pop-ups added nothing, the chat opened as a
centred pop-up instead of the agreed side panel, and labels such as "Ask about these
guitars" were too narrow ("what if I want to ask other thing than guitar"). They
approved the plan ("go ahead"). Changes on the Penpot page "v3.1 · Current design":

- **One chat side panel.** New board "Chat · Ask anything (side panel)", in the style of
  the 02 chat panel, 353 × 949. Every Ask button (23 links) opens it as an overlay
  pinned to the top right, with no dimming; Close × or a click outside closes it. The
  input says "Ask about any product". The sample chat shows one answer from review
  counts (tuning: 7 of 155 Affinity reviews, 6 of 197 Bullet reviews, rough keyword
  counts) and one question the data cannot answer ("Is it good for metal?"), where the
  assistant says so and offers the listed pickups instead. This follows the AI rules:
  the assistant never invents facts.
- **Labels.** "Ask about these guitars" and "Ask about this guitar" became "Ask the
  assistant". "Read Affinity reviews ›" and "Read Bullet reviews ›" became
  "Reviews (155) ›" and "Reviews (197) ›" and open the product page. The 02 button
  layer "See my 5 guitars" was renamed "See matching guitars".
- **Pop-ups removed.** A7 and A8 (review previews), A9 (pickup spec) and the centred
  chat pop-up were deleted after a check found no remaining links or flows to them.
  "155 written reviews", "197 written reviews" and the review quote are plain text now,
  because the reviews section is on the same page. The pickup reason states its source
  inline: "Listing: three single-coil pickups, five-way selector."
- **No false links.** Text that lost its link was still link-red, so it looked clickable. The review
  counts and two hang-tag reasons now use the normal text colour on the 2 product pages and
  10 review filter boards (24 text layers).
- **Ask button on Compare.** It covered the last table row. On the 6 compare boards it now
  sits at the right edge in line with the Add to cart buttons, or just below them when 4
  columns leave no room.
- **Limit.** Penpot cannot scroll to a section, so "Reviews (155) ›" opens the top of the
  product page, not its reviews section.

Before this change, edits made outside this session had already removed the generated
selection and compare state boards, the archive board and the two unnamed flows, added a
"Cart confirmation" overlay for Add to cart, and made Back links use the previous
screen. After both: 29 boards, 293 interactions, none pointing to a missing board.

## Quotes instead of review counts, and a needs match line (agreed 2026-11-29)

The user could not tell what "Beginner mentions" and "Damage mentions" meant, and as a
buyer found them confusing. The counts were keyword matches ("30 of 155"), and no single
keyword list reproduced all eight numbers on the boards. The user approved replacing them
with real review quotes ("go ahead"). The user then asked whether to give each product a
0 to 100 score, as some comparison sites do. The agent advised against it: we have no
measurements behind such a number, it would break the rule that every reason is
checkable, and the recommender already orders the list. The user accepted a match line
instead ("ok"). Changes on the Penpot page "v3.1 · Current design":

- **Quotes.** One verified review per guitar, quoted word for word from
  `data/processed/app-reviews-mi-v1/reviews.jsonl.gz`:

  | Guitar | Stars | Stored text |
  |---|---|---|
  | Squier Affinity (B07J9JR6VP) | 5 | solid guitar for a beginner. |
  | Squier Bullet (B07D5TR3R2) | 5 | Great beginner guitar |
  | Donner DTC-100 (B09W9ZJBKC) | 4 | Great beginner guitar! Wish they made beginner guitars like this when I started playing. |
  | Epiphone Les Paul Special-II (B0BGQG84Y4) | 5 | Perfect choice for beginners |

  The narrow Compare columns and the chat show only the Donner's first sentence.
- **Where.** Compare "What buyers say" (6 boards) shows the quote, its star rating and
  the "Reviews (N)" link. The product page reason (05, A6 and the 10 review filter
  boards) is the quote. The chat question is "Are they good for beginners?". The review
  previews lost the count line, and the Donner and Epiphone sample reviews are now these
  quotes.
- **Removed.** All beginner and damage counts, the "How review counts work" pill on the 6
  Compare boards and its overlay board, and the keyword note on the product pages (now
  "Reviews may cover other colours or variants of this guitar.").
- **Match line.** "Matches your needs: X of 2" counts the two needs the buyer entered,
  budget and bright sound. Affinity and Donner 2 of 2, Bullet 1 of 2 plus 1 partly (HSS),
  Epiphone 1 of 2 (humbuckers). It is on the shortlist cards (03, 03A, 03B, 03C), the
  shortlist hero, M1 and the Compare row now called "Matches your needs". It is a count of
  stated facts, not a score, and it does not change the order.
- **Also fixed.** The leftover M1 tuner reason and the duplicate shortlist reasons are
  gone. The chat input now fits inside the 949-pixel panel on all 6 chat boards.

## Describe in your own words (agreed 2026-11-29)

The user found the "What are you looking for?" screen too limited and asked about buyers
who want to describe their needs in their own words. Status: drawn as a draft board, then
agreed by the user on 2026-11-29 ("ok swap it in"). The draft became "02 Help me choose"
at the old position; all 28 links that opened the old 02 now open it. The old board is
kept, renamed "02 old · Help me choose (replaced)", at the far right with no links in.

- **Text box first.** "In your own words", with the demo sentence "Just starting out.
  About $250. I want something bright and twangy, like old country records."
- **"Searching for:" tags.** First guitar, Under $300 and Bright sound, each with ×. The
  screen shows only what it used. The user did not want a line saying what the app
  cannot do ("I never seen a system that tell it cannot do thing they ask"), so words
  with no matching filter are simply not shown.
- **Buttons below.** Options taken from the text have a gold outline and can be changed.
  New rows: Hand, Body shape, Extras (includes bag, strap or cable), and "More brands ›".
  The "Based on buyer reviews" note was removed. The chat panel keeps only the follow-up
  question "What does bright mean?".
- **Fit with the models.** The LLM only turns the text into filters; the models still
  rank. Body shape and Extras need a data check of titles and feature lists before
  they are real filters.
- **Source of the idea.** The user linked it to "Semantic Search & Collections" in the
  Scholar Inbox paper (`Papers/Scholar Inbox: Personalized Paper Recommendations for
  Scientists.pdf`). There, free text is matched to papers by meaning and that match is
  the ranking. Here it is not: semantic matching on soft words ("twangy", "country")
  would need a new text-embedding component and approval, and must not rank. Collections
  ("Saved guitars" plus "More like your saved guitars" from the trained models' product
  vectors) is a possible later screen; not drawn.

## Review previews removed (agreed 2026-11-29)

The user found the "Review preview" pop-ups confusing and asked to remove them: buyers
read the full reviews on the product page ("when user click on product they can see full
review for them self in there"). The 4 boards "Review preview · Affinity, Bullet,
Donner, Epiphone" were deleted after their 56 incoming links were moved:

- 16 links on the shortlists and Compare boards ("Reviews (155)", "Reviews (197)") now
  open the product page, 05 for the Affinity and A6 for the Bullet.
- 24 links on the product pages and review filter boards were removed, because the
  reviews are already on that page; the text now uses the normal text colour.
- 16 links for the Donner and Epiphone (their names on the shortlists and Compare, and
  "Reviews (222)", "Reviews (649)") were removed and set to the normal text colour,
  because the prototype has no product page for them.

The user then saw that Compare still had clickable "Reviews (N)" links and asked for them
to go. All 18 were deleted from the 6 Compare boards; "What buyers say" now shows only
the quote and its star rating, and the section shrank so no gap is left.

The user does not want more product pages in the demo: it is a design demo, and in the
built app every product gets a product page with its reviews. The prototype shows two
(05 and A6) as examples.

## Pros and cons on Compare (agreed 2026-11-29)

The user noticed that other comparison sites show pros and cons, which this app agreed to
on 2026-11-25 but never drew. They approved adding them ("go ahead"). Each Compare column
under "What buyers say" now shows a Pros line, a Cons line and the beginner quote with its
stars. The points were picked by counting simple keyword themes in the stored reviews
(`reviews.jsonl.gz`): pros from 4 and 5 star reviews, cons from 1 to 3 star reviews.
Each point was checked against real quotes.

| Guitar | Pros | Cons |
|---|---|---|
| Squier Affinity | good value, looks great | may need a setup, pickup switch faults |
| Squier Bullet | good value, well made | can arrive damaged, some parts feel cheap |
| Donner DTC-100 | good value, easy to play | fret buzz, may need a setup |
| Epiphone Les Paul Special-II | good value, sounds good | can arrive damaged, may need a setup |

All four lead with "good value" because it is the most common praise for each; the second
pro is that guitar's next most common one, so the columns differ. Example quotes: "my
guitar came with switch did not work" (Affinity), "Guitar came with big dent in it"
(Bullet), "low buzzing sound" (Donner), "Good looking Guitar, but totally not setup"
(Epiphone). The method for the built app (LLM or phrase counting) is still open.

## Compare readability fixes (agreed 2026-11-29)

Asked whether Compare now helps a buyer decide, the agent (reviewing as a first-time
buyer) found four problems; the user approved all four ("make all four changes"). On all
6 Compare boards:

1. **Names first.** "What buyers say" was above the guitar names. It is now a table row
   right under the names, so each pros, cons and quote sits under its guitar.
2. **In short.** A pale gold line above the table states the answer, built only from the
   rows below (no ranking): with Affinity, Bullet and Donner, "the Affinity and the
   Donner both match everything you asked for. The Donner is $130 cheaper and includes a
   bag, strap and cable." With 4 guitars it adds "The Epiphone sounds warmer than you
   asked for." With 2, "only the Affinity matches everything you asked for. The Bullet is
   $90 cheaper, but its HSS pickups are only partly bright."
3. **Plain words.** Row labels "Fretboard wood" and "Neck wood"; Bridge values "Tremolo
   (has a whammy bar)", "Fixed, no whammy bar", "Tune-O-Matic, no whammy bar"; the Bullet
   fretboard "Rosewood or laurel (listing unclear)". In the cons, "may need a setup"
   became "may need adjusting by a shop" and "fret buzz" became "strings may buzz".
4. **Cons stand out.** The Cons line uses the brand red (#7a3324); Pros stay dark.

Boards were made taller where needed so Add to cart is not cut off.

## Six more features (agreed 2026-11-29)

The user asked what to add next, mentioning Shopify's assistant that can move
around the store for the buyer. The agent listed six; the user asked for all six ("Can you
do all 6?"). Changes on the Penpot page "v3.1 · Current design":

1. **Agent actions** and 2. **action buttons.** "Chat · 3 guitar example" gained two
   exchanges. "Put them side by side for me." gets "Done. I opened Compare with all 3
   guitars." with [Open Compare] (opens 04) and [Undo]. "Add the Donner to my cart." gets
   "Add the Donner DTC-100 ($159.99) to your cart?" with [Yes, add it] (opens the Donner
   cart pop-up) and [No]. The agent says what it did and asks before adding to the cart;
   it never ranks.
3. **Saved guitars.** New board "Saved guitars" (copied from 03). The Affinity is saved;
   "More like your saved guitars" shows the Bullet ("also a Squier Strat-style guitar")
   and the Donner ("also single-coil pickups, also under $300"). In the built app this
   list comes from the trained models' product vectors. A "♡ Save" button on 05 and the 5
   Affinity review filter boards opens it. Not added to the Bullet pages, because the
   demo board shows the Affinity as saved.
4. **What else you need.** Each cart pop-up says what else a buyer needs to play: "an amp
   and a cable", or for the Donner kit "The kit includes a cable. To play it you will also
   need an amp." General guidance, no product links.
5. **Remember choices.** 01 Browse has a "Welcome back, Minh" banner with "Continue
   comparing ›" (opens 04) and "Saved guitars (1) ›".
6. **Price watch.** On the Saved board the Affinity tag reads "Price alert: on. Tell me if
   it drops below $250. Price now: $289.99 (2023 catalog)." Concept only: the data ends
   in 2023.

## Final feature cut (agreed 2026-11-30)

The user asked what is worth keeping in the design. The agent's rule: keep a
feature if it shows what this project does differently (the models rank, the AI helps
without ranking, every reason is a checkable fact). The user approved the cut ("Do so").

- **Removed:** the "Welcome back" banner on 01, and the price alert on "Saved guitars"
  (the tag again shows "Matches your needs: 2 of 2"). Comfort quotes, "Why not the
  others?", sound videos and returns or warranty are not added. A check of the video
  links on 2026-11-30 found 9 of 39 dead (7 of 10 for the Donner) and many videos of
  other products.
- **Kept:** "Saved guitars", because it shows the planned "More like what I own" job.
- **Added: Total to start playing.** A Compare row under the price, on all 6 boards. It
  adds a Boss Katana Mini amp (B0BK6Q2HDN, $99.99, 4.6 from 1,771 ratings) and a New bee
  10 ft cable (B098LHYD3K, $10.99, 4.7 from 22,745 ratings), 2023 prices from
  `meta_Musical_Instruments.jsonl`. Affinity $400.97, Bullet $310.97, Donner $259.98
  (cable included), Epiphone $289.98. The note next to the budget key names both
  products. The Fender Frontman 10G was skipped because its listing is a bundle.

## Empty and problem states (agreed 2026-11-30)

The user approved the agent's seven states ("all 7 point lgtm. Can you do all 7"). Rule
for all of them: say in one line what happened and give a one-click way forward; never
say "I can't". New boards on the Penpot page "v3.1 · Current design", in one row below
the others:

1. **03D Shortlist · no matches.** Needs "First guitar · Up to $150 · Bright sound ·
   Left-handed". "No guitars match all your needs. Left-handed is the tightest choice."
   Fixes: [Any hand → 5 guitars] (opens 03), [Up to $500, left-handed → 1 guitar], [Any
   sound, left-handed → 1 guitar].
2. **03E Shortlist · one match.** Needs add "Strat style". The Affinity matches 3 of 3;
   "Close matches" lists the Bullet ("sound is only partly bright") and the Epiphone
   ("Les Paul style, and it sounds warmer").
3. **02B Your needs · vague words.** "Something cool to start with." gives only "First
   guitar"; the screen asks one question, "what sound do you like?", with Bright, Warm,
   Heavy and Not sure.
4. **Chat · Not in the data.** "Is the Epiphone good for metal?" gets "The listing doesn't
   mention metal. What it does say: a humbucker pickup, which usually sounds thicker and
   heavier." with [Show guitars with humbuckers].
5. **03F Shortlist · loading.** "Finding guitars that match…" over grey placeholder cards.
6. **Chat · Assistant offline.** "The assistant is unavailable right now. You can still
   pick options and compare guitars on the page." with [Try again]; the input is dimmed.
7. **04C Compare · fewer than 2.** "Pick at least 2 guitars to compare." with [Back to
   shortlist].

The counts in state 1 are examples of what the app would compute. A rough count on
2026-11-30 (430 solid-body electric guitars, a simple single-coil text rule) gave
numbers of that size, but the single-coil rule is not final, so they are not checked
facts. The new boards are not linked from the main flow; they are reference screens.

## Phone version: future work (agreed 2026-11-30)

The user chose to leave the phone version for future work ("option 1"). The board "M1
Phone shortlist" is out of date: it lacks "Searching for", "Total to start playing", and
pros and cons. It will be redone together with the rest of the phone path: "What are you
looking for?", the shortlist, Compare (two guitars at a time with swipe, "In short" at the
top, Add to cart fixed at the bottom) and the chat as a full screen with action buttons.
On a computer the chat stays a side panel with its action buttons.

## Real photos and a video tour (agreed 2026-11-30)

The user noted that the design had little room for photos and video, a main reason
buyers decide. The listing data has 5 to 7 photos per guitar (`images` in
`meta_Musical_Instruments.jsonl`); all 22 for the four demo guitars loaded on
2026-11-30. The user approved the plan ("go ahead"). The photos were placed into Penpot
from their listing links, fitted inside each box without cropping.

- **Shortlists** (03, 03A, 03B, 03C, 03E) and **Saved guitars:** the grey "Photo" boxes
  show each guitar's main listing photo.
- **Compare** (6 boards): a new photo row under the guitar names.
- **Product pages** (05, A6 and the 10 review filter boards): the main photo, a row of 4
  smaller photos and the note "Photos from the archived listing."
- **Video tour** on the Affinity and Bullet product pages, above Specs: "Front and Back
  tour of the Squier Affinity stratocaster SSS" and "Our Point of View on Squier Bullet
  Strat Electric Guitars", each opening its Amazon video page. Both loaded on
  2026-11-30. A guitar with no matching working video shows no video section.

The photos are Amazon listing photos, used for this class demo with a source note. A
real shop would use photos it has the rights to.

## Final clean-up (2026-11-30)

The user approved a last pass before showing the design ("do it"):

- The "What buyers say" label lines up with the other row labels on all 6 Compare boards.
- The chat pickup answers now say the Epiphone's humbuckers "usually sound warmer",
  matching the rest of the design (2 chat boards).
- "02 old · Help me choose (replaced)" was deleted; nothing linked to it.
- An unnamed "Flow 1" that started at "Saved guitars" was removed, and the phone flow was
  renamed "Phone shortlist (outdated, phone is future work)".
- Link check: 48 boards and 417 links, none pointing to a missing board or missing a
  target. No old wording is left (review counts, "less aligned", "Reviews (N)", "Product
  photo unavailable", "How review counts work").

## Buyer review and the budget-first changes (2026-11-30)

A second review had four agents act as real buyers: a 17-year-old with $250, a parent
buying a gift for a 12-year-old, an acoustic player buying a first electric, and an
impatient left-handed beginner. All four gave 2 of 5 for buying confidence and hit the
same three walls: the real cost appeared too late, their own words were lost, and the
shortlist order was not explained. Compare was the most valued feature; Saved guitars
the least.

The user then changed the design themselves (2026-11-30): the demo buyer is now "First
guitar for my 12-year-old. About $250 total. They want to play rock."; the budget stays
"$250 total"; "rock" and "age 12" come back as review quotes; the shortlist heading says
"None of these setups fits $250"; every card shows "Total to start playing" and how far
it is over; an "Order: similar-buyer recommendations… Position is not a budget or fit
score." line explains the order; Compare's "In short" says the Donner is closest at
$259.98, splits the total into amp and cable rows, and shows damage as "mentioned in X
of N written reviews". Both quotes were checked against the stored reviews.

After the agent's check, the user approved these fixes ("apply"):

- "Batteries included in listing" was not true; the Boss Katana Mini listing says it
  "runs on batteries". Now "Runs on batteries (listing)" (18 cells).
- The video cards say "plays on this page" and no longer open Amazon, in line with the
  2026-11-26 "no link to Amazon" decision (12 boards).
- The "Preset demo sets…" designer note was removed from the 4 shortlists.
- On the shortlists, "You said" and the two review quotes sit in one box; the order
  note is smaller; the "Closest to budget" line was removed because each card already
  shows the amount over.
- Compare shows a Cons line again under Pros (18 columns), as before the damage counts
  replaced it.

Open: the damage counts 4, 16, 7 and 18 need their keyword list written down; one
keyword list tried on 2026-11-29 gave 4, 18 and 7 for the first three. A "Sort by total
to start playing" switch was suggested so budget buyers can put the Donner first.

## Build docs aligned with the final design (2026-11-30)

A four-model review of the build docs found that they described the design from before
these changes. The build plan now has one section, "Rules for v1", that wins over this log
wherever the two differ. These statements above no longer apply:

- **Cable.** The design cable is the ChromaCast 10 ft cable (`B00F584WNI`, $10.99), not the
  New bee cable named in "Final feature cut". Both cost $10.99, so the totals do not change.
  The cable was first picked by rating count, which would break the rule that ratings are
  for display only. Rule 3 now says people choose the amp and cable. Check the board
  before P1.
- **Order label.** "Order: similar-buyer recommendations…" becomes "Order: most reviewed
  among guitars that fit $250", because v1 shows the guest story with Popularity.
- **Video.** The video tour is out of v1. The product pages show "No video for this
  guitar". The "plays on this page" cards are no longer current.
- **Photos.** The label is "Photo from the 2023 listing". The build stores the photos
  locally rather than loading them from their listing links.
- **Words with no filter.** They are not hidden. They appear under "You said" and are used
  only to find review quotes (rule 5).
- **Saved guitars.** They stay in Penpot. v1 has no saved list, no "More like your saved
  guitars" and no ♡ Save button.
- **Damage counts and "In short".** The counts on the boards are examples. Rule 4 sets the
  keyword file and the fixed "In short" template, and P1 recounts the numbers.
- **General sound claims in chat.** Lines such as "usually sounds thicker and heavier" go
  beyond the listing. The chat may use only the reviewed pickup table wording (rule 2).
- **The real shortlist (2026-11-30).** A second four-model review and a read-only check on
  the archive found that 14 complete guitars come in at $250 total or less for the demo
  sentence, led by the LyxPro Telecaster, IYV IP-350, Monoprice Cali Classic and Donner
  DST-152R kit. The four designed guitars are all over budget. The user agreed that the real
  result drives the boards, so the shortlist, Compare and cart boards need a redesign before
  sign-off (build plan, rule 0).
