# Product <!-- impeccable:product-schema 1 -->

## Platform

web

## Users

- First-time guitar buyers who know their budget or the sound they want but may not know guitar specs.
- Experienced shoppers who want to find a specific model or configuration without using the guide.
- Project graders evaluating a student demo, not a live store.

## Product Purpose

Fretline is a demo music store. Its Help me choose feature helps shoppers narrow a guitar catalog, understand why a product fits, and compare the exact guitars they select. A shopper should be able to make a shortlist without learning technical terms or opening chat.

## Operating Context

- P1 and P2 are built in `app/` (2026-11-30). P3, the optional AI assistant, needs its own approvals. Before then, the Penpot design was finished and reviewed. The current review page is `v3.1 · Current design`; `v3.0 · Original design` is the reference for the original layout.
- The first runnable demo is desktop web only. The phone version is future work. The design uses electric guitars. The proposed stack (React, FastAPI, SQLite and one optional agent, run as one local process) and the rules for v1 are in `docs/help-me-choose-build-plan.md`.

## Capabilities and Constraints

- Offer one search experience for plain-language needs and exact models or specs. Keep common filters visible and detailed specs under More filters. Don't treat an unlisted value as a match for a requirement.
- Make the guide and chat optional. Chat can explain catalog facts and buyer feedback, open Compare, and offer to add a guitar to the cart, which happens only when the shopper clicks. It does not rank products. Popularity orders the v1 shortlist (agreed 2026-11-30); the run-19 KG+GNN model is separately approved for saved recommendations. Browse all instruments orders graph-covered products the demo shopper has not bought by KG-only PPR score, then their training-history products, then archive-only listings. All archive listings remain browsable. This browse-order assignment is explicitly approved. Other model assignments are not approved.
- In live mode, sending a chat message sends it to ChatGPT with the current page and recent provider conversation after the operator has signed in. A per-tab consent checkbox is not required; local sign-in, origin, and browser-proof checks remain.
- Show the total to start playing (guitar, amp and cable) with every guitar, against the shopper's budget.
- Compare the two to four products the shopper selects. Compare shows one sourced buyer quote per guitar. Pros and cons counts were removed from v1 on 2026-11-30, because keyword matching missed about two-thirds of them. Keep product descriptions, specs, and the full written buyer reviews on the product page. Show the star distribution for the written reviews and let shoppers filter the list by star level.
- Catalog prices and reviews are historical. Separate listing ratings from archived written reviews, which can cover several variants. Flag conflicting listing facts rather than guessing.
- Use only approved product media. Listing photos are approved for the local class demo only, stored locally and labelled "Photo from the 2023 listing" (2026-11-30). No video in v1, and no Amazon links or embedded Amazon media.
- Listing ratings, review counts and other aggregates of the listing or review archive are for display only. They never feed ranking or eligibility. Popularity uses training interaction counts, which the build plan's rule 9 allows.

## Evidence on Hand

- `data/raw/raw_meta_Musical_Instruments/` contains archived catalog metadata. `data/processed/app-reviews-mi-v1/` contains the separate written-review archive.
- `docs/help-me-choose-app-idea.md` records earlier decisions and design history. The current Penpot page shows the latest design decisions.

## Product Principles

1. Start with what the shopper knows. Keep technical detail available without making it required reading.
2. Make actions predictable. Compare shows exactly what the shopper selected.
3. Keep evidence close to the decision. Let shoppers check the listing facts and read what buyers actually wrote.
4. Say what the data cannot tell us. Don't imply live prices, current stock, or exact-variant review coverage.
