# Decide what the complete Fretline demo must deliver

**Status.** Partly answered on 2026-11-30. P1 and P2 were built and merged the same day. Agreed: the demo story (section 1), the Penpot outcome (section 2), the media rules (section 3) and the KG + GNN policy (section 4). Open: the LLM provider and its data (section 3), GraphRAG and the frontier agent (section 4), and the acceptance checks (section 5). The operator signed off the design and authorized P1 and P2 on 2026-11-30 (see section 2). Every "Proposal" paragraph below is the original question, kept for context. The answers under it are what count. The P1 and P2 approval below is limited to those phases. It does not authorize a checkpoint, outbound data, spending, or deployment. The build plan's [rules for v1](help-me-choose-build-plan.md#rules-for-v1) were approved on 2026-11-30. The proposed stack stays React, FastAPI, SQLite, and one optional agent, run as one process (Redis and Docker were dropped on 2026-11-30, see the build plan's Architecture). The [build plan](help-me-choose-build-plan.md) remains the implementation reference.

Answer the questions that affect the build. For each section, you can accept the proposal or say what you would change. The checks at the end are for the builder to run, not questions for you to guess at.

## 1. Approve the demo story and feature scope

**Proposal.** Show one electric-guitar shopping story. A buyer types 'About $250' in the main search box, confirms a $250 cap, and gets a shortlist of complete guitars. They compare two chosen guitars, inspect a sourced spec or archived review, and add one to the demo cart. Going back or reloading restores their choices. Show the same search as a guest and with a supported demo profile so the grader sees the Popularity and KG + GNN jobs. Show one optional assistant conversation if the provider and data policy are approved. Leave strings, headphones, accounts, live price alerts, payment, and real checkout out of this build.

**Questions.** Is this the story you want the grader to see? What must work in the runnable demo, and what can stay in Penpot? Should the graded comparison show Popularity and KG + GNN as separate demonstrations or as a visible buyer control? I recommend separate demonstrations so the store does not become a model dashboard.

**Your answer.** Agreed 2026-11-30 (the user accepted the agent's proposed answers with "ok").

- The runnable v1 shows the guest story. Popularity orders the guitars that pass the filters. The shortlist label reads "Order: most reviewed among guitars that fit $250". (Recorded first as "most bought". The agent corrected it the same day, because Popularity counts reviews and ratings, not sales.) This is the model assignment for v1: Popularity for guests.
- The demo-shopper story with KG + GNN is added only if two things hold: the popularity diagnostic (`kg-gnn-v3-negatives-plan.md`) is finished and its featured model's top 3 for the demo shopper differs from Popularity's top 3, and the user approves the checkpoint. Until then it is not shown.
  - Proposed by the agent (revised 2026-11-30): fix the demo shopper now, before looking at any scores, as the training shopper with the most electric-guitar interactions, ties broken by `user_id`. Score the eligible set of the demo sentence. The story is shown only if the featured model's top four differ from Popularity's and the user approves the two lists side by side. "Beats Popularity on NDCG@10" was dropped, because KG + GNN already does on validation, so it tested nothing.
- Saved guitars and "More like your saved guitars" stay in Penpot only. v1 has no accounts and no saved lists, and the ♡ Save button is hidden. A session-only Save, stored like the cart, is a possible later addition.

## 2. Choose the Penpot changes

**Proposal.** Clarify the budget below the search box. Use individual verified match labels rather than a score. Show examples for exact-model and needs-based search in the same box. Say 'Ready to compare' until the buyer clicks. Keep the cart buyer-controlled. Show restored and unavailable session states. Remove the live price alert from the runnable flow.

**Questions.** Which changes do you approve, want revised, or want left alone? Should we remove the match count entirely or keep a count of verified requirements only? Once the changes are made, will you review the desktop flow for sign-off before code starts? The outcome is in [Penpot changes: outcome](help-me-choose-build-plan.md#penpot-changes-outcome).

**Your answer.** Agreed 2026-11-30.

- Already settled in the Penpot design (see `help-me-choose-app-idea.md`): the live price alert and the welcome-back banner are out; there is no 0 to 100 score; the "Matches your needs" count was later dropped too (2026-11-30), and each card shows a sound line from the pickup table (build plan rule 2); the assistant opens Compare for the buyer and asks before adding to the cart; two product pages are enough for the design demo; the phone version is future work.
- **Superseded 2026-11-30: pros and cons removed from v1** after a blind check on 100 reviews (build plan, rule 4). Originally agreed: **Pros and cons on Compare stay, built by a written keyword rule, not by the AI.** Each pro or con is one group of words (for example "light / lightweight / not heavy"). Its count shows how many reviews mention it, as in "Damage: mentioned in 7 of 222 reviews", and links to those reviews. The Penpot numbers are examples. The build recounts them from the reviews, and the rule is written and reviewed before P1 uses it.
- Penpot changes that follow from these answers: the shortlist order label uses the guest wording, and the product pages show "No video for this guitar" where the video tour was. Not made yet, because Penpot was disconnected on 2026-11-30.

**Design sign-off and build approval.** On 2026-11-30 the operator said "yes I sign off P1 and P2", after asking to proceed with P1 then P2 in one run. The existing Penpot design is signed off for these phases. The one-match filter tags and the "No video for this guitar" board copy do not block the build. Apply the agreed rules in the app. Before P2, complete the catalog confirmation and review-label check in the build plan. P3 is not approved.

**Catalog confirmation.** The operator replied "I confrim" after being asked to confirm the catalog draft. Record that as confirmation of the draft catalog classes and included amp and cable flags, with no corrections supplied. This does not provide independent review labels.

**Review evidence scope change.** The operator approved using sourced review quotes and deferring automated pros and cons counts. The 50-review agreement check does not block P1 or P2. It remains required before automated counts return. The agent-draft agreement is not evidence that the check passed.

## 3. Approve display and provider boundaries

**Proposal.** Start with a local demo using approved images and archived content. Label prices as historical and reviews as potentially covering other variants. Keep outbound model calls off until a provider and data fields are approved. When enabled, send only the approved fields needed for the buyer's request. Keep IDs that identify the session, cart contents, and raw review excerpts local by default. Never paste credentials into chat or commit them.

**Questions.** Will the demo run locally for a presentation, or do graders need a shared link or distributable copy? Which images and review excerpts may be shown in that setting, subject to their usage terms? Which provider and model do you want to use? May it receive current shopper text, approved catalog facts, or review excerpts? Decide each class separately. What spending limit applies to provider tests, if any?

**Your answer.** Agreed 2026-11-30, media part only.

- **Photos:** real listing photos are allowed for the local class demo only, labelled "Photo from the 2023 listing". They are not published or shared as a public link. The build copies them into a local folder, so the running app makes no request to Amazon.
- **Video:** left out of v1. 9 of the 39 listing videos no longer play (7 of 10 for Donner), and `PRODUCT.md` rules out Amazon video.
- Assumed: the demo runs locally for a presentation. If graders need a shared link or a copy, photos become placeholders. The user has not confirmed this yet.
- Still open: the LLM provider and model, which data classes it may receive, and any spending limit.

## 4. Decide what to do if an advanced feature does not pass

| Feature | Proposed policy | Your decision |
|---|---|---|
| KG + GNN | Make it the featured ranker for a supported demo profile after an approved checkpoint check. Keep Popularity for guests. If the checkpoint cannot score all eligible products, use a labeled fallback. A fallback keeps the store usable, but it does not count as a working KG + GNN demo. | Must the build stop if the featured KG + GNN flow fails, or may the rest of the build continue with that gap reported? |
| GraphRAG | Show it only if an existing sourced graph relationship answers a useful guitar question that catalog lookup cannot answer. Otherwise show sourced catalog and review answers. | Is GraphRAG conditional on finding that evidence, or is a verified graph-backed example mandatory for grading? |
| Frontier agent | Keep shopping usable without it. If provider approval is pending or the live agent fails, show local search and evidence. Do not describe this fallback as a live agent demo. | Is a live frontier-model conversation required for sign-off, or can the local flow pass while agent access is pending? |

**Your answer.** Partly agreed 2026-11-30. KG + GNN: the build continues without it. The guest story with Popularity is the v1 demo, and the demo-shopper story is added only under the conditions in section 1. GraphRAG and the frontier agent: still open.

## 5. Agree on the acceptance checks

**Proposal.** Revised 2026-11-30 to match the agreed answers: desktop only, guest story only. Before calling the complete demo done, record a browser run and check the following outcomes:

- [ ] With chat closed, find a specific model and run the demo sentence. Its words appear as tags or under "You said", and none are dropped. Check the setup-total boundaries ($250.00 within, $250.01 over by $0.01), the included cable, unknown prices, and replacement parts.
- [ ] Compare exactly the selected guitars. "In short" uses only the rows below it. Preserve an explicit unknown when exact fit cannot be verified.
- [ ] Each of the seven problem states appears for its scenario, and no fix changes a filter without showing it.
- [ ] The shortlist uses Popularity and shows "Order: most reviewed among guitars that fit $250". The ranker's inputs match the allowlist, with no ratings or review aggregates. If the ranker cannot score the set, the labeled sort appears. If the KG + GNN demo-shopper story is added later, check its route and label the same way.
- [ ] Add one item via a buyer action. Go to a product, back, and reload. The same page address gives the same shortlist and comparison, the session brings back the cart and chat, and there are zero LLM calls.
- [ ] Delay a fake chat response while a second tab changes the cart. Verify that both edits survive and the reply appears once.
- [ ] Check desktop. The product page shows "No video for this guitar" and the photo label, and no Save button. With an expired session or the provider unavailable, make the affected feature clear and keep ordinary browsing and comparison usable.
- [ ] Verify no external calls in local mode, including no image requests to Amazon. Before enabling the live agent, inspect fake-provider payloads. Then check only approved scenarios against the chosen provider.

**Questions.** Which checks are hard blockers? Is there a grading deadline, required browser or device, or response-time target we should design against? I recommend that budget correctness, exact selection, evidence, and privacy always block sign-off if they fail.

**Your answer.** Pending.

## Run these checks instead of deciding by discussion

- Inspect candidate checkpoints and supported demo profiles. Verify provenance, item coverage, full filtered scoring, and response time. Request any required approval before running a real-data comparison or using a checkpoint in the app.
- Try the same guitar question with and without graph lookup. Inspect the source behind every graph link used. Report whether the graph adds a useful fact.
- Audit the approved catalog for completeness, missing prices, invalid categories, and review-to-listing joins. Verify media and review usage terms before sharing any demo artifacts.
- Test the browser flow at each phase before adding the next dependency. Keep the research benchmark separate from the shopping evaluation.

Use the recorded design sign-off and implementation approval for P1 and P2 only. Follow the build plan's data checks before starting P2. Resolve the remaining decisions before building the features they govern.
