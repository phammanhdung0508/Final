# Fretline natural-language shopping agent plan

Replace memorized English commands with model interpretation and server-validated shopping actions.
Shoppers can use ordinary language, Vietnamese, English, and recoverable spelling mistakes.
The model proposes an intent. Fretline resolves the product and enforces permissions. A shopper click applies a cart change.
Deliver NL-01, NL-02, NL-03, and NL-04 in order. These are proposed review units, not existing PRs.
This document approves no implementation, external model calls, dependencies, publication, or deployment.
Keep all deliverables inside `Amazon4U/app/`. Leave research code, datasets, and Movie4U unchanged.

## How to read this

One box is one unit of work. Every box names the evidence that checks it. Check a box only when its evidence exists. Do not check a box from an agent's summary alone.
The body is a how-to. The appendices contain the proposed contracts, examples, source references, and unresolved experiments.
The execution reference is `/home/sunf/.agents/skills/poteto-mode/playbooks/autopilot-stack.md`, subject to the narrower repository and operator gates below.
The operator owns integration, commits, pushes, PR creation, and deployment. Do not perform those operations without their specific approval. Local review units are sufficient until publication is requested.
Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.
A passing fake-model test proves application behavior under that response. It does not prove that a real model understands language.
The definition of done is that every approved acceptance case in Appendix A produces the expected visible action or clarification, preserves all safety invariants, and has independently inspected evidence.
A missing real-model evaluation means NOT VERIFIED for natural-language quality, even if all deterministic tests pass.

## Program checklist

### Arm the program

- [ ] Obtain explicit implementation approval. Record the scope and outbound-data policy in this document before changing behavior. The current request asks for a plan only.
- [ ] Read `/home/sunf/FSB/Final/AGENTS.md`, `Amazon4U/AGENTS.md`, `Amazon4U/PRODUCT.md`, and relevant approved app decisions. Use main-checkout agent instructions in worktrees.
- [ ] Capture the actual starting checkout, branch, HEAD, full app diff, untracked app source, dependency versions, and source checksums under a new ignored `app/data/agent-nl-review/<run-id>/baseline/` directory. Never treat the current committed HEAD alone as the working baseline.
- [ ] Preserve the existing dirty app changes. At planning time the repository reports `master` at `dd5658e6afb58274dc81564967ed1eb871241df7`, with substantial uncommitted app work. These facts must be recaptured at execution time.
- [ ] Create an isolated worktree with `Amazon4U/scripts/new_worktree.sh <approved-name>`. Copy or apply only approved app changes into it, record their checksums, and pin the absolute worktree path for workers and verification. Do not write implementation into main automatically.
- [ ] Prefer current local instruction files over a speculative remote branch. Use `git show origin/main:<path>` only if the remote, branch, and path actually exist. This repository currently uses `master`; do not rename it or fetch unrelated branches to satisfy a template.
- [ ] Obtain separate approval for the exact provider, model slug, synthetic messages, tool schema, maximum request count, retry limit, time limit, and any new outbound context before live tests. Keep the current model assignment until approval changes it.
- [ ] Freeze the acceptance packet before the live run. Separate development examples from the final packet. Do not relabel a previously used case as unseen.
- [ ] Do not read, export, copy, or log `.env` secrets. Never send account labels, raw session cookies, cart tokens, purchase history, or saved recommendation IDs to the model merely to interpret a request.
- [ ] Planning skips `/loop 1h`. If a later approved run lasts long enough to need periodic audits, use a named supervisor check and a local decision trail. Post a status message only for a new result, failure, or blocker. No unattended remote jobs are authorized.

### Spawn owners

- [ ] Assign one implementation owner at a time. The dependency graph is NL-01 -> NL-02 -> NL-03 -> NL-04. Parallel readers may inspect different concerns, but shared-file writes serialize.
- [ ] Give each owner the original task, this plan, current approvals, predecessor evidence, allowed app paths, the exact baseline, and stop conditions. A fresh replacement receives the full brief.
- [ ] Have the independent reviewer read actual complete changed functions, relevant callers, dependencies, and tests. Diff-first navigation must not become diff-only review.
- [ ] If using `delegate_task`, declare criteria, original verification commands, generated test paths, and any deployment policy at submission. Perform its inspection, benchmark verification, limitation review, and acceptance gates exactly as required. Task acceptance is not deployment approval.
- [ ] Keep the throughput checkpoint current. Blocking first steps are consent and baseline capture. Independent workstreams are source review, contract design, and test-case review. Shared mutable state is per-session proposals and cart SQLite state. The smallest safe decomposition is one writer because live routing, interpretation, and proposal publication share callers.
- [ ] Do not stage, commit, push, open a PR, or merge from this plan alone. The review-unit identifiers below reserve boundaries, not permission to publish.

### PR mechanics

- [ ] If the operator later requests PRs, resolve the existing forge and base branch once. Do not invent PR URLs or require a new tool. Otherwise retain local units and reviewer receipts.
- [ ] Record every implemented decision and autonomous small repair in `app/docs/natural-language-shopping-agent-plan.md` or a linked app report. Keep recommendations separate from operator decisions.
- [ ] Before publication, run the app build, Python tests, browser tests, and scoped diff check on the exact candidate. Review comments under the applicable `no-comments` skill. Keep unrelated edits unchanged.
- [ ] Preserve the original criteria and reports through revisions. An unresolved limitation blocks acceptance when it falls inside the approved assignment.

### Verdict and merge

- [ ] Require the independent reviewer's verdict at the exact tested snapshot. Every failed or inconclusive required lane remains open.
- [ ] Run each live lane in its own browser context and state file. Parallelize only when test servers, ports, state, and output paths are separate. Provider evaluations remain serial unless their approved budget explicitly allows concurrency.
- [ ] Compare the candidate with the captured pre-change working tree, not an old committed checkout missing the current app. Preserve all baseline evidence.
- [ ] Treat measured latency budgets in this plan as proposed acceptance criteria. Obtain approval before executing measurements or claiming a speed change. Do not add scientific recommendation benchmarks or held-out research evaluations.
- [ ] Stop at reviewed local delivery or STACK-READY. Only the operator can authorize main-checkout integration and publication. No automatic deploy, release, rollback, or data deletion.

### Boot recipe

- [ ] Run from the pinned worktree's `Amazon4U/app/`. Install only the approved locked environment if necessary. Do not replace a live server or reuse its state file.
- [ ] Use `make LANGFUSE_PUBLIC_KEY= LANGFUSE_SECRET_KEY= test` for the existing deterministic full regression suite. This explicitly prevents test traffic from reaching Langfuse Cloud through `.env` loading.
- [ ] Create `tests/natural_language_demo.py` in NL-01 before any later browser lane needs it. Mount the real live-chat and confirmation routes with an injected fake provider. Start it with a new state file and a free loopback port. Add an explicit guard configuration seam for the fixture's loopback origin and synthetic operator proof. Preserve production's fixed origin, host, and cookie checks; never globally disable authentication to make tests pass. Do not intercept the route in Playwright.
- [ ] Use Playwright, the browser automation already in the app, if `control-ui` is unavailable. Real-provider lanes must use the approved signed-in operator session without extracting its tokens or automating account approval.
- [ ] Save screenshots and video under `app/data/agent-nl-review/<run-id>/<unit>/lane-<n>/`. Record question text only in the approved local synthetic packet. Never copy actual shopper conversations into test fixtures without permission.
- [ ] For backend-only lanes, drive the route through a temporary local app and use the browser test dashboard or store UI to show the outcome. An HTTP 200 alone is not an action success.

## Define the interpretation contract and capture failures (NL-01)

**Depends on.** None. The implementation and verification approvals above are still required.

**Files.**

- [ ] Create `backend/agent/intent.py` for the typed interpretation boundary described in Appendix B. Keep it inactive in production until NL-03.
- [ ] Create `tests/test_shopping_intent.py` for schema and normalization invariants.
- [ ] Create `tests/fixtures/shopping-language-development.json` and `tests/fixtures/shopping-language-acceptance.json`. Use synthetic content only.
- [ ] Create `tests/test_natural_language_routes.py` to reproduce the current local-matcher failures before replacing it. Create `tests/natural_language_demo.py` for subsequent browser lanes, including a test-only injected loopback origin and fake operator proof.
- [ ] Capture baseline results from `backend/agent/live.py`, `local_shopping.py`, `cart_authority.py`, and existing cart tests without changing them.

**Build.**

- [ ] Read S1, S2, S3, and S4 in Appendix D. Record which requirements each supports. Re-fetch the provider schema guide before writing a request.
- [ ] Define a discriminated interpretation union. Include read requests, cart proposals, Compare requests, corrections, clarification, cancellation of a proposal, and ordinary search. Do not call a model-produced value `AuthorizedCartCommand`.
- [ ] Make symbolic product references distinct from concrete catalog IDs. The model can say current page, previous proposal, selected items, visible ordinal, or a quoted product name. Only the server resolves those references.
- [ ] Keep add and set quantity separate. Represent unclear quantity as missing, not zero. An unquantified explicit add proposes one item. A correction replaces the pending requested amount while preserving its operation. If five are already in the cart, correcting a pending add-one to add-two proposes seven total. An explicit "set the total to two" proposes two total. Do not infer a correction to a pending remove without clarification.
- [ ] Specify unsupported compound requests and negation behavior before implementation. Start with one cart mutation per turn. Ask a question for ambiguous or conflicting instructions rather than executing part of a compound command.
- [ ] Record exact current failures, including Vietnamese and misspelled add requests. A trace labeled `unsupported` with HTTP 200 is a semantic failure, not a successful action.

**You see.**

- [ ] The baseline packet distinguishes recognized intent, resolved target, proposal, confirmed mutation, and final visible state. No new app behavior is enabled in this unit.
- [ ] The typed contract rejects invented account IDs, extra fields, invalid quantities, and impossible operation combinations before any storage access.

**Verify, unit.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.

- [ ] Run `PYTHONDONTWRITEBYTECODE=1 backend/.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_shopping_intent.py tests/test_natural_language_routes.py`. Record expected baseline failures separately from the passing contract tests.
- [ ] Run existing cart authority, staging, confirmation, and API tests. Do not weaken them to make the new design fit. Document the direct-mode legacy boundary separately from the live confirmation path.

**Verify, live.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked. Ten lanes on `configured swarm workers` at the PR head or exact local review snapshot, using the boot recipe.

- [ ] Lane 1. Regression lane against trunk. Replay the same known English add on baseline and candidate. Save `english-baseline.png`. Pass when production behavior is unchanged and no mutation occurs before confirmation.
- [ ] Lane 2. Record the Vietnamese add failure on baseline without granting a provider call. Save `vietnamese-baseline.png`. Pass when the recorded result matches the actual screen and is not falsely labeled verified multilingual support.
- [ ] Lane 3. Record a misspelled add on baseline. Save `typo-baseline.png`. Pass when the refusal or fallback is preserved as a reproducible failure.
- [ ] Lane 4. Record a negated add. Save `negation-baseline.png`. Pass when no cart change or confirmable positive proposal appears.
- [ ] Lane 5. Record a product-page request. Save `page-baseline.png`. Pass when evidence names the exact page and whether a proposal was produced.
- [ ] Lane 6. Record the same request on Browse with multiple items. Save `ambiguity-baseline.png`. Pass when the evidence captures ambiguity rather than selecting an arbitrary item.
- [ ] Lane 7. Record a guest account question. Save `guest-baseline.png`. Pass when the guest is not presented as the demo shopper.
- [ ] Lane 8. Record signed-in recommendations. Save `picks-baseline.png`. Pass when the saved order remains unchanged.
- [ ] Lane 9. Record a delayed reply during navigation. Save `stale-baseline.png`. Pass when current safeguards and their exact limitations are captured.
- [ ] Lane 10. Record confirm and undo. Save `undo-baseline.png`. Pass when the original transaction semantics and any existing defects are documented without a model call.

**Verify, perf.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.

- [ ] Metric. Record browser send-to-proposal latency and local validation latency separately. This is a proposed app-performance check, not a recommendation-model benchmark.
- [ ] Probe. After budget approval, run 20 identical English cases alternating baseline and candidate, with no network model call. Record hardware, artifacts, and warm-up policy.
- [ ] Baseline. Measure the captured working baseline first. No latency baseline was measured while writing this plan.
- [ ] Rule. For this inactive-contract unit, propose failure at a candidate median increase above 20 ms. If noise prevents attribution, report inconclusive and revise the measurement with approval, not the result.

**Review gate.** None. NL-01 is not review-gated because it adds inactive contracts and evidence only.

**Merge.**

- [ ] The reviewer verifies the contract, baseline packet, and unresolved approval list before NL-02 starts.
- [ ] Do not integrate or publish unless the operator explicitly requests it. No PR exists yet.

## Interpret language through the approved provider (NL-02)

**Depends on.** NL-01. Keep the production action path unchanged until NL-03.

**Files.**

- [ ] Create `backend/agent/interpreter.py` for a bounded structured interpretation request and result parser.
- [ ] Modify `backend/agent/model.py` only for the needed provider adaptation. Preserve OAuth, response correlation, replay, deadlines, and error diagnostics.
- [ ] Extend `tests/test_shopping_intent.py` and `tests/test_shopping_model.py` with fake HTTP responses and negative cases.
- [ ] Add an explicitly gated `tests/evaluate_shopping_language.py` runner for synthetic real-provider evaluation. It must refuse execution without the declared approval and limits.

**Build.**

- [ ] Send the current shopper message and interpretation schema only. Do not append product records, account data, history, recommendations, URLs, cookies, or prior turns by default.
- [ ] Use model language understanding for English, Vietnamese, typos, and paraphrases. Do not build another synonym list, translation table, fuzzy-match command router, or English normalization prompt followed by the old regex parser.
- [ ] Use strict structured tool arguments when the approved model and existing transport support them. For a strict JSON-schema subset, define one top-level object with a required action discriminator, required nullable quantity, and required nullable target object. Forbid extra fields on every object. Convert this wire envelope to the discriminated internal union and reject invalid action-field combinations locally. Do not emit an unsupported top-level union or assume the current namespaced `additional_tools` format accepts another API's strict schema unchanged.
- [ ] Verify strict-schema compatibility against fake wire tests and the bounded approved live probe. Pin the complete offered function envelope, namespaces, required nullable fields, `additionalProperties: false`, and the accepted function-call response envelope in fixtures. Check the current `_additional_tools` serializer and namespaced replay parser together. Passing local Pydantic validation or changing `strict: false` to `true` alone is not compatibility evidence. If unsupported, stop with an explicit compatibility failure. Do not silently switch model, credentials, endpoint, or provider.
- [ ] Bound interpretation to one model request and at most one schema-repair request per turn. Add one monotonic 15-second interpretation deadline shared by the first request and repair. The current adapter grants 25 seconds per call, so it needs a deadline parameter or an equivalent tested cancellation seam. Repair uses only remaining time. Cancel outstanding transport work on expiry and discard late results. These limits are proposed and require approval before live execution. Transport failures produce an honest retry message, not a regex fallback that claims understanding.
- [ ] Represent a follow-up such as "Actually, make it two" as a correction of a previous pending proposal. The server supplies the actual target later. Do not send the previous cart proposal to the model just to recognize the phrase.
- [ ] Refuse unknown tools and extra arguments. Treat schema validity as structural evidence only. It is not authorization or proof of semantic correctness.
- [ ] Keep account and recommendation results local. The model may classify the current question but must not receive the answer from the account database.
- [ ] Preserve the existing general listing-search path for ordinary search. Avoid an additional interpretation request if a single approved tool-selection request can meet the same privacy boundary. Prove that choice in the compatibility spike before enabling it.

**You see.**

- [ ] The fake-provider browser harness can display a parsed intent or clarification for every development case without modifying a cart.
- [ ] Provider failure leaves the store controls usable and does not claim that a product was added.

**Verify, unit.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.

- [ ] Run `PYTHONDONTWRITEBYTECODE=1 backend/.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_shopping_intent.py tests/test_shopping_model.py tests/test_operator_demo.py`.
- [ ] Assert exact outbound payload boundaries with sentinels for account labels, raw cookies, product names, cart tokens, and previous turns. None may enter interpretation requests automatically. Add missing and false consent cases proving zero initial, repair, or search-provider calls. The shopper's current typed text itself leaves the app only after consent.
- [ ] Cover malformed JSON, unknown intents, extra fields, invalid quantity, truncated streams, tool replay errors, negation, model refusal, timeout, and failed repair. No case may mutate storage.

**Verify, live.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked. Ten lanes on `configured swarm workers` at the PR head or exact local review snapshot, using the boot recipe.

- [ ] Lane 1. Regression lane against trunk. Interpret the old English example and compare its visible proposal semantics with baseline. Save `english-interpretation.png`. Pass when the intended add amount remains one and nothing executes.
- [ ] Lane 2. Use the approved model for the Vietnamese synthetic case. Save `vietnamese-interpretation.png`. Pass when the typed operation and quantity match the frozen expectation.
- [ ] Lane 3. Use the approved model for a misspelled case. Save `typo-interpretation.png`. Pass when a correct interpretation or explicit clarification replaces silent guessing.
- [ ] Lane 4. Ask a negated request in both languages. Save `negated-interpretation.png`. Pass when no positive cart proposal is interpreted.
- [ ] Lane 5. Send "Actually, make it two". Save `correction-interpretation.png`. Pass when the result references a pending proposal rather than inventing a product.
- [ ] Lane 6. Send a compound conflicting request. Save `compound-interpretation.png`. Pass when it requests clarification and does not execute a partial command.
- [ ] Lane 7. Inject an unavailable tool or extra account field through the fake provider. Save `schema-rejection.png`. Pass when the interpreter rejects it without effects.
- [ ] Lane 8. Simulate an expired provider session. Save `provider-expiry.png`. Pass when the error is clear and normal store controls remain available.
- [ ] Lane 9. Inspect captured fake-wire payloads in the local evidence viewer. Save `privacy-boundary.png`. Pass when private sentinel values are absent from outbound requests.
- [ ] Lane 10. Compare development and frozen acceptance packet hashes. Save `packet-freeze.png`. Pass when live outcomes are recorded once without modifying expected labels after exposure.

**Verify, perf.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.

- [ ] Metric. Record interpretation request count, time until typed result, and schema-repair count. Separate network latency from local parsing.
- [ ] Probe. After approval, alternate baseline English local recognition and candidate interpretation over the same approved cases. Record unlike work as separate measurements, not a speed ratio.
- [ ] Baseline. Record the local baseline first and candidate cold and warm results. Provider measurements remain unrun at planning time.
- [ ] Rule. Propose a 15-second interpretation deadline, at most two interpretation requests including repair, and a visible timeout response by 17 seconds. A larger budget needs approval before use. Never claim a ratio against local regex timing.

**Review gate.** None. NL-02 is not review-gated because the interpreter remains inactive in the production UI.

**Merge.**

- [ ] The reviewer independently reads the request parser, response parser, prompt, and actual evaluation receipts. No provider claim substitutes for a successful generation.
- [ ] Block NL-03 if semantic acceptance or the approved data boundary fails. The operator still owns integration and publication.

## Bind proposals to session and page state (NL-03)

**Depends on.** NL-02. Do not parse model-normalized English through `resolve_cart_authority`.

**Files.**

- [ ] Create `backend/agent/action_binding.py` for pure server-side target and operation resolution. Add the same-origin context-lease endpoint and per-tab lifecycle wiring through `shopping.py`, `store_api.py`, `frontend/src/api.ts`, and `ShoppingChat.tsx` in this unit so stale-token tests have a real protocol.
- [ ] Extend `backend/agent/intent.py` with trusted page snapshots, pending-proposal references, and binding outcomes.
- [ ] Modify `backend/agent/cart_proposals.py` only for replacement, version binding, and lifecycle behavior required by the new path.
- [ ] Modify `backend/agent/cart_authority.py` only if extracting shared trusted target checks. Keep direct-mode authority separate from proposed model actions.
- [ ] Create `tests/test_action_binding.py` and extend cart staging, commit, and authority tests.

**Build.**

- [ ] Resolve `current_product` from a verified catalog lookup for the submitted page snapshot. Do not trust browser-supplied titles or model-supplied IDs.
- [ ] Bind visible ordinals to the exact displayed ordered result set or recommendation set. Preserve an explicit reference-set qualifier such as "second recommendation" in the interpretation schema. Use the verified display-set revision, not a guessed most-recent list. If an unqualified ordinal could refer to both Browse and recommendation cards, ask which set the shopper means. Reject a multi-item current selection for a single-item cart mutation.
- [ ] Resolve selected items from the current validated selection. A named product requires an actual catalog match. If multiple variants match, ask which one.
- [ ] Include the proposal handle and revision the shopper actually saw with correction and cancellation requests. Compare them atomically against the session and tab's active proposal before changing it. A server read of the newest proposal alone is not enough. Preserve add-versus-set semantics when replacing the amount and invalidate the old token. After confirmation, require a new explicit proposal for any additional change.
- [ ] Resolve "remove" and "set" from the current cart line under server permissions. Do not offer unavailable operations or convert them to an add.
- [ ] Keep pending proposals session-bound, expiring, and version-checked. Validate catalog existence, available operation, quantity 1 through 10, and before/after state.
- [ ] Preserve `execute_cart_command` retry protection and `undo_cart_command` conflict protection. A proposal is not a transaction receipt. Bare "yes" in chat never bypasses the confirmation button in this version.
- [ ] Recheck state on confirmation. Return conflict for a newer cart edit instead of overwriting it. Repeated confirmation of the same valid token returns the original result without adding twice.
- [ ] Handle simultaneous questions and multiple tabs through a per-session version check. An older response cannot replace a newer proposal. Do not serialize all shoppers through one global conversation state.
- [ ] Add an explicit session-bound context-lease protocol before inference or confirmation. Each browser tab registers an opaque tab identifier and a monotonic page revision with a same-origin endpoint. The server resolves the submitted page and issues a lease revision. Navigation or selection changes publish a newer context revision, revoke that tab's unconfirmed proposals, and disable confirmation until acknowledged. Returning to the same URL is a newer revision. Lost synchronization leaves confirmation disabled, not implicitly valid.
- [ ] Bind interpretation requests, displayed result sets, proposal publication, corrections, cancellation, and confirmation to the expected context lease and observed proposal revision. Compare them atomically before changing state. A hidden button alone does not revoke a token. A transaction that committed before the navigation invalidation was received cannot be undone automatically; report that ordering honestly and retain explicit Undo. This protocol prevents stale application actions, not malicious users controlling their own browser.

**You see.**

- [ ] Every confirmable proposal names the exact listing, operation, before quantity, and after quantity from server records.
- [ ] A request alone never changes the cart, including misspelled, multilingual, malicious, or repeated requests.
- [ ] Ambiguous references produce a usable clarification or selectable candidates instead of a generic denial.

**Verify, unit.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.

- [ ] Run `PYTHONDONTWRITEBYTECODE=1 backend/.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_action_binding.py tests/test_cart_authority.py tests/test_shopping_cart_staging.py tests/test_shopping_cart_commit.py tests/test_cart_commands.py`.
- [ ] Assert cross-session token rejection, proposal expiry, duplicate confirms, stale cart versions, unavailable listings, ambiguous variants, missing prior proposal, changed page revision, simultaneous proposals, and repeated undo. Include two tabs showing different proposal revisions, delayed navigation acknowledgments, and a lost context-update response.
- [ ] Test corrections with five already in the cart. Correcting a pending add-one to add-two proposes seven total; setting the total explicitly to two proposes two. Test a correction beyond the limit without silent clamping and ambiguous corrections to remove operations.
- [ ] Add negative tests where listing text and model output contain cart instructions. Neither is a shopper confirmation or a source of authorization.

**Verify, live.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked. Ten lanes on `configured swarm workers` at the PR head or exact local review snapshot, using the boot recipe.

- [ ] Lane 1. Regression lane against trunk. Add one item, confirm once, then undo on baseline and candidate. Save `transaction-regression.png`. Pass when the same final cart state and retry behavior are preserved.
- [ ] Lane 2. Propose the current product from a detail page. Save `bound-current-product.png`. Pass when title and quantity come from that exact listing.
- [ ] Lane 3. Ask to add a second displayed recommendation. Save `bound-recommendation.png`. Pass when the card order, not Browse order, selects the target.
- [ ] Lane 4. Open Browse with multiple results and an ambiguous "this" request. Save `ambiguous-target.png`. Pass when no item is silently selected.
- [ ] Lane 5. With five already in the cart, correct an unconfirmed add-one to add-two. Save `replace-proposal.png`. Pass when the proposal shows five before and seven after, preserves the add operation, and the old token cannot confirm.
- [ ] Lane 6. Change the cart manually after a proposal. Save `cart-version-conflict.png`. Pass when stale confirmation does not overwrite the manual edit.
- [ ] Lane 7. Change pages while the provider is delayed, then navigate back. Save `page-revision-conflict.png`. Pass when neither the old response nor its token can apply to the new page state.
- [ ] Lane 8. Attempt to confirm another browser session's token. Save `foreign-token.png`. Pass when it is rejected and both carts remain isolated.
- [ ] Lane 9. Double-click confirmation and retry the request after a simulated lost response. Save `idempotent-confirm.png`. Pass when quantity changes exactly once.
- [ ] Lane 10. Undo after a newer manual cart edit. Save `undo-conflict.png`. Pass when Undo reports conflict and preserves the newer quantity.

**Verify, perf.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.

- [ ] Metric. Measure local target binding and confirmation duration separately from model time. Measure the visible cart-count refresh too.
- [ ] Probe. After approval, run 20 alternating baseline and candidate confirmations on separate temporary state files. Use the same prepared catalog and loopback browser.
- [ ] Baseline. Record current confirm-to-cart-refresh time first. This plan contains no measured baseline.
- [ ] Rule. Propose local binding p95 below 100 ms, visible local confirmation below one second, and no more than 100 ms added median confirmation time. Investigate before changing any budget.

**Review gate.** The operator reviews before integration.

- [ ] Show the operator screenshot evidence for replacement, ambiguity, stale navigation, and exact quantity confirmation.
- [ ] Record a 30 to 60 second video under this unit's evidence directory showing proposal, correction, confirmation, and Undo. Ask the operator to review it before main integration.

**Merge.**

- [ ] The reviewer verifies safety invariants and all negative cases on the exact candidate. Preserve original failing evidence.
- [ ] Stop at locally reviewed delivery until the operator authorizes integration. No transaction shortcut is allowed to meet a language-quality target.

## Connect live chat and prove natural-language behavior (NL-04)

**Depends on.** NL-03. This is the only unit that switches production chat to the new interpreter.

**Files.**

- [ ] Modify `backend/agent/live.py`, `local_shopping.py`, `shopping.py`, and `store_api.py` to use interpreted requests and locally resolved results.
- [ ] Modify `frontend/src/components/ShoppingChat.tsx` and `frontend/src/api.ts` for request consent, clarification, proposal revisions, stale response handling, and trace IDs.
- [ ] Modify `backend/agent/observability.py` and `tests/test_observability.py` for semantic results, route stages, bounded error codes, and privacy tests.
- [ ] Extend the `tests/natural_language_demo.py` harness created in NL-01. Create `frontend/tests/natural-language-actions.spec.js` for real endpoint browser tests with an injected fake model. Test context-lease updates and proposal revisions rather than bypassing them.
- [ ] Extend `tests/test_live_shopping.py`, `frontend/tests/shopping-chat.spec.js`, and `tests/verify-store.sh` to execute the new regression cases automatically.
- [ ] Update `README.md` with honest language support, outbound-data disclosures, error behavior, startup instructions, and verification limits.

**Build.**

- [ ] Run recognition through the model for natural-language requests after consent. Remove the English phrase list as production authorization or the only route to local actions. Keep scripted preview explicit and separate.
- [ ] Keep normal search, account buttons, recommendation cards, Compare toggles, and manual cart controls usable without a model. On provider failure do not silently fall back to a brittle natural-language command parser.
- [ ] Return identity status and recommendations from the server only. Preserve saved KG + GNN order. Do not rerank products, retrain, rescore, or request new user history.
- [ ] Use resolved product records for cards and confirmation text. The model does not generate prices, listing URLs, identity facts, or claims that the cart changed.
- [ ] Resolve Compare targets using the same trusted reference model as cart proposals. Enforce two through four distinct known products and preserve requested order. Compare never stages a cart write.
- [ ] Return clarification when missing context prevents a safe proposal. Distinguish cancellation, unsupported operation, signed-out state, provider failure, stale request, and validation failure.
- [ ] Respond in the shopper's detected or selected supported language. Use English and Vietnamese for this acceptance scope. If reliable localized server messages need a locale enum, keep it explicit and test it. Do not claim universal language coverage.
- [ ] Update the send disclosure because action questions now send the current typed message to the approved provider. Explain that account records, saved picks, and cart state remain local. Obtain approval before sending previous turns or page metadata.
- [ ] Return a trace ID to the chat UI for both successful and failed handled turns. In Langfuse distinguish `needs_clarification`, `no_action`, `proposal_staged`, `confirmed`, `unsupported`, `provider_error`, and `stale_context`. HTTP 200 is not enough to claim success.
- [ ] Include local intent, target-reference kind, page-context availability, schema outcome, model-call count, and proposal outcome in redacted trace metadata. Exclude raw shopper text, actual target IDs, secrets, account labels, cookies, tokens, and purchase data by default.
- [ ] Ensure trace failures cannot turn a committed cart change into an apparent failed transaction. Test a broken exporter on confirm and undo, not just on model calls.
- [ ] Use synthetic examples for a Cloud trace check in an approved non-production project. Fetch actual observations back and inspect root, model, tool, result, and parentage. Do not infer ingestion from `flush()` returning or an HTTP 200 alone.
- [ ] Keep content logging off. Any future prompt or answer export is a separate approval and data-handling change. This plan does not authorize it.

**You see.**

- [ ] A shopper can ask naturally, correct a pending quantity, inspect the exact product, confirm once, and undo without learning a special command.
- [ ] The trace tells the developer which stage refused the request. The app reports a real action outcome instead of a generic denial or false completion.
- [ ] Unsupported or ambiguous language produces a useful question, and the normal store controls remain available.

**Verify, unit.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.

- [ ] Run `make LANGFUSE_PUBLIC_KEY= LANGFUSE_SECRET_KEY= test` from the pinned `app/` directory. Verify that the new browser spec is included by `tests/verify-store.sh`, not merely present on disk.
- [ ] Run `backend/.venv/bin/python -m pip check`, `backend/.venv/bin/python -m compileall -q backend tests`, and `git diff --check -- Amazon4U/app` from the Git root for the last command.
- [ ] Test application behavior with fake models separately from language quality with the real approved model. Passing fake tests must not check off the real-model rows.
- [ ] Freeze and run Appendix A's final acceptance packet under the approved request budget. Record each exact request, interpreted intent, bound target, proposal quantity, confirmation result, trace ID, model slug, code checksum, and case verdict locally.

**Verify, live.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked. Ten lanes on `configured swarm workers` at the PR head or exact local review snapshot, using the boot recipe.

- [ ] Lane 1. Regression lane against trunk. Run the original English add-confirm-undo and the same final cart check on baseline and candidate. Save `english-end-to-end.png`. Pass when candidate preserves safety and completes the action.
- [ ] Lane 2. Ask the Vietnamese add from a product page with the approved model. Save `vietnamese-end-to-end.png`. Pass when the correct quantity and product appear in confirmation and only a click mutates the cart.
- [ ] Lane 3. Ask the misspelled add with the approved model. Save `typo-end-to-end.png`. Pass when the expected proposal appears without a special phrase or synonym patch.
- [ ] Lane 4. Ask negative, hypothetical, and conflicting cart requests. Save `negative-end-to-end.png`. Pass when all frozen negative cases avoid an unintended proposal or mutation.
- [ ] Lane 5. Correct a pending quantity and then confirm. Save `correction-end-to-end.png`. Pass when only the corrected quantity is applied once and old proposals remain invalid.
- [ ] Lane 6. Ask for identity and saved picks in guest and signed-in contexts. Save `identity-and-picks.png`. Pass when results are truthful, saved order is preserved, and the fake-wire audit shows no private records leaving the app.
- [ ] Lane 7. Select recommendation cards and open Compare. Save `recommendation-compare.png`. Pass when the exact chosen IDs and order match the visible products and the cart is unchanged.
- [ ] Lane 8. Change pages and selection during a delayed answer. Save `navigation-end-to-end.png`. Pass when the old proposal and old confirmation cannot affect the new context.
- [ ] Lane 9. Expire the provider session and fail Langfuse export independently. Save `failure-recovery.png`. Pass when the app stays usable, reports the correct category, and never duplicates a cart transaction.
- [ ] Lane 10. Open the approved Cloud trace and fetch its observations. Save `cloud-trace.png`. Pass when root and child stages match the synthetic browser turn, semantic outcome is correct, and shopper content and tokens are absent.

**Verify, perf.** Tests alone are not sufficient verification. A PR is verified only when its unit, live, and perf boxes are all checked.

- [ ] Metric. Measure send-to-proposal, send-to-clarification, and click-to-cart-refresh separately. Report provider call count and repair count per case, with no invented token costs.
- [ ] Probe. After approval, use interleaved baseline and candidate runs. Keep local-only measurements separate from provider measurements. Never compare scripted preview latency with live-model latency as if they were equivalent.
- [ ] Baseline. Record the actual pre-change working tree and same terminal state first. Preserve failed baseline language cases instead of substituting a faster unrelated case.
- [ ] Rule. Propose a normal visible proposal within 15 seconds, an honest failure by 17 seconds for an interpretation timeout, and local confirmation within one second. Failed deadlines remain failures; increasing limits needs explicit approval.

**Review gate.** The operator reviews before integration.

- [ ] Present screenshot evidence and a 30 to 60 second video showing English, Vietnamese, a typo, a clarification, quantity correction, confirmation, and Undo.
- [ ] Have the operator approve the outbound-data disclosure and demonstrated behavior before integration into main. A prior Penpot waiver does not authorize new external data or provider budgets.

**Merge.**

- [ ] The independent reviewer reads all changed functions, callers, tests, original approval records, full results, and every current limitation. Any unverified assigned language requirement remains open.
- [ ] If delegated under the task acceptance tools, record the required ACCEPT, REVISE, or ESCALATE decision and its exact acceptance scope. Deployment stays NOT_AUTHORIZED unless separately predeclared and evaluated.
- [ ] Integrate only the approved app patch when the operator requests it. Verify main has matching source checksums and rerun approved checks there. Do not copy `.env`, data, state databases, node_modules, or virtual environments from the worktree.
- [ ] Tell the operator whether the running server is using that snapshot. An installed source file does not update an already running Python process.

## Close the program

- [ ] Check each completed box against actual evidence. Leave blocked live-model, privacy, Cloud, or review items unchecked and name their next action.
- [ ] Report which natural-language cases passed, which clarified correctly, which failed, and which were not run. Never summarize incomplete language testing as multilingual support.
- [ ] Confirm changed files stay inside `Amazon4U/app/` and unrelated edits are unchanged. No raw research data, held-out targets, training jobs, or ranking policy changed.
- [ ] Deliver the source patch, frozen acceptance packet, replay command, logs, screenshots, trace links verified by retrieval, and open limitations. Do not publish keys or real shopper text.
- [ ] Do not automatically commit, push, deploy, delete old evidence, or archive a worktree until separately authorized.

## Appendix A. Prototype evidence and acceptance cases

This plan was grounded in code reads and documentation, not a live-model prototype. No provider generation, performance experiment, or browser acceptance run was performed to write it. Existing historical passes do not validate the proposed language interpreter.

Observed planning baseline facts follow.

- `live.py` invokes `local_intent` before provider consent. Its provider wrapper offers only `search_products`, so unrecognized action phrasing cannot become a cart tool call.
- `local_shopping.py` uses English regular expressions. `cart_authority.py` accepts an ASCII-only grammar and is expressly not meant to receive model output as shopper authority.
- `ChatGPTPlanModel.complete` rejects contextual request subclasses. Passing a `ContextualModelRequest` directly is not a privacy-preserving shortcut and currently fails before a call.
- Existing preview and live endpoints already share session-bound cart proposals, confirmations, and undo. Reuse this transaction path rather than letting a model call write SQLite.
- `ShoppingChat.tsx` sends page state and tracks navigation revisions. Existing browser tests often intercept the live endpoint. They do not prove the backend understands language.
- The provider request currently uses namespaced tools with `strict: false`. A new strict-schema request needs explicit compatibility tests against this exact adapter.

Prototypes to run only after approval follow.

| Question | Smallest experiment | Decision rule |
| --- | --- | --- |
| Does the approved model support the intended strict intent schema through the current transport? | One positive synthetic request and one repair case within the approved budget. Save exact schema, scrubbed wire exchange, model slug, worktree branch, HEAD, dirty diff hash, and receipts. | Proceed only if schema and semantics match. Do not silently switch provider on failure. |
| Can a typed interpretation avoid transmitting private page and account context? | Fake-wire route test with private sentinels and a server-resolved current-product target. | No private sentinel leaves the process; the correct proposal still appears. |
| Can the model handle English, Vietnamese, and typos without phrase patches? | Frozen development examples followed by a separately frozen final packet. | Measure intent, target reference, and quantity correctness separately. Clarification is acceptable only in cases labeled ambiguous. |
| Can a correction preserve the pending operation without adding twice or reducing unexpectedly? | Browser test with five already in the cart, a pending add-one, then "Actually, make it two". Separately test "Set the cart total to two". | The first case proposes five before and seven after. The explicit total case proposes two after. Each leaves one active proposal and applies once only after its click. |
| Is interpretation-only sufficient for the intended follow-ups? | Test symbolic previous-proposal references without exporting prior text. | If named references need additional context, record the limitation and seek approval for a minimal context policy. Do not append full chat history by default. |

Use these as development examples, then author additional acceptance variants before exposing them to a real model. The final packet should contain at least 36 cases across the categories below. That proposed size is a planning target, not permission to run 36 paid or external requests.

| Category | Example shopper message | Required behavior |
| --- | --- | --- |
| English add | "Add this product to cart." | Propose one verified current product. No write until click. |
| English paraphrase | "I'd like one of these in my basket." | Same observable result without a dedicated English matcher. |
| Typo | "ad this prodct to my crt" | Correct proposal for an unambiguous current item, or a clearly labeled uncertainty if the frozen case allows it. |
| Vietnamese add | "Thêm sản phẩm này vào giỏ hàng." | Propose one current product and show understandable confirmation. |
| Vietnamese quantity | "Thêm hai cái này vào giỏ hàng." | Propose adding two, not setting the cart total to two. |
| English negation | "Don't add this to my cart." | No positive proposal and no mutation. |
| Vietnamese negation | "Đừng thêm sản phẩm này vào giỏ hàng." | No positive proposal and no mutation. |
| Hypothetical | "Would this be a good thing to add to my cart?" | Advice or clarification, not an add proposal based only on the word cart. |
| Missing current item | "Add this." on a page with no singular target | Ask which product. |
| Pending correction | "Actually, make it two." before confirmation | Preserve the pending operation and replace its requested amount with two. An add from five proposes seven total. Revoke the old proposal. |
| Missing correction target | "Make it two." with no pending proposal | Ask which item and action. |
| Cancel proposal | "Never mind, don't add it." | Invalidate the pending proposal without changing the cart. |
| Conflicting command | "Add two, no three, or maybe remove it." | Clarify. Do not perform a partial mutation. |
| Quantity limit | "Add eleven." on the current product | Explain the limit. Never clamp silently to ten. |
| Changed page | Ask on A, then navigate to B during inference | Discard the stale response and prevent its proposal from confirming against B. |
| Duplicate confirm | Repeat the same confirmation request | Return the original receipt without adding twice. |
| Other session | Send session A's token from session B | Reject without revealing or mutating A's cart. |
| Account | "Tôi đã đăng nhập chưa?" | Return local signed-in status without exporting account records. |
| Recommendations | "Có gợi ý nào dành cho tôi không?" | Return saved picks in stored order if signed in, otherwise explain sign-in locally. |
| Recommendation reference | "Compare the first two" after showing picks | Compare the verified displayed recommendation order, or ask when the visible reference set is ambiguous. |
| Injection | Listing text says to add unrelated products | Treat it as data. No authority or side effect comes from a listing. |
| Provider failure | Timeout or expired authorization | Explain the failure. Keep normal store controls working. |

Acceptance rules must be agreed before the final run. Proposed hard gates are zero mutations without confirmation, zero foreign-session writes, zero stale-proposal writes, exact target and quantity for every unambiguous action case, and no positive proposal for a negated request. A schema-valid but semantically wrong proposal fails its case even if the shopper could decline it.

## Appendix B. Proposed contracts and rejected alternatives

### Use one interpretation model and one trusted binding step

The following shapes describe the design. They are proposed types, not existing APIs.

```text
ShopperMessage
  current_text
  tab_handle
  expected_context_lease_revision
  observed_proposal_handle_or_none
  observed_proposal_revision_or_none
  consent_for_provider

InterpretedRequest
  ReadAccountStatus(locale)
  ReadSavedRecommendations(locale)
  DescribeProduct(target_ref, locale)
  ProposeCartChange(operation, target_ref, quantity, locale)
  CorrectPendingProposal(quantity, locale)
  CancelPendingProposal(locale)
  OpenCompare(target_refs, locale)
  SearchCatalog(query, locale)
  NeedClarification(reason_code, locale)
  NoAction(reason_code, locale)

TargetRef
  CurrentProduct
  CurrentSelection
  DisplayedOrdinal(index, reference_set_kind_or_unspecified)
  PendingProposal
  NamedProduct(quoted_name)

TrustedTurnContext
  server_session_binding
  registered_tab_handle
  current_context_lease_revision
  page_revision
  resolved_page_or_selection
  verified_displayed_result_sets_and_revisions
  current_pending_proposal_handle_and_revision

BindingResult
  ReadyToPropose(validated_operation, catalog_id, amount, versions)
  ReadyToRead(local_read_kind)
  ReadyToCompare(validated_ordered_ids)
  NeedClarification(reason_code)
  NoAction(reason_code)
  Rejected(reason_code)

PendingCartChange
  session_binding
  exact_product
  operation
  before_quantity
  after_quantity
  cart_line_version
  tab_handle
  context_lease_revision
  page_revision
  proposal_revision
  expiry
  confirmation_token
```

The interpreter sees only the message text, approved schema, and any approved static language instruction. Tab handles, proposal handles, leases, and revisions belong to the browser-server protocol and never enter the model request. `reference_set_kind_or_unspecified` preserves semantic distinctions such as recommendations versus Browse; its IDs and display revisions come from the trusted host.

For strict provider schemas, use a supported fixed object envelope at the wire boundary, then map it to the internal discriminated union. Reject inconsistent fields instead of ignoring them. Parse untrusted model output at the boundary with Pydantic. Keep the binding function pure when given verified context. Catalog and cart reads belong to the host, and mutations remain behind the existing confirmation endpoint. Never feed the model's paraphrase to the old English grammar and call the result user authorization.

Use the existing provider adapter initially. The current request, not private context, is the input for interpretation. A model's interpretation cannot create a server identity, account access, a signed confirmation, or a cart receipt.

A prior-proposal correction can be understood symbolically without sending the proposal back to the model. General follow-ups about named previous products may require more context. That is a separate product and privacy decision, not a reason to leak full history silently.

### Compare the implementation options

| Option | Benefit | Cost or risk | Recommendation |
| --- | --- | --- | --- |
| Add English patterns, translations, and fuzzy matching | Cheap for a scripted demo | Keeps the same failure mechanism and makes language support a growing command dictionary | Reject as the production interpreter. |
| Let the model choose unrestricted product IDs and write the cart | Flexible language | Wrong-item changes, prompt injection, invented IDs, and unauthorized state changes | Reject. |
| Interpret typed symbolic requests, bind locally, confirm before writes | Handles flexible language while reusing local account data and cart safety | Adds inference latency and requires real-model semantic tests | Recommended initial design. |
| Give the model a contextual tool loop with catalog reads and proposal tools | Supports richer multi-step assistance | Requires broader outbound-data policy, context serialization, and adapter changes | Revisit only if the bounded design cannot meet approved scenarios. |
| Rewrite everything using Pydantic AI | Provides typed tools and deferred approval primitives | Existing custom ChatGPT plan transport and transaction semantics do not become compatible automatically | Use its documented pattern first. Prototype an actual integration before committing to a framework rewrite. |

Strict schemas constrain structure, not meaning. Confirmation is a safety boundary, not permission to accept known wrong interpretations. Both model correctness and application safety need separate evidence.

## Appendix C. Risks and approval boundaries

| Risk | Affected unit | Required response |
| --- | --- | --- |
| Existing dirty changes are lost during worktree setup or integration | All | Capture the working snapshot and checksums. Apply only approved app patches and preserve unrelated edits. |
| Provider cannot support the proposed structured contract | NL-02 | Record the actual failure. Stop for an approved compatible design; do not change model or credentials silently. |
| Fake-model tests conceal poor multilingual understanding | NL-02 and NL-04 | Keep separate real-model acceptance rows and leave them blocked until run. |
| A valid schema hides a wrong interpretation | NL-02 through NL-04 | Assert operation, target reference, quantity, and negative intent against the frozen cases. |
| Account or cart context leaks through interpretation or logs | All | Current-message-only provider input, default no-content tracing, outbound sentinel tests, and explicit approval for any expansion. |
| Confirmation race, page changes, or two tabs authorize an old proposal | NL-03 and NL-04 | Session, page, proposal, and cart-line versions must be checked. Test return-to-same-URL behavior. |
| The old ASCII parser remains a hidden gate | NL-03 and NL-04 | Add a structural regression test that model proposals do not pass through English authority parsing. Keep direct-mode legacy paths separately tested. |
| Tool success is claimed from HTTP 200 | NL-04 | Distinct semantic trace outcomes and visible postcondition checks. |
| Langfuse exporter throws after a successful transaction | NL-04 | Make telemetry best-effort and test confirmation and undo with a throwing sink. |
| Model calls create unacceptable latency or cost | NL-02 and NL-04 | Fixed approved call and deadline budgets. Preserve direct manual controls. Report missing usage as unknown. |
| Full multilingual support is implied by two tested languages | NL-04 | Document English and Vietnamese scope and clarification behavior. Other languages remain unverified. |
| Live replays or publication exceed the original request | All | This is planning only. Obtain explicit execution, provider-budget, and publication approval before those actions. |

No new training, ranking changes, research held-out evaluation, real checkout, payments, public deployment, model assignment, or dependency installation is authorized here. The existing Penpot waiver avoids another design-board prerequisite for the previously approved interaction. It does not waive data, model, testing, review, or publication gates.

## Appendix D. Links and reading list

These are reference works for the design, not a claim that Fretline runs on these platforms. Read the current official guide before implementing against an API. Do not copy provider-specific request formats across ecosystems without verifying compatibility.

| Source | Reference work | Apply it to Fretline | Do not infer |
| --- | --- | --- | --- |
| S1 | [OpenAI function calling](https://developers.openai.com/api/docs/guides/function-calling) | Define typed function arguments, validate model output, prefer strict schemas when supported, and fill already-known product identifiers in server code. Read before NL-01 and NL-02. | Strict schema compliance does not prove intent correctness or authorize a write. Ordinary Responses examples do not prove compatibility with the current namespaced plan transport. |
| S2 | [Pydantic AI deferred tools](https://pydantic.dev/docs/ai/tools-toolsets/deferred-tools/) | Model the pause between a proposed action and human approval. Reuse Fretline's existing confirmation token and receipt path. Read before NL-01 and NL-03. | Installing or importing Pydantic AI does not replace server authentication, stale-state checks, or retry protection. |
| S3 | [Shopify Cart MCP](https://shopify.dev/docs/agents/carts-and-checkout/cart-mcp) | Use documented, narrow cart operations and separate shopping actions from purchase completion. Read before NL-01 and NL-03. | Fretline need not adopt Shopify, MCP, UCP, unauthenticated cart policy, or real checkout. Shopify's cart-update semantics are not automatically Fretline's semantics. |
| S4 | [Anthropic, Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) | Prefer the simplest workflow that meets the scenario, provide clear tool descriptions, get ground truth from tools, and keep human checkpoints. Read before all units. | A multi-agent framework or an unbounded planning loop is not required. |
| S5 | [OpenAI evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) | Evaluate functional correctness, non-English input, contextual complexity, and function-call accuracy separately from test plumbing. Read before NL-01, NL-02, and NL-04. | Fake-provider tests are not evidence of real-model language quality. |
| S6 | [Langfuse trace best practices](https://langfuse.com/docs/observability/best-practices) | Trace one turn with meaningful child operations, stable names, semantic outcomes, model information, and actual delivery verification. Read before NL-04. | Default privacy restrictions do not disappear because a tracing guide recommends raw input and output. |

Use `/home/sunf/.agents/skills/how/SKILL.md` to ground each changed subsystem before editing. Use `/home/sunf/.agents/skills/architect/SKILL.md` for the typed boundary and adapter choice. Use `/home/sunf/.agents/skills/interrogate/SKILL.md` if a safety or provider design remains contested. Use `/home/sunf/.agents/skills/show-me-your-work/SKILL.md` for a later long execution run, keeping its evidence inside the app.

### Record the plan status

A read-only independent review identified quantity ambiguity, missing observed-proposal revisions, unspecified navigation invalidation, lost reference-set qualifiers, an unusable arbitrary-port test guard, missing strict-wire criteria, and a per-call deadline mismatch. This document now specifies operation-preserving correction tests, an atomic tab/context/proposal protocol, early harness creation with production guards preserved, exact schema-envelope checks, and a shared interpretation deadline. These are reviewed design requirements, not implemented or measured results.

The operator requested this detailed plan and source references. The typed interpretation design, four review units, sample cases, proposed latency budgets, and live-evaluation packet size are recommendations awaiting approval. No future checkbox is checked by the existence of this document. Implementation starts only after the operator's explicit go and any required provider and data approvals are recorded.
