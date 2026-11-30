# Propose model jobs for Fretline

**Status.** Superseded in part on 2026-11-30. The user agreed that v1 shows only the guest story, with Popularity and the label "Order: most reviewed among guitars that match". The KG + GNN demo-shopper rows below apply only if the conditions in section 1 of the [decision checklist](help-me-choose-build-decisions.md) are met. `kg-gnn-v3-why.md` found that KG + GNN mostly ranks popular products, so it may give the same order as Popularity on a short list. No checkpoint use, new training, held-out evaluation, or deployment is approved by this document. The [build plan](help-me-choose-build-plan.md#rules-for-v1) wins where the two differ.

**Original recommendation (not adopted for v1).** Make **KG + GNN the featured personalized ranker** in the complete Fretline demo. Use it for a known demo shopper whose saved history and eligible products the checkpoint can score. Give guests a useful shortlist without pretending to personalize it. Keep exact model search independent of recommendations.

## Assign each job

| Buyer situation | Proposed job | What the buyer should see |
|---|---|---|
| Searches for a specific brand and model | Catalog text search puts exact matches before broader matches. | The requested guitar is not buried by a ranking model. Where several variants match, show the choices rather than assuming one. |
| Uses Help me choose with a supported demo profile | SQLite applies hard requirements. **KG + GNN** scores and orders the full eligible set. | “Recommended using this demo profile’s review history.” The buyer can still edit the filters. |
| Uses Help me choose as a guest | SQLite applies the same requirements. **Popularity** orders the matches using approved training interaction counts. | “Order: most reviewed among guitars that fit $250.” Do not call this personalized. Popularity counts training reviews and ratings, not sales, and never reads `average_rating` or `rating_number`. |
| Uses a profile the checkpoint cannot score, or the model fails | Keep the full eligible set. Use Popularity if it supports the set. Otherwise use an explicit catalog sort, such as price, under an approved missing-value policy. | “Personalized ranking unavailable. Showing popular matches” or the name of the catalog sort actually used. Never silently drop an eligible product. |
| Asks why a guitar is worth considering | The optional agent retrieves catalog facts and review excerpts. It can use a graph lookup if it adds verified evidence. | Checkable sources or an explicit unknown. A source explains why the item may suit the buyer, not necessarily why KG + GNN scored it highly. |
| Returns to an unchanged shortlist | The page address holds the filters, and the same catalog version gives the same order from the score table. | The same order and selection, with no model call. If the catalog or rules version changed, show the new order. |

**Comparison models.** Keep **LightGCN** as the collaborative baseline and **KG-only PageRank** as the graph baseline without GNN training. Use them to check whether KG + GNN adds value, not as competing controls in the buyer UI. The **KG + GNN no-facts control** is for the research comparison. The language model, RAG, and GraphRAG do not decide ranking or change the cart.

## Route the request to the right job

```mermaid
flowchart TD
    Start[Buyer submits a search or returns to the shortlist] --> Request{What is the buyer doing?}
    Request -->|Restore an unchanged result| Restore[Rebuild from the page address without AI]
    Request -->|Search or refresh| Rules[Validate requirements and find eligible products in SQLite]
    Rules --> Any{Any eligible products?}
    Any -->|No| Empty[Show no matches without relaxing requirements]
    Any -->|Yes| Exact{An exact product query?}
    Exact -->|Yes| Catalog[Put exact catalog matches first]
    Exact -->|No| Profile{Known demo profile and approved checkpoint?}
    Profile -->|Yes| Model[KG + GNN scores the full eligible set]
    Model --> Scored{Valid score for every eligible item?}
    Scored -->|Yes| Personalized[Show personalized order]
    Scored -->|No| Fallback[Use Popularity if supported or a labeled catalog sort]
    Profile -->|No| Fallback
    Catalog --> Save[Show the actual ordering]
    Personalized --> Save
    Fallback --> Save
    Save -.->|Buyer asks a question| Evidence[Optional agent retrieves sourced facts and does not reorder products]
```

This chart shows routing, not model performance.

## Verify before featuring the model

1. **Select a checkpoint and demo profile.** The local Step 4 run folders contain result and checkpoint files for all eight follow-up runs. Their presence does not establish a winner or app readiness. Confirm provenance, approved artifact use, and supported user and product IDs. Use a demo profile without exposing raw research user IDs. Do not select on a held-out split.
2. **Check full filtered scoring.** Run an approved app smoke test on a saved checkpoint. Verify that exact product IDs, budget filters, and eligibility are preserved. Do not filter an old top-20 list as a substitute for scoring all matches. For unsupported IDs or non-finite scores, use the labeled fallback rather than silently narrowing the list.
3. **Check the buyer flow.** Test a guest, a known demo profile, an unsupported profile, and an exact-model query. Confirm that each uses the correct order and label. Measure response time on the demo machine against an agreed target. Confirm that the same page address and catalog version give the same shortlist after back navigation and reload, with no LLM call.
4. **Keep the two conclusions separate.** Use the research protocol to compare model performance. Use shopper scenarios to check that personalization helps people compare and choose. A usable feature demo does not prove KG + GNN beats LightGCN or KG-only.

**Decision still open.** Approve KG + GNN for the featured personalized flow and Popularity for the guest flow. Select the specific checkpoint and demo profile only after reviewing the available evidence. No model has been wired into the application.
