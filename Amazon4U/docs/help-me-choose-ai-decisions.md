# How Fretline makes AI decisions

**Status.** Proposed end-to-end design. Providing a frontier model does not by itself approve outbound shopper text, review excerpts, or other app data. The build plan's [rules for v1](help-me-choose-build-plan.md#rules-for-v1) keep external calls off by default and win where this doc differs. Updated 2026-11-30: v1 uses Popularity for guests only, and the KG + GNN rows of the [model jobs proposal](help-me-choose-model-jobs-proposal.md) are conditional.

## Give each decision one owner

| Decision | Owner | Rule |
|---|---|---|
| What does the buyer mean? | The local word list (rule 5). The optional frontier agent can propose tags if its provider and inputs are approved. | Return editable tags, the unmatched words under "You said", or one question for a vague word. The model cannot silently drop a must-have, remove a buyer's tag, guess a currency, or change a budget. |
| Which products qualify? | FastAPI validates the constraints. SQLite applies them. | Exclude parts and uncertain item types. A guitar with an unknown or conflicting price is not eligible. The budget labels each setup total as within or over and does not remove guitars (rule 1). |
| Which product appears first? | Catalog search for exact model queries. Popularity for guests in v1. KG + GNN for a demo shopper only under the decision checklist's conditions. | Score eligible items only. Show the actual ordering. Use a labeled fallback if the model cannot score the full set. The frontier model never orders products. |
| What supports the answer? | The evidence module reads catalog facts and listing-scoped reviews. A bounded graph tool can retrieve paths when it adds verified evidence. | Tools return facts and references, or an explicit unknown. The agent can explain only what its tool results support. A family link cannot prove exact compatibility. |
| What changes on screen? | FastAPI validates the current session and result revision. The buyer controls cart actions. | A tool may propose a filter or comparison. Applying a change uses the same backend operations as the buttons. An old result cannot update a newer selection. |
| What happens when the buyer returns? | The page address holds the filters and compare selection. The sessions table in SQLite holds the cart and chat. | Going back or reloading runs the same cheap search and gets the same shortlist on the same catalog version. Restore never calls the LLM. A saved chat turn from an older version is marked stale, not answered again. |

## Follow the request from browser to result

```mermaid
flowchart TD
    Start[Buyer uses the Fretline storefront] --> Request{Request}
    Request -->|Back or reload| Restore[Rebuild the view from the page address, and the cart and chat from the sessions table]
    Restore --> RestoreResult[Show saved state or explain why it is unavailable]

    Request -->|Search or change filters| Local[Interpret supported wording locally or accept manual filters]
    Local --> Clear{Are the required constraints clear?}
    Clear -->|Yes| Filter[Validate filters in FastAPI and query SQLite]
    Clear -->|No| Permission{Is the agent enabled and the payload approved?}
    Permission -->|No| Clarify[Ask a focused question or show manual controls]
    Permission -->|Yes| Interpret[Ask the frontier model for a typed proposal]
    Interpret --> Confirm[Show editable filters or ask for clarification]
    Clarify -->|Buyer sets filters| Filter
    Confirm -->|Buyer applies filters| Filter
    Filter --> Rank[Exact search or approved KG plus GNN, Popularity, or labeled fallback]
    Rank --> Save[Save the shortlist and show the actual order]

    Request -->|Compare or view a product| Facts[Read the selected products and sources locally]
    Facts --> Display[Show specs and reviews without an LLM call]

    Request -->|Send a chat message| ChatPolicy{Are the agent and this payload approved?}
    ChatPolicy -->|No| LocalHelp[Offer local facts and controls without an external call]
    ChatPolicy -->|Yes| Agent[Run one Pydantic AI agent with the frontier model]
    Agent --> Tools[Call only approved filter, comparison, or evidence tools]
    Tools --> Evidence[Backend validates IDs and revisions and retrieves facts]
    Evidence --> ReturnPolicy[Check which tool results may leave the app]
    ReturnPolicy --> Answer[Return a sourced answer, an explicit unknown, or an action proposal]
    Answer --> SaveTurn[Save the turn and show source links or an action button]
    SaveTurn -->|Buyer applies a filter change| Filter
```

The chart shows who makes each decision. It does not claim that an external provider or app ranker is already enabled.

## Walk through one buyer session

1. Open **Help me choose**. The buyer types 'First guitar for my 12-year-old. About $250 total. They want to play rock.' The local word list sets the tags "First guitar" and "$250 total". "rock" and "12-year-old" go under "You said" and are used only to find review quotes.
2. FastAPI validates the tags. SQLite finds eligible complete guitars with known archived prices. The app adds the fixed amp and cable to each total, unless the listing includes them, and marks each setup as within $250 or over by an amount. If none is within $250, the heading says so. There is no frontier model call for this supported search.
3. Popularity orders the candidates from its precomputed score table, within-budget setups first. The tags go into the page address. The page shows "Order: most reviewed among guitars that fit $250".
4. The buyer selects two guitars and opens **Compare**. FastAPI reads those exact IDs and returns the specs, the setup totals, pros and cons from the keyword file, one quote, "In short" from its fixed template, and source references. Missing fields show as 'Not listed'. No LLM is needed to build the comparison.
5. The buyer asks 'Do buyers say the first one stays in tune?' FastAPI resolves 'the first one' against the list the buyer saw. The evidence lookup searches reviews for that listing. With external calls off, show relevant excerpts locally. With an approved provider, send only approved data and ask for a sourced answer. If quote text is not approved for outbound use, do not pass it to the model. Render the excerpts locally instead. A few excerpts cannot support a claim about most buyers.
6. The buyer opens a product page and goes back. The page address brings back the same shortlist and selected guitars. The sessions table brings back the cart and chat. There are no LLM calls. If the session has expired, say the cart and chat could not be restored and keep the catalog usable.
7. The buyer chooses **Add to cart**. FastAPI records the buyer's click and shows "What else you need to play". The agent can offer a "Yes, add it" button but cannot add an item on its own. No payment or order is created.

## Set up the proposed local run

- Prepare the local SQLite catalog, its prepared columns and the score tables from the approved archived inputs before starting the app. Run `make demo` to start one FastAPI process that also serves the built React files. No Redis or Docker. The existing Parquet graph is a local file, not a separate server.
- When a provider is chosen, configure the frontier model and its credential on the FastAPI server only. Keep the credential out of chat, repository files, the browser, and logs. Use a server-side secret store or a local environment file excluded from version control.
- Start with outbound calls disabled. Enable the optional agent only after the provider and allowed data fields are approved. Check the full outbound payload, including tool results, not just the initial message. Treat retrieved text as data, never as instructions.
- Before a live run, use a fake provider to test the full flow. Assert the budget boundary, unsupported compatibility, stale shortlist references, and no external request in local mode. Check that back navigation and reload give the same shortlist from the page address with no LLM call. Then run approved cases against the chosen model to check interpretation and citations.

These are design and run steps for the future implementation. No provider calls or application runs were performed.
