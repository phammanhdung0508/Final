# Fretline software design diagrams

**Status.** Proposed design, updated 2026-11-30 for the final Penpot design, the build plan's [rules for v1](help-me-choose-build-plan.md#rules-for-v1) and its agreed [architecture](help-me-choose-build-plan.md#architecture) (SQLite instead of Redis, one process). These diagrams describe the [Help me choose build plan](help-me-choose-build-plan.md), not a running application. v1 is desktop only. The only use-case actor is the buyer. The cart is a demo cart. It does not place an order or take a payment.

Open this file in a Markdown viewer that supports Mermaid. Each diagram answers a different question.

## 1. Sequence diagram

**What talks to what?** A buyer describes a first guitar with a $250 total budget, asks an optional question, opens a product, and returns to the same shortlist.

```mermaid
sequenceDiagram
    actor Buyer
    participant Web as React storefront
    participant API as FastAPI
    participant Rules as Rules module
    participant Catalog as Catalog SQLite, read-only
    participant State as Sessions table in app-state SQLite
    participant AI as Pydantic AI and LLM, off by default
    participant Graph as Existing v3 graph facts

    Buyer->>Web: Type needs with a $250 total budget
    Web->>API: Send the text
    API->>Rules: Turn known words into tags with the local word list
    Rules-->>API: Tags and the words under You said
    API-->>Web: Show the tags
    Web->>Web: Put the tags in the page address
    Web->>API: Search with the tags from the address
    API->>Rules: Validate filters and search
    API->>Catalog: Read eligible guitars with precomputed totals and scores
    Catalog-->>API: Prepared rows
    API->>Rules: Pass the rows and tags
    Rules->>Rules: Mark within or over $250, add sound lines, keep the top 4 within budget by score, fill from the least over
    Rules-->>API: Shortlist with result revision and versions
    API-->>Web: Return the shortlist and evidence references
    Web-->>Buyer: Show the guitars

    opt Buyer sends a new message
        Buyer->>Web: Ask about a product or relationship
        Web->>API: Send message, page address and result revision
        API->>State: Read cart and earlier chat turns
        API->>AI: Run agent with approved tools
        alt Catalog fact or review question
            AI->>API: Request product evidence
            API->>Rules: Look up facts or review excerpts
            API->>Catalog: Read facts and reviews
            Catalog-->>API: Evidence and source references
            API->>Rules: Check the evidence supports the claim
        else Relationship question with graph tool enabled
            AI->>API: Request a relationship for two product IDs
            API->>Graph: Run a fixed, bounded relationship lookup
            Graph-->>API: Sourced path or no supported path
        end
        API-->>AI: Return tool result
        AI-->>API: Return answer based on the evidence
        API->>State: Save the turn and evidence references
        API-->>Web: Return answer and source links
    end

    Buyer->>Web: Open a guitar, then go back or reload
    Web->>API: Search again with the same page address
    API->>Rules: Same filters on the same catalog version
    Rules-->>API: Same shortlist
    API->>State: Read cart and chat by session ID
    alt Session found
        State-->>API: Cart and chat
        API-->>Web: Same shortlist, cart and chat
        Note over API,AI: Restore never calls the LLM
    else Session missing or expired
        API-->>Web: Shortlist from the address, and a note that the cart and chat could not be restored
    end
```

## 2. Activity diagram

**What does the buyer do?** Follow the main shopping path. Chat is optional and the buyer chooses what enters the cart.

```mermaid
flowchart TD
    Start((Start)) --> Browse[Open electric guitar catalog]
    Browse --> Entry{How does the buyer start?}
    Entry -->|Known model| Exact[Enter brand or model]
    Entry -->|Needs help| Needs[Open Help me choose and describe needs or set filters]
    Needs --> Vague{Any vague words?}
    Vague -->|Yes| Question[Answer one question with buttons]
    Question --> Search
    Vague -->|No| Search
    Exact --> Search[Search the catalog]
    Search --> Results{How many matching guitars?}
    Results -->|None| Empty[Pick a one-click fix or edit the request]
    Empty --> Search
    Results -->|One| Close[See the match and close matches]
    Close --> List
    Results -->|Two or more| List[Review the shortlist with totals to start playing]
    List --> Action{What does the buyer want to do?}
    Action -->|Adjust needs| Needs
    Action -->|Ask a question| Ask[Open chat and send a question]
    Ask --> Read[Read the answer and open a source if useful]
    Read --> List
    Action -->|Compare| Select[Select two to four guitars]
    Select --> Compare[Compare the selected guitars]
    Compare --> Decide{Choose a guitar?}
    Decide -->|Add from Compare| Cart
    Decide -->|Not yet| List
    Decide -->|Yes| Product[Open the product page]
    Action -->|Inspect one guitar| Product
    Product --> Review[Inspect specs and written reviews]
    Review --> CartDecision{Add to demo cart?}
    CartDecision -->|No or go back| List
    CartDecision -->|Yes| Cart[Add the guitar and see what else you need to play]
    Cart --> Done((Demo task complete))
```

## 3. Flowchart

**How does the backend handle a request?** Hard filters control eligibility. The rules module does all the work, and the agent uses the same functions. Restoring a view runs the same cheap search and never calls the LLM.

```mermaid
flowchart TD
    Request[Receive a storefront request] --> Kind{Request type}
    Kind -->|Own words| Words[Turn known words into tags with the local word list]
    Words --> Vague{Any vague words?}
    Vague -->|Yes| Ask[Return one question with buttons]
    Vague -->|No| Tags[Return tags and the You said words]

    Kind -->|Search, back or reload| Validate[Validate the filters from the page address]
    Validate --> Valid{Valid filters?}
    Valid -->|No| Correct[Return the field to correct]
    Valid -->|Yes| Eligible[Read eligible prepared rows from SQLite]
    Eligible --> Count{How many eligible guitars?}
    Count -->|None| Fixes[Count results with one filter removed and return up to 3 fixes]
    Count -->|One| Close[Return the match and up to 3 close matches that fail one hard filter]
    Count -->|Two or more| Order[Mark within or over budget, add sound lines, top 4 within budget by score, fill from the least over]
    Order --> ReturnList[Return up to 4 guitars with result revision and versions]

    Kind -->|Open product or compare| IDs[Validate selected product IDs]
    IDs --> Specs[Read details, pros and cons, quote and setup total]
    Specs --> Short[Fill In short from its fixed template]
    Short --> Table[Return facts without a ranker or LLM]

    Kind -->|Cart| Session[Read or write the sessions table]
    Session --> Found{Session found?}
    Found -->|Yes| Cart[Return the cart and what else you need]
    Found -->|No| Fresh[Start a new session and say the old cart could not be restored]

    Kind -->|New chat message| Agent[Run agent with approved tools]
    Agent --> Tool{What does the buyer need?}
    Tool -->|Filter change| Patch[Return an editable filter patch]
    Patch -->|Apply| Validate
    Tool -->|Compare products| IDs
    Tool -->|Add to cart| Offer[Show a Yes, add it button]
    Offer -->|Buyer clicks| Session
    Tool -->|Catalog fact or review| RAG[Retrieve facts or listing-scoped review excerpts]
    Tool -->|Product relationship| GraphRAG[Retrieve a bounded graph path if the tool is enabled]
    RAG --> Supported{Does evidence support the claim?}
    GraphRAG --> Supported
    Supported -->|Yes| Answer[Answer with source references]
    Supported -->|No| Unknown[Say the listing and reviews do not say]
    Agent -->|Provider off or unavailable| Offline[Show assistant offline and keep every button usable]
```

## 4. State machine diagram

**What changes the shortlist state?** This diagram models the shortlist the buyer sees, not which page or chat panel is open. The page address holds the filters and compare selection. The cart and chat are separate fields in the sessions table.

```mermaid
stateDiagram-v2
    state "No search yet" as NoResult
    state "Question for vague words" as Asking
    state "Loading" as Loading
    state "Shortlist shown" as Ready
    state "One match and close matches" as One
    state "No matches with fixes" as Empty
    state "Search failed" as Failed

    [*] --> NoResult
    NoResult --> Asking: Text has vague words
    Asking --> Loading: Buyer picks an answer
    NoResult --> Loading: Submit valid filters
    Loading --> Ready: Two or more eligible guitars
    Loading --> One: Exactly one eligible guitar
    Loading --> Empty: No eligible guitars
    Loading --> Failed: Search fails
    Ready --> Loading: Change filters, go back, or reload
    One --> Loading: Change filters or pick a close match need
    Empty --> Loading: Pick a fix or edit filters
    Failed --> Loading: Buyer retries or edits filters
    note right of Ready
        The same page address and catalog version
        always give the same shortlist.
        A missing session loses only the cart and chat.
    end note
```

## 5. Buyer use-case diagram

**What can the buyer do?** The boundary contains only buyer-facing goals. The sessions table, the LLM, and the score tables are implementation details, not actors in this view.

```mermaid
flowchart LR
    Buyer[Buyer]
    subgraph Fretline[Fretline demo store]
        direction TB
        Browse([Browse or search electric guitars])
        Guide([Describe needs and view a ranked shortlist])
        Total([See the total to start playing])
        Compare([Compare two to four selected guitars])
        Detail([Read product specs and archived reviews])
        Ask([Ask the optional shopping assistant])
        Evidence([Check the source of a fact or answer])
        Resume([Resume a shopping session])
        Cart([Manage the demo cart])
    end
    Buyer --- Browse
    Buyer --- Guide
    Buyer --- Total
    Buyer --- Compare
    Buyer --- Detail
    Buyer --- Ask
    Buyer --- Evidence
    Buyer --- Resume
    Buyer --- Cart
```

The graph-backed option is a design candidate. Include it in the demonstrated buyer flow only when it supplies checkable evidence that a catalog lookup misses.

## 6. Code and class diagram

**What data moves through search and restore?** This view shows proposed backend types and interfaces for that part of the app. It does not prescribe class-based implementations for every module.

```mermaid
classDiagram
    class ShoppingService {
        +search(sessionId, filters) ShortlistSnapshot
        +restore(sessionId, pageAddress) ShoppingSession
    }
    class CatalogReader {
        <<interface>>
        +findEligible(filters) List~Product~
    }
    class ProductRanker {
        <<interface>>
        +order(eligibleProducts) List~ProductId~
    }
    class SessionStore {
        <<interface>>
        +load(sessionId) ShoppingSession
        +save(session) void
    }
    class Product {
        +ProductId parentAsin
        +string title
        +string itemType
        +Money archivedPrice
        +IncludedItems includes
    }
    class SearchFilters {
        +string productType
        +Money setupBudget
        +SpecConstraints requiredSpecs
        +List~Need~ countedNeeds
        +List~string~ unmatchedWords
    }
    class ShortlistEntry {
        +ProductId id
        +Money setupTotal
        +BudgetStatus withinOrOver
        +SoundLine sound
    }
    class ShoppingSession {
        +SessionId id
        +List~CartItem~ cart
        +List~ChatTurn~ chatHistory
    }
    class ShortlistSnapshot {
        +List~ShortlistEntry~ entries
        +List~ShortlistEntry~ closeMatches
        +ResultRevision revision
        +string catalogVersion
        +string rankerVersion
        +string rulesVersion
    }

    ShoppingService ..> CatalogReader : finds eligible products
    ShoppingService ..> ProductRanker : orders eligible products
    ShoppingService ..> SessionStore : saves or restores state
    CatalogReader ..> Product : returns matches
    ShoppingSession "1" *-- "0..*" CartItem : owns
    ShortlistSnapshot "1" *-- "1" SearchFilters : records applied filters
    ShortlistSnapshot "1" *-- "0..*" ShortlistEntry : lists in ranker order
```

An archived price and a budget can each be absent. A guitar with an unknown price is not eligible, and an unknown accessory price makes the setup total unknown, which never counts as within the budget. `rulesVersion` records the word list, pickup table and keyword file used. A saved shortlist can have zero matches. Going back or reloading runs the same search from the page address, which gives the same shortlist on the same catalog version. Restoring the session reads only the cart and chat. If the session is missing or unavailable, return an explicit result rather than an empty session that could be mistaken for saved state. The interfaces are proposals, not existing Python symbols.

## 7. Component diagram

**What owns each job inside FastAPI?** The box shows modules of one backend process. Arrows show which component calls which. The page routes and the agent share the same rules module.

```mermaid
flowchart LR
    Web[React storefront]
    CatalogDB[(Catalog SQLite, read-only)]
    StateDB[(App-state SQLite, sessions table)]
    Graph[(Existing v3 Parquet facts)]
    Provider[External LLM provider, off by default]

    subgraph API[FastAPI backend, one process]
        direction TB
        HTTP[HTTP routes, input validation and static React files]
        Rules[Rules module: budget, sound line, In short, fixes, close matches]
        Evidence[Evidence retrieval]
        Sessions[Sessions and demo cart]
        Agent[Chat orchestration and approved tools]
    end

    Web --> HTTP
    HTTP --> Rules
    HTTP --> Evidence
    HTTP --> Sessions
    HTTP --> Agent
    HTTP -->|Read prepared rows and score tables| CatalogDB
    Sessions --> StateDB
    Agent -->|Propose filters, compare, offer cart button| Rules
    Agent -->|Read the cart and save completed turns| Sessions
    Agent -->|Request sourced evidence| Evidence
    Agent -.->|Send approved fields only| Provider
    Evidence -->|Look up facts and listing-scoped reviews| CatalogDB
    Evidence -.->|Fixed relationship lookup when enabled| Graph
```

The agent reads the cart and saves chat turns. Only the buyer's click changes the cart. Evidence retrieval never changes the shortlist. Ranking is a lookup in a precomputed score table, so there is no separate ranker service.

## 8. Container diagram

**What runs for the demo?** One process serves the page and the API. Everything else is a local file made before the demo.

```mermaid
flowchart LR
    Buyer[Buyer]
    Browser[React app in the buyer browser]
    Provider[External LLM API, off by default]

    subgraph Run[One local process started with make demo]
        API[FastAPI serving the API and the built React files]
    end

    subgraph Files[Local files]
        Catalog[(Catalog SQLite with prepared columns and score tables)]
        State[(App-state SQLite with the sessions table)]
        Rules[(Versioned rule files)]
        Photos[(Demo photos copied locally)]
        Graph[(Existing v3 Parquet graph file)]
    end

    subgraph Build[Build step, run before the demo]
        Import[DuckDB build script and import report]
    end

    Inputs[(Archived catalog, reviews and training interactions)]

    Buyer --> Browser
    Browser -->|Page, API requests and photos| API
    API -->|Read only| Catalog
    API -->|Read and write the cart and chat| State
    API --> Rules
    API --> Photos
    API -.->|Read graph facts when enabled| Graph
    API -.->|Optional chat requests with approved fields| Provider
    Inputs --> Import
    Rules --> Import
    Import -->|Build versioned catalog| Catalog
```

SQLite and Parquet are local files, not servers. The build runs before the demo, not on the request path. The store works without a model provider. No Redis, Docker, Neo4j service, vector database, Celery worker, or NGINX is needed. No request leaves for Amazon, because the photos are local.

