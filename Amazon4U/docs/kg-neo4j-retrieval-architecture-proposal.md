# KG-Only, Neo4j and graph retrieval

Status: PROPOSAL_ONLY. The user asked "neo4j + RAG Graphs + KG-Only how?".
This is an explanation and architecture sketch, not approval to change the method,
implement new tasks, install packages, connect services or resume the paused LLM
choice. No application/test code or execution budget changes.

## Work list

1. Ground. Completed through the current source and registered scoring/candidate/KG
   specifications. Relevant source ownership is described below.
2. Sketch. Two structurally different source-of-truth designs compared below.
3. Agree. Recommendation supplied, not recorded as a user-approved implementation.
4. Implement. Not started. This question asks for architecture; named source/science,
   execution and paused-scope gates still apply.
5. Scrap. Reject any shape that silently changes candidates, invents missing relations
   or lets an answer generator change recommendations.

Arena work list: Frame completed with the rubric below; Fan out and Cross-judge
could not run because no model-selectable Task/Agent tool is available. The pstack
model settings file is absent. Two candidates were explored directly and serially,
not by independent models. Pick is provisional; Graft introduces no new code;
Verify is static source/contract checking only. No consensus or runtime proof claimed.

## Problem

Give a marketing manager an understandable recommendation report while preserving
Amazon4U's registered ranking method. Neo4j is storage/query infrastructure. KG-Only
is numerical ranking. Graph retrieval is the process of finding connected facts.
GraphRAG describes a broader retrieve-and-answer approach, not a second database or
an extra product-ranking algorithm that automatically improves the existing scorer.
An LLM is optional for an answer layer and remains undecided here. The current
constrained adapter selects evidence IDs, not free-form product recommendations.

## Usage, caller's view

The present library already supports this shape. These are explanatory examples,
not executable jobs or declarations that real services have passed verification.

```python
# Existing components; approved_source and ready_graph are supplied by setup.
engine = Recommender(
    approved_source, ready_graph,
    condition=frozen_condition,
    mixture=frozen_mixture,
    max_interactions=approved_full_source_limit,
)

# Manager inspects a user. The report already includes ranking and evidence status.
report = engine.recommend(known_training_user, k=10)

# A report for another supported user uses the same frozen context.
other_report = engine.recommend(other_training_user, k=5)

# Test-mode IDs subtract candidates only, never become profiles or scoring inputs.
test_report = engine.recommend(
    known_training_user, k=10, split="test",
    validation_ids=actual_validation_ids,
)
```

The last example illustrates the existing contract only. It does not authorize a
held-out run. Neither the CLI prototype mixture nor an LLM selects real-data weights.
The UI reads the returned ranked list, evidence, route and statuses. It does not
coordinate a score calculation, graph query and score rewrite itself.

## How the current pieces work

- `GraphSource.describe/scoring_inputs` binds the source identity and supplies
  permitted training rows/category paths/brands. `ParquetSource` pins approved file
  handles. `FixtureSource` is explicitly synthetic.
- `Recommender.__init__` builds `TrainingContext` and `KGOnlyScorer` and requires
  the evidence store and scoring source to describe the same input snapshot.
- `Recommender.rank` scores the complete condition-warm pool after history
  exclusions, uses deterministic ties and preserves shortage/fallback semantics.
- `Neo4jStore.import_graph/audit/assert_ready` imports and reconciles a fresh graph
  namespace. `metadata` issues fixed, parameterized, bounded evidence queries.
- `Recommender._packet` checks retrieved metadata against the scoring source and
  separates actual numerical contributions from descriptive graph facts.
- `Recommender.recommend` renders fixed evidence sentences and checks that ranking
  remains unchanged. Existing optional `HTTPSelector` accepts evidence-ID selection
  only, but the decision to retain/remove that feature is paused.

The graph contains training users/products, observed category-path prefixes and
explicit brands. Existing relations are RATED, BELONGS_TO, CHILD_OF and HAS_BRAND.
There are no approved compatibility, complements, purchase-intent or replenishment
relations. An interaction is not proof of purchase, liking or wear.

## Shape

Data shape: one immutable recommendation context identifies category, feedback
condition, registered scoring mixture, candidate policy and source snapshot. A report
binds ranked product IDs/scores to bounded facts and evidence status from that same
snapshot. These names describe domain shapes; they are not newly implemented classes.

```python
class ContextRef:
    # category, condition, frozen mixture/policy references, source snapshot ID
    pass  # not implemented; proposed conceptual shape

class RecommendationRequest:
    # ContextRef, known training user, permitted K
    pass  # not implemented

class RecommendationReport:
    # ranked IDs/scores, route/shortage, facts by product, evidence statuses,
    # source identity and ranking fingerprint
    pass  # not implemented

def recommend(request: RecommendationRequest) -> RecommendationReport:
    raise NotImplementedError
```

Pseudocode inside the operation:

```text
parse and validate the request at the entry boundary
resolve the fixed context and its ready evidence graph
rank the entire eligible warm pool using the registered scorer
retrieve bounded metadata only for the ranked products
reject mismatched/stale evidence; never fabricate replacement facts
render fixed sentences with evidence references
return the original ranking plus evidence/status
```

A future approved model may select supplied fact IDs after ranking. The deterministic
renderer still owns statements. Free-form campaign writing, LLM ranking, arbitrary
Cypher and natural-language candidate filters are not part of this sketch.

Interface depth: one recommendation call hides source/profile handling, full-candidate
ranking, provenance checks and evidence assembly. Neo4j driver/session/Record types
stay private to the store. The UI receives a report, not a database wire object.
No extra wrapper classes or service chain are needed just to draw this diagram.
This follows Model the Domain and Boundary Discipline.

## Candidate A. Approved file source, Neo4j evidence mirror

```text
one approved training snapshot
  +-- Parquet/source -> KG-Only profiles -> complete ranked list
  +-- import -> immutable ready Neo4j namespace -> bounded facts for that list
                                                    |
                         unchanged ranking + evidence report
                                                    |
                           graph/table/fixed explanation display
```

The optional model, if later approved, is downstream of this report's evidence. It
cannot alter candidates or scores. This is closest to the existing implementation.
Neo4j is a derived, versioned read model, not a second editable source of truth.
Only the importer writes an unpublished fresh namespace. Published evidence access
uses a read role. Source/namespace equality must be independently enforced and tested.

Accepted tradeoff: duplicated storage in exchange for preserving the current source
and scorer boundaries. This is not two independently writable datasets. Existing
all-user profile construction and repeated source descriptions still need capacity
verification; this proposal does not claim caching or speed improvements.

## Candidate B. Neo4j becomes the application's scoring source

```text
approved import -> immutable ready Neo4j snapshot
                         |
              full training/source reader
                         |
               unchanged KG-Only profiles/ranking
                         |
             evidence from the same Neo4j snapshot
                         |
                 recommendation report
```

Proposed reader signature, not implemented:

```python
class Neo4jSource(GraphSource):
    def rows(self, table_name):
        raise NotImplementedError
```

It must stream the complete declared source tables in canonical order under a
consistent immutable namespace. It must preserve training-only rows, original
snapshot provenance, all candidates and source-equivalent scoring inputs. A top-N
neighbor query cannot replace full input/candidate loading. New parity, transaction,
ACL, resource and failure checks are necessary before claiming the same method.

Accepted tradeoff: one serving-store view in exchange for additional database
coupling, full-source read capability and new implementation/verification. Current
Neo4jStore does not implement this source. An apparently working query or metadata
read does not prove it supplies equivalent scoring inputs. No speed advantage is
assumed and this is not an authorized workaround for the old native crash.

## Rubric and synthesis decision

| Criterion | Candidate A | Candidate B |
|---|---|---|
| Preserves registered scoring inputs/candidates | Existing shape; actual live parity still unverified | Possible, but needs a new full-source reader and parity proof |
| One authoritative input identity | Immutable source with reconciled read mirror | Imported immutable graph with preserved input provenance |
| UI hides storage and scoring details | Existing recommendation operation | Same operation after implementing the reader |
| No missing relationships invented | Yes if existing KG-v1 contract retained | Yes if existing KG-v1 contract retained |
| Respects paused LLM decision | Model optional and downstream | Model optional and downstream |
| Smallest unverified implementation surface | Closer to current code | Larger new source/transaction surface |

Provisional base: Candidate A. It preserves the accepted mathematics and existing
source ownership. Borrow Candidate B's explicit requirement for an immutable ready
snapshot and read-only consumers; the current importer already aims at that boundary,
but real-server verification remains pending. Do not add Candidate B's reader now.

The design-red-flag screen finds no need for pass-through services, hand-synchronized
UI scoring rules or multiple graph writers in A. B is viable only if source ownership
really moves to its reader; layering both readers as competing mutable truth would
be rejected. Both reject graph-neighborhood pruning as an invisible change to the
registered candidate pool. No independent cross-judge verdict was available.

## How the three research questions fit

- RQ1 is closest to current history-profile ranking, not proof of user-perceived
  similarity. A0.9score is not90percent similarity or purchase probability. Ranking
  within the Musical_Instruments dataset does not imply a strict same-leaf guitar
  filter; such a filter would require a separately registered candidate policy.
- RQ2 needs independently supported complement/compatibility data or validated
  rules. Same brand/category is insufficient. Do not create COMPLEMENTS edges from
  the research question alone or silently use excluded bought_together metadata.
- RQ3 needs a separate repeat-recommendation policy and appropriate repeat-event
  evidence. Current ranking excludes previously observed products. A one-year-old
  rating cannot establish that strings are worn out or due for replacement.

Neither Neo4j nor an LLM supplies missing ground truth. All three are different tasks
and need honest task-specific evaluation before usefulness claims.

## Open questions and risks

- Which task is the initial application actually intended to serve: unseen products,
  complementary products or buying the same item again?
- If a model is retained later, is selecting evidence genuinely useful compared with
  fixed rules, given our available facts and the marketing manager's workflow?
- Which dedicated graph server and full-source workload/resources are approved?

These remain questions, not implied implementation permissions. The currently paused
LLM choice and exhausted execution allocations remain unchanged.

## Sources and verification limits

Grounded in the actual isolated scripts `kg_graphrag.py`, `kg_graphrag_source.py`,
`kg_graphrag_neo4j.py`, current scope config and the registered documents
`kg-only-scoring.md`, `candidates-and-cold-start.md` and `configs/kg-v1.json`.
Why preserve scoring outside generation: the existing MVP contract explicitly keeps
accepted ranking authoritative and permits only evidence selection downstream.
The GraphRAG survey's Section4 describes indexing, retrieval and generation, but
that does not prescribe our exact architecture or provide new product relations.

Available evidence is local source/docs and this conversation. No issue tracker,
team-chat, observability, error-tracking or analytics MCP is available. No cross-model
runner is available; serial exploration is not independent consensus. No runtime,
full-data, provider or real-server test ran for this proposal. The prior115-test
synthetic result is not proof that the proposed source reader or live setup works.

## Next implementation step

After task/scope/environment approval, wire the existing recommendation report into
a read-only inspection interface using the chosen source design, without adding a
new scoring layer or treating synthetic output as verified real-data behavior.

throughput checkpoint: n/a, architecture explanation only.
