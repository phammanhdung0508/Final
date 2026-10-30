# Idea: Neo4j explorer for every model's recommendations

> **Document status: current** (labelled 2026-10-30). Still in use. See the [docs index](README.md).

Status: **idea only, not started (2026-10-30).** The user asked to write it down as an idea:
"Let write it down as an ideal. we are not making app yet." No code, package, database or
budget is approved. It is not needed to answer the research questions, so it comes after
the research test run, if at all.

## Origin

The user asked whether the project uses Neo4j. The research does not. The graph is stored
as Parquet files and loaded into the models directly. Neo4j appears only in the paused
side project "KG-Only GraphRAG MVP" ([`kg-graphrag-mvp.md`](kg-graphrag-mvp.md)). That
project was tested against a fake database only and never against a real Neo4j. The user
wants to keep Neo4j for an app, but for every model, not only KG-only.

## Idea

One shared graph in Neo4j, with each model's recommendation lists stored on top of it:

```
(User)-[:BOUGHT]->(Product)-[:HAS_BRAND]->(Brand)
                  (Product)-[:BELONGS_TO]->(CategoryPath)
(User)-[:RECOMMENDED {model, rank, score, split}]->(Product)
```

A user of the app picks a shopper and sees:

- what the shopper bought;
- the top 10 from Popularity, LightGCN, KG-only and KG + GNN side by side;
- for each suggestion, how it connects to the shopper's purchases, such as "same brand as
  their guitar" or "same category".

Example: Anna bought a Fender guitar, a strap and a tuner. The app shows that KG + GNN
suggests a Fender cable (same brand) while LightGCN suggests guitar strings (bought by
similar shoppers).

## Why for every model

- It shows the main question on one screen: models with a KG next to models without one.
- It shows the research questions directly. RQ1 checks whether suggestions are the same
  type as past purchases. RQ2 compares shoppers with few and many purchases. RQ3 checks
  whether a loyal shopper gets their brand.
- A future model's lists can be added the same way.

## Rules if it is built

1. Neo4j only stores and displays results. The models produce the rankings; Neo4j never
   ranks.
2. For models without a KG, a link such as "same brand" is labelled as a connection found
   afterwards. LightGCN never saw brands, so the link is not the reason it chose the item.
3. Validation lists only, until the test run is approved and finished. The test split is
   never loaded before then.
4. The existing KG-only side project stays paused, and its LLM part stays on hold. Its
   decision file, `configs/kg-neo4j-application-scope.json`, is the user's file and is not
   changed without the user's agreement.

## Size

About 57,000 shoppers × 10 suggestions × 4 models gives about 2.3 million recommendation
links for Musical_Instruments, plus the graph itself. That is a normal size for Neo4j.

## Open questions

- Neo4j edition and where it runs. Docker is installed locally; a real run needs approval.
- Whether explanations stay as plain graph links or use an LLM later (paused).
- Whether other categories are added after Musical_Instruments.
