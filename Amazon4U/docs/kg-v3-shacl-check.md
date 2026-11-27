# SHACL check of the v3.0.0 graph (Neosemantics)

> **Status: done, 2026-11-27. Round 8 (`kg-v3-graph-mi-v8`) has 0 violations across 163,642 triples.** Asked
> for by the user, for the report and for a check that is not the agent's word ("Let's use
> `Neosemantics (n10s)` to check graph quality"). The user approved the new container and
> the plugin download (2026-11-26). No validation or test data is read.

## What it checks, and what it does not

SHACL checks that the graph has the agreed shape. It does not check that a fact is true:
a wrong series such as "DMX" passes if it is a correctly typed series node. Truth is
checked by the hand checks in [`kg-v3-graph-build.md`](kg-v3-graph-build.md).

Rules (`configs/kg-v3-shacl-shapes.ttl`), applied to the whole graph:

| Rule | SHACL | Tests the table against |
|---|---|---|
| Every product, and every accessory target, is a training product | `inTraining` present, boolean | the dataset's training split |
| At most one category, and it is in the category tree | `maxCount 1`, `class Category` | the KG-v1 category tables (633 nodes) |
| Each category has at most one parent in the tree | `maxCount 1` on `childOf` | the category tables |
| At most one brand; a brand has one non-empty name | `maxCount 1`, `minLength 1` | the table itself |
| Family values come from the fixed list | `class InstrumentFamily` | `kg_accessory.INSTRUMENTS` (12 families) |
| At most one series per product; every series has 2 or more products | `maxCount 1`; `minCount 2` on the reverse link | the table itself |
| Series name has the form `brand:letters / category path` | `pattern` | the table itself |
| Attributes look like `name=value` | `pattern` | the table itself |
| An accessory points to a product, and not to itself | `class Product`, `disjoint` | the table itself |
| Inverse accessory points to a product, and not to itself | `a4u:hasAccessory` `class Product`, `disjoint` | the table itself |
| Every inverse accessory link has a matching forward accessory link | `a4u:AccessoryReciprocityShape` (`targetQuery`) | the table itself |
| No link type outside the agreed ones | `closed` product shape | the table itself |

Relations use schema.org names where schema.org has a match: `schema:brand`,
`schema:category` and `schema:isAccessoryOrSparePartFor`. The others use the project's own
names (`a4u:`). Brand nodes are typed from the table, so the brand class rule only
confirms the export; the brand count and name rules are the real checks.

Not covered by SHACL: duplicate rows, since RDF stores a repeated triple once. The build's
own coherency check still counts them (0 in round 8).

## The rules were tested before the real run

A copy of the graph with 11 planted errors (`tests/fixtures/kg_v3_shacl_planted.json`)
must give exactly 11 violations, each on the planted product and by the intended rule:
two brands, two categories, a category outside the tree, the family "kazoo", a one-product
series, an accessory for itself, an accessory for a product outside training, a product
outside training, an unknown link type, a malformed attribute, and an unmatched inverse accessory
link (`ZZP11`). It did (11 of 11, no others).

The first planted run showed a tool quirk: n10s 5.26 compares `sh:hasValue true` with the
text "true", so it failed every product's stored boolean (24,543 false alarms). The rule
was changed to "present, at most once, boolean". The export writes the flag only for
training products, so this checks the same thing. That run is kept as
`planted-run1-hasvalue-quirk.json`.

## Result

| Run | Triples | Violations |
|---|---|---|
| Planted errors (round 8 plus 13 bad rows) | 163,682 | 11, exactly the planted ones |
| Round 6 | 162,997 (all loaded) | **0** |
| Round 7 | 162,993 (all loaded) | **0** |
| Round 8, used | 163,642 (all loaded) | **0** |

Nodes loaded for round 8: 24,534 products, 4,090 brands, 633 categories, 625 series and
12 families, matching the build report.

## Files and how to rerun

| What | Where |
|---|---|
| Code and tests | `scripts/kg_v3_shacl.py`, `tests/test_kg_v3_shacl.py`, `configs/kg-v3-shacl-shapes.ttl` |
| RDF exports (N-Triples, with hashes) | `data/processed/kg-v3-rdf-import/` (`kg-v3-graph-mi-v8.nt`, SHA-256 `755f2f0b7de4360d98ad07b2b9228deae3c0cce8690e0703bd3ac7884915ad1b`) |
| Reports | `data/reports/kg-v3-shacl-mi-v3/` (`real.json`, `planted.json`); earlier runs in `kg-v3-shacl-mi-v{1,2}/` |
| Plugin | `data/external/neosemantics-5.26.0/neosemantics-5.26.0.jar`, SHA-256 `509bec19…900b`, matching the GitHub release |

Neo4j runs in its own container and volume, so the earlier viewer database
(`amazon4u-neo4j`) is not touched. It listens on this machine only, with the user's
local password:

```sh
docker volume create amazon4u-neo4j-shacl-data
docker run -d --name amazon4u-neo4j-shacl -p 127.0.0.1:7475:7474 -p 127.0.0.1:7688:7687 \
  -v amazon4u-neo4j-shacl-data:/data \
  -v $PWD/data/external/neosemantics-5.26.0:/plugins:ro \
  -v $PWD/data/processed/kg-v3-rdf-import:/import:ro \
  -e NEO4J_AUTH=neo4j/<password> \
  -e NEO4J_server_memory_heap_initial__size=512m -e NEO4J_server_memory_heap_max__size=512m \
  -e NEO4J_server_memory_pagecache_size=256m \
  -e NEO4J_dbms_security_procedures_unrestricted='n10s.*' neo4j:5.26-community

.venv/bin/python -m scripts.kg_v3_shacl export --graph data/processed/kg-v3-graph-mi-v6 \
  --data data/reports/profiling-mi-v1/dataset-flat \
  --manifest-sha256 1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc \
  --out data/processed/kg-v3-rdf-import/<new>.nt
NEO4J_PASSWORD=<password> .venv/bin/python -m scripts.kg_v3_shacl validate \
  --nt data/processed/kg-v3-rdf-import/<new>.nt --shapes configs/kg-v3-shacl-shapes.ttl \
  --url http://127.0.0.1:7475 --out data/reports/<new>/real.json
```

`validate` empties the container's database first. Each run takes under 10 seconds.
Stop the container with `docker stop amazon4u-neo4j-shacl`.
