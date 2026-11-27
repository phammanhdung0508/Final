# v3.0.0 graph build on Musical_Instruments (step 2)

> **Status: built and checked, 2026-11-27. `accessory_for` was added in round 4 and corrected in round 5. Round 6 fixed review findings. Round 7 fixed brand prefix canonicals and role notes. Round 8 (used) adds bidirectional `has_accessory` links, coherency bijection check, and role_note brand merge rule label.** Step 2 of Draft 6 in
> [`protocol-v3-amendment-proposal.md`](protocol-v3-amendment-proposal.md), approved by the
> user on 2026-11-26 ("ok go"). It covers O1, O2 and the rule-based O5 links, then the
> Draft 1 quality checks. `accessory_for` is added later, after the user's LLM links pass
> review (`docs/accessory-for-linking.md`). No model was trained or scored.

## What changed from the extended graph (KG-v2 + C)

| Fix | Rule (`scripts/kg_v3_graph.py`) |
|---|---|
| O1 brand resolution | Names equal after case, punctuation, spacing and trailing company words ("Inc.", "Corp.", "Music") are one brand (`suffix`). A name that is another brand's name plus trailing descriptor words ("Gator Frameworks", "Meinl Percussion") joins it if the two share a leaf category (`prefix`). Punctuation splits words before company words are dropped, so "Vio-Music" joins "Vio Music" (round 6). Two known misses are listed by hand (`ALIASES`: Dunlop to JIM DUNLOP, C. F. Martin to MARTIN). Each group keeps the name with the most products, except prefix merges strictly retain the shorter base name so parent brand groups are not named after specialized product extensions (round 7). Role notes like "(Author)" and "(Artist)" are stripped (round 7) |
| O2 most specific category | Each product links to its deepest category only. The graph builder still adds the full category tree above it (`build_hetero_graph` traces ancestors) |
| O5 `series` | The first model code in the title gives the series: 2 or more uppercase letters and then a digit ("EXL110", "PSR-E243"), read only before "for", "with", "compatible" and similar words. Skipped: unit letters, the brand's initials or start of its name, codes a brand uses in 3 or more leaf categories (part-number prefixes), and, from round 6, standards (DMX512, IP65-style water ratings, TA4F plugs), codes after "#" and Vandoren's "CR" catalogue prefix. A series is a node per brand, code and full leaf category path, kept when it has 2 or more products |
| O5 `brand_parent` | Hand-made list of owned brands (`BRAND_PARENTS`), as brand-to-brand links. **Left out: failed the lift test** |
| O5 `accessory_for` & `has_accessory` | Links found by the user's LLM agent from each accessory's own title and text (`docs/accessory-for-linking.md`), accepted by the mechanical review, stored as product-to-product links. Added in round 4. In round 8, reciprocal `has_accessory` links were added with an exact bijection check (`unmatched_accessory_bijection == 0`) so downstream graph walkers have forward and backward traversals without metric doubling |

`series` is stored as a Series node that its products link to, not as product-to-product
pairs. Every product in a series is then two steps from the others. This avoids all-pairs
links in large series (up to 22 products) and matches how brands are stored.

Unchanged: attributes, instrument families, purchases and the leakage rules. Training
products only. The test split is not in the dataset directory. The validation CSV is
hashed by the dataset check, as every staged file is, but from round 6 its rows are never
parsed (`load_training`). Rounds 1 to 5 used the shared `ProfilingData` loader, which
parsed the validation rows into memory; the build never used them.

## Build rounds

Draft 1 says a failed check fixes the build rule, not the threshold. The series rule needed
three fixes. Each round is kept under its own directory.

| Round | Series rule | Series products | Lift | Hand check |
|---|---|---|---|---|
| 1 (`-mi-v1`) | First code in the title; letters within the brand | 4,613 (18.8%) | 5.9 | 37 of 50 (74%), fails |
| 2 (`-mi-v2`) | Plus: title before "for"/"with", uppercase letters only, not the brand's initials, same leaf category | 2,762 (11.2%) | 7.6 | 41 of 50 (82%), fails |
| 3 (`-mi-v3`) | Plus: a code in 3 or more leaf categories is a part-number prefix | 1,975 (8.0%) | 7.1 | 48 of 50 (96%), passes |
| 6 (`-mi-v6`) | Plus: standards, "#" part numbers and Vandoren "CR" skipped; node keyed by the full leaf path | 1,926 (7.8%) | 6.5 | 49 of 50 (98%) on a fresh sample, one pair per series; passes |
| 7 (`-mi-v7`) | Round 6 rule + role notes stripped + shorter base name kept on prefix merge | 1,926 (7.8%) | 6.5 | 49 of 50 (98%) series; 50 of 50 (100%) brands; passes |
| 8 (`-mi-v8`, **used**) | Round 7 rule + bidirectional `has_accessory` links + exact bijection check + `role_note` rule label | 1,926 (7.8%) | 6.5 | 49 of 50 (98%) series; 50 of 50 (100%) brands; passes |

Round 4 (`-mi-v4`) is round 3 plus the 534 accepted `accessory_for` links from the user's
first link file. Round 5 (`-mi-v5`) is round 3 plus the 454 links from the user's
corrected file. In both, every other row is unchanged (checked: the round 3 table is a subset
of each, and the only new relation is `accessory_for`).

Round 6 (`-mi-v6`) is the fix for the review of rounds 1 to 5 (see below), with the
same 454 `accessory_for` links. Against round 5 (checked by diffing the tables): 49 series
links fewer and none new (38 from skipped codes: DMX 24, IP ratings 5, Vandoren CR 5, "#AN" 2,
TA4F 2; 11 from series that mixed two leaf paths with the same last name and fell below 2
products, such as Behringer "LX" bass and guitar combos), and one brand row moved
("Vio-Music" into "Vio Music"). Series nodes went from 640 to 625. Every other row is the same.

Round 7 (`-mi-v7`) resolves Point 2 and Point 4 from the multi-agent graph audit.
Role notes like "(Author)" and "(Artist)" are stripped from brand names before matching,
joining entries like "Hal Leonard Corp. (Author)" into "Hal Leonard Corp." and "Pink Floyd (Artist)"
into "Pink Floyd". For prefix merges, the canonical group name is strictly selected from the
shorter base key rather than being overridden by product count frequency, preventing parent
brands ("Gretsch", "Meinl", "Hohner") from being labeled by specialized product lines
("Gretsch Guitars", "Meinl Percussion", "Hohner Accordions"). Against round 6: 478 brand rows
changed across 33 brand transitions (all 50 sampled rows verified correct). The total fact
count is unchanged. 37 `series` rows in 11 series changed name only, because a series name
starts with the brand key (`hohneraccordions:hh` became `hohner:hh`). Each series holds the
same products as in round 6 (checked by comparing the product sets). All other relations are
identical to round 6. Neosemantics SHACL validation confirms
0 violations across all 162,993 triples.

Round 8 (`-mi-v8`, **used**) adds bidirectional accessory linking via `has_accessory` reciprocal
edges and hardens brand rule auditing. To allow downstream graph traversal from base gear
to compatible accessories without violating semantic truth (no row claims a guitar is an accessory
for a strap), each `(accessory, accessory_for, gear)` link generates a matching reciprocal
`(gear, has_accessory, accessory)` link. The build's `check_coherency()` enforces an exact 1:1 bijection
(`unmatched_accessory_bijection == 0`). Linkability and lift metrics group both directions symmetrically
keyed by `source>target`, preventing artificial metric inflation or double counting. Additionally,
brand merges resulting strictly from stripping role annotations like "(Author)" or "(Artist)" are explicitly
tagged with rule label `'role_note'` (21 instances) instead of falling through to `'suffix'`.
Fact count is 103,466 rows (454 `accessory_for`, 454 `has_accessory`, 37,238 `attribute`, 24,430 `brand`,
23,778 `category`, 5,441 `is_family`, 1,926 `series`, 9,745 `serves_family`). Neosemantics SHACL validation
confirms 0 violations across all 163,642 triples.

The round 1 misses were part-number prefixes on unrelated products ("LP016" shaker and
"LP444" mount), accessories quoting another product's model (a windscreen "compatible with
SM58") and words with a count ("Pick-3"). The round 2 misses were mostly brand-wide
catalogue prefixes (Kmise "MI", Hamilton "KB", MusicNomad "MN"). The round 3 misses are an
"IP65" waterproof rating read as a code, and two Vandoren reed lines sharing "CR". They were
left in until round 6.

Each round's hand-check sample comes from the same seed (20261125), but the set it is drawn
from changes, so rounds 2 and 3 were judged on new samples. The rule was still fixed after
seeing earlier samples, so the round 3 share may be a little optimistic.

Up to round 5 the series sample was 50 links, so large series were picked far more often
than two-product ones; 60% of series have only two products. From round 6 the sample is 50
series nodes, one random pair of products each (same seed; agreed by the user on
2026-11-26). The round 6 sample is fresh: the round 6 rule was fixed from the review
findings, before this sample was drawn.

## Draft 1 checks (round 8, used)

| Check | v2.2.0 graph | v3.0.0 graph | Threshold | Result |
|---|---|---|---|---|
| Merged brands correct (hand check, 50) | not measured | 50 of 50 (100%) | at least 90% | pass |
| `series` correct (hand check, 50 series, one pair each) | — | 49 of 50 (98%) | at least 90% | pass |
| Instrument-family links correct (hand check, 50) | not measured | 48 of 50 (96%) | report; below 80% is a stated limit | 96%, no limit stated |
| Products with category / brand / attribute / family | 96.8% / 99.5% / 77.4% / 38.8% | same | not lower | pass |
| Brand nodes with 2 or more products | 48.2% (4,190 brands) | 48.6% (4,090 brands) | higher | pass, small gain |
| Products that share a fact with another product (any link type) | 99.8% | 99.8% | none set; reported (added 2026-11-26) | report only |
| Brand name variants (rough rule) | 43 groups | 0 groups | 10 or fewer | pass |
| Category links per categorised product | 4.47 (up to 7) | 1 | exactly 1 | pass |
| Largest category node, direct links | 96.6% ("Musical Instruments") | 2.7% ("Straps") | at most 50% | pass |
| Largest category node below the root, with the tree above each link | 46.6% ("Instrument Accessories") | 46.6% | none set; reported | report only |
| Coherency (duplicates, unknown ids, category ids, one owner per brand, accessory bijection) | passing | passing | hard fail | pass |
| O5 `series` lift and coverage | — | lift 6.5, 7.8% of products | lift 1.5 or more, at least 1% | pass |
| O5 `brand_parent` lift and coverage | — | lift 1.08, 17.8% of products | lift 1.5 or more, at least 1% | **fail, left out** |
| O5 accessory lift and coverage (`accessory_for` + `has_accessory`) | — | lift 8.2, 1.5% of products | lift 1.5 or more, at least 1% | pass |

Brand and family verdicts: For round 8, all 50 brand merge rows sampled in
`data/reports/kg-v3-graph-mi-v8/hand-check-brands.md` were hand-checked and verified 100%
correct (50 of 50), with role-stripped merges verified under their dedicated `role_note` rule label.
The series and family samples are identical to rounds 6 and 7, keeping their
verified 49 of 50 (98%) and 48 of 50 (96%) results. The `accessory_for` hand check is in its
own section below.

The wrong series pair: Pyle "PSMRS", studio furniture paired with a product titled as an
audio interface. Closest call counted correct: a Quik Lok mic stand and a tray that clamps
onto mic stands, both in Quik Lok's "MS" stand range.

From round 6 the build measures every check on the rows it is about to write, and it writes
no table when a threshold or coherency fails. It still writes the report. Some checks
cannot fail with the current rules, because each product gets one leaf and keeps all its
facts: one category link per product and the four "not lower" shares. They confirm the
table was written as designed; they do not test the rules. The 2.7% direct-link figure
does not describe the hub a model sees through the category tree. That is the 46.6% row,
the same in both graphs, since O2 leaves the tree as it was.

Notes:

- **Rough rule.** W2's "54 split brands" came from a rule that was not saved and could not
  be reproduced. The check now uses `rough_variants` in the build script (casefold,
  punctuation to spaces, trailing company words removed). It gives 43 on the v2.2.0 graph.
  Until round 5 the merge rule joined hyphenated words first, so "Vio-Music" kept its
  "music" and stayed apart from "Vio Music"; that was the 1 group left. Round 6 splits on
  punctuation first and leaves 0. The two rules now agree, so passing is expected; the hand
  check is the accuracy measure.
- **Linkability.** Merging removed 98 names (429 products moved). Most single-product
  brands are distinct small sellers, not variants, so the share rose only from 48.2% to
  48.5%.
- **Products sharing a fact.** This is the second linkability check in the KG quality
  standard. Draft 1 set no threshold for it, so it was missed in the first report and added
  on 2026-11-26 at the user's request (`linkability.json`, `--linkability-only`). Before
  computing it, the tool rebuilt the table from the same inputs and confirmed it matches
  the stored one. Almost every product shares something with another product, so the
  total does not move. By link type:

  | Link type | v2.2.0 graph | v3.0.0 graph |
  |---|---|---|
  | Category | 96.8% | 96.5% |
  | Brand | 90.7% | 90.9% |
  | Attribute | 77.4% | 77.4% |
  | Is instrument family | 18.4% | 18.4% |
  | Serves instrument family | 20.4% | 20.4% |
  | Same series | — | 7.8% |
  | Accessory for | — | 1.5% |

  Category drops by 0.3 points (81 products). Those products are the only ones in their
  deepest category. Before, they shared a higher category such as "Musical Instruments";
  now they reach other products only through the category tree, which is the point of O2.
  Brand merging adds 0.2 points. (Table from round 6's `quality.json`.)
- **`brand_parent` lift.** It counts a next purchase of another brand from the same owner
  group (Epiphone after Gibson), excluding brands already bought. Lift 1.08 means owner
  groups do not predict the next purchase, so it was not hand-checked and is not in the
  graph.
- **Family check.** The two counted wrong are a podcast bundle marked as serving guitar,
  and a pedal marked as serving bass whose title was too short to confirm.

## Files

| What | Where |
|---|---|
| Graph facts used for v3.0.0 | `data/processed/kg-v3-graph-mi-v8/` (`graph-facts.parquet`, manifest SHA-256 `c572f637ac83ada524b48bcae7127fa7893ce3ab4e386d0231b5cf7627266e7c`) |
| Round 8 report: quality and linkability, merges, hand checks with verdicts | `data/reports/kg-v3-graph-mi-v8/` |
| Round 7 | `data/processed/kg-v3-graph-mi-v7/` (manifest SHA-256 `c086a4610afbb79a3843d030bf36832f73e436e4ff72e7233b59f85c48b84177`), `data/reports/kg-v3-graph-mi-v7/` |
| Round 6 | `data/processed/kg-v3-graph-mi-v6/` (manifest SHA-256 `4be0ef773d510cca11e9c879f400b97bcdd7377e9be414c8e2bbb18ec1e0cc51`), `data/reports/kg-v3-graph-mi-v6/` |
| `accessory_for` review used, with the frozen link file | `data/reports/accessory-links-mi-v3/` (`links.jsonl`, `report.json`, `accepted.jsonl`, `hand-check.md` with verdicts) |
| Round 5 | `data/processed/kg-v3-graph-mi-v5/` (manifest SHA-256 `2ecfba5a478732659ecf0a96473c94c5ef37f45fed8f9fa0fe37960a13d31460`), `data/reports/kg-v3-graph-mi-v5/` (hand-check tables without verdicts; the same samples are judged in `-mi-v3`) |
| First `accessory_for` review and round 4 | `data/reports/accessory-links-mi-v2/`, `data/processed/kg-v3-graph-mi-v4/` (manifest SHA-256 `037129042f979b01eafa0fc05504229b9f614965cca2e82962cb66154c781394`) |
| Round 3 graph | `data/processed/kg-v3-graph-mi-v3/` (manifest SHA-256 `10954888e594ed721aeaada264bf2d68ca7446f6fe5903fbd1a4c153da5b5cd7`) |
| Round 3 report, merges and hand checks with verdicts | `data/reports/kg-v3-graph-mi-v3/` (`quality.json`, `linkability.json`, `brand-merges.json`, `hand-check-*.md`) |
| Earlier rounds | `data/processed/kg-v3-graph-mi-v{1,2}/`, `data/reports/kg-v3-graph-mi-v{1,2}/` |
| Code and tests | `scripts/kg_v3_graph.py`, `tests/test_kg_v3_graph.py` |

Inputs: dataset manifest SHA-256 `1066146b…7bc` (`data/reports/profiling-mi-v1/dataset-flat`),
KG-v2 facts `data/processed/kg-v2-facts-mi-v2` (facts SHA-256 `ee8ee4db…735d`) and the raw
Musical_Instruments metadata. Each build takes about 80 seconds and 1 GB of memory on CPU.
`data/` is git-ignored, so this document is the tracked record.

Command (from `Amazon4U/`):

```sh
.venv/bin/python -m scripts.kg_v3_graph --data data/reports/profiling-mi-v1/dataset-flat \
  --manifest-sha256 1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc \
  --meta 'data/raw/raw_meta_Musical_Instruments/*.parquet' --facts data/processed/kg-v2-facts-mi-v2 \
  --accessory data/reports/accessory-links-mi-v3/accepted.jsonl --out <new dir> --report <new dir>
```

## `accessory_for` review, first file (round 4)

Input: `Amazon4U/links.jsonl` from the user's LLM agent (7,668 lines, SHA-256
`b840797e69229b935684b13697862e0cf77ddc4880099335778d91a6fc832489`, written 01:34). An
earlier, different file sits in the export directory (`data/processed/accessory-links-mi-v2/links.jsonl`,
written 00:53: 226 linked sources, 525 targets). It was treated as an unfinished run and not
used. `data/reports/accessory-links-mi-v1/` is a review of the 01:34 file made before this
one, with the LLM agent's own yes/no marks (49 of 50); it is kept but is not the project
agent's check.

| Check | Result | Rule | Pass? |
|---|---|---|---|
| Mechanical review | 7,668 of 7,668 sources answered; 192 linked, 1,024 no target, 6,452 not an accessory; 534 links accepted, 0 rejected | every line well formed, evidence quoted from the source and naming the target | yes |
| Hand check, 50 links (seed 20261125), project agent | 45 of 50 (90%) | at least 90% | yes, exactly at the bar |
| Lift on training purchases | 7.1 (16 linked next purchases among 4,991 eligible events) | 1.5 or more | yes |
| Products linked | 1.6% (400 products) | at least 1% | yes |
| Hub check | top targets are four Shure SM58 listings (29 to 30 links each), then the SM7B and Zoom recorders | report | plausible: the SM58 is the most common target of microphone accessories |
| Coherency with the graph | no unknown products, no self-links | hard fail | yes |

The 5 wrong links share two patterns: a different model of the same family (an A25D clip
"for wired SM58" linked to wireless SM58 transmitters, twice; an X32 Compact case and an X32
lamp linked to the wrong X32 model), and a specification read as a product (".047uf" in a
wiring kit linked to capacitors). Hand-check rule: a bundle containing the named product, or
a universal stand or clip used with it, counts as correct.

Limits of this relation:

- 90% is the threshold itself. With 50 links the uncertainty is wide (roughly 79% to 96%
  for a 95% interval), so the true share could be below 90%.
- The lift rests on 16 linked purchases, so it is a rough number.
- LLM (user, 2026-11-26): `gemini-3.8-flash`, run by the user's own agent with the prompt in
  `docs/accessory-for-linking.md`. Settings (temperature and others) and the exact model
  build are not known and are recorded as unknown.

## `accessory_for` review, corrected file (round 5; links used in round 6)

After the first review the user asked their agent to fix the two mistake patterns (user,
2026-11-26: "two mistake patterns is cover, you can review it"). The agent rewrote
`Amazon4U/links.jsonl` in place (02:03, SHA-256
`a628c256e8a31feef6f5ff3cd336e5ccfba551c27bcd9ed8cf622573fd6dc152`). The first file is not
kept as a file; its accepted links stay in `data/reports/accessory-links-mi-v2/accepted.jsonl`.
A copy of the corrected file is frozen as `data/reports/accessory-links-mi-v3/links.jsonl`.

Change from the first file: 80 links removed, none added. 61 pointed to wireless products
(mostly wired-only clips and stands linked to wireless SM58 transmitters), 10 to capacitors
matched on a value such as ".047uf", and 8 to the wrong X32 mixer. One correct link was also
removed (a Mackie ProFX16 dust cover for the ProFX16 mixer).

| Check | Result | Rule | Pass? |
|---|---|---|---|
| Mechanical review | 7,668 of 7,668 answered; 185 linked, 1,001 no target, 6,482 not an accessory; 454 links accepted, 0 rejected | as before | yes |
| Hand check, 50 links (seed 20261125), project agent | 46 of 50 (92%) | at least 90% | yes |
| Lift on training purchases | 8.2 (16 linked next purchases among 4,841 eligible events) | 1.5 or more | yes |
| Products linked | 1.5% (380 products) | at least 1% | yes |
| Hub check | top targets are two Shure SM58 listings (29 to 30 links), then the SM7B and Zoom recorders; the top 10 targets hold 158 of 454 links (35%) | report | concentrated on microphones |
| Coherency with the graph | no unknown products, no self-links | hard fail | yes |

The two fixed patterns no longer appear in the sample. The 4 wrong links show a new pattern
and one old one: the target is another accessory, not the product (a pop filter "for AT2020"
linked to an isolation shield; a controller case linked to a Decksaver cover; a lavalier
microphone linked to another lavalier through its connector type), and one family mix-up (a
lavalier for the Sennheiser D1 bodypack linked to the D1 handheld system). Same hand-check
rule as the first file, plus: a target that is another accessory is wrong.

Limits: the sample is new, since the set it is drawn from changed, and 50 links still give a
wide range (roughly 81% to 97% for a 95% interval). Because links are concentrated on a few
targets, the sample is mostly microphone accessories. The lift rests on 16 purchases, from
about 11 distinct links (one source-target pair three times), so it shows a direction, not
a precise size. The hand-check rules (a bundle or a universal stand counts) were written
after seeing the round 4 sample. The mechanical review accepts a link when any one model
word of the evidence is in the target title, which let 2 of the 4 wrong links through. The
corrected `links.jsonl` is frozen as reviewed and the LLM is not called again.

## Review of rounds 1 to 5 and round 6 (2026-11-26)

Before committing, the user asked for a review ("before we commit, I want you to review your
work and graph we build"). Four reviewers on different models (Opus, Fable, Sonnet, Haiku)
read the code, the tables and this document. They found no data outside training in the
graph, and the numbers here matched the files. The user agreed to fix 8 findings and redo
the series hand check on a fresh sample ("ok, fix items 1 to 8 ..."). Round 6 holds the fixes:

1. Fake series from standards and part numbers: skipped (rule table above).
2. Series mixing leaf paths with the same last name: keyed by the full path.
3. "Vio-Music" not merged: fixed.
4. Checks not stopping a failed build, and checks that pass by design: the build now gates
   on the written rows; the by-design checks are named above.
5. "Validation is not read" was false: the build now parses the training CSV only.
6. Round 5 hand-check files had no verdicts: round 6's files hold them, with their source.
7. Brand prefix merging depended on set order (`PYTHONHASHSEED`): it now tries every
   spelling of a key in sorted order. On this data the output did not change.
8. Missing tests: added for thresholds, the build guards, accessory links outside training,
   train-only loading, the hyphen case, the hash seed, series codes and per-series sampling.

Not changed: the `brand_parent` code stays on record although the relation is dropped.
A reviewer said Drum Workshop is not owned by Roland; Roland bought it in 2022, so the entry
stays.

## SHACL check (2026-11-26 - 2026-11-27)

Rounds 6, 7 and 8 were checked with SHACL rules in Neo4j (Neosemantics): 0 violations on the
whole graph (163,642 triples in round 8; see `data/reports/kg-v3-shacl-mi-v3/real.json`). The rules
were first shown to catch planted errors (11 planted errors tested including reciprocal accessory pairing). SHACL checks shape, not truth.
See [`kg-v3-shacl-check.md`](kg-v3-shacl-check.md).

## Limits

- The hand checks were done by the agent, on 50 links each. The samples and verdicts are in
  the report files so the user can check them.
- Brand ownership in `BRAND_PARENTS` is from general knowledge, not the data. It is unused
  because the relation failed the lift test.
- Known series errors left in rounds 6 and 7, too few or too unclear for a rule: M-Audio "US"
  part numbers (2 products), tube type codes such as "ECC" (ECC82 and ECC83 tubes in one
  node), and doubtful brand merges such as Johnson Guitars holding harmonicas.
- The series rule finds only lines with a model code. Named lines without codes ("Super
  Slinky", "Player Stratocaster") are not found.
- Very large shared nodes (super-hubs): Certain shared attribute and family nodes link
  thousands of products (e.g. "color=black" links 6,104 products; "serves_family: guitar"
  links 3,370 products). These attribute and family links are unchanged since v2.2.0, as
  Draft 1 only limits the category hub. Step 3 link-type check decides whether attributes
  and families stay or are pruned during model graph construction.
- Missing metadata products: 23 training products (24,533 in table vs 24,556 in training set)
  have no brand, category or attributes in the raw metadata. Project rules prohibit synthetic
  or fabricated links for missing data; these products remain connected in the graph
  exclusively through their user purchase interactions.
- Model code readiness and execution gate: The model code cannot ingest the v3 graph yet,
  and `authorizes_training_or_runs: false` remains set by design until Step 3 authorization.

## Next

1. The KG-only and KG + GNN code reads this table (schema `amazon4u-graph-facts-v3`). That is
   step 3, together with the Draft 5 link-type check.
