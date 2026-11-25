# `accessory_for` links with an outside LLM agent (v3.0.0, O5)

> **Document status: agreed** (2026-11-25). Part of Draft 2 in
> [`protocol-v3-amendment-proposal.md`](protocol-v3-amendment-proposal.md), approved with
> protocol `amazon4u-protocol-v3.0.0`.

User decision (2026-11-25): "accessory_for I can ask my other llm to link. your job is provide
prompt and tool agent can use, finally review it." The user runs their own LLM agent. This
project supplies the tools, the prompt and the review. The user approved the export on
real data on 2026-11-25 (step 1 below).

## Roles

| Who | Does |
|---|---|
| Agent (this project) | Exports the catalogue, writes the prompt, reviews the output |
| User's LLM agent | Reads each source product, searches for its target, writes one JSON line per source |
| User | Runs their agent; checks the 50-link hand-check sample with the agent's review |

## Steps

1. Export (real data, needs approval), from `Amazon4U/`:
   `.venv/bin/python -m scripts.accessory_links export --data <dataset dir> --manifest-sha256 <sha> --meta 'data/raw/raw_meta_Musical_Instruments/*.parquet' --facts <facts dir> --out data/processed/accessory-links-mi-v2`.
   It writes `catalog.jsonl` (every training product: id, title, brand, leaf category,
   features and description, each cut to 1,500 characters) and `sources.jsonl` (products whose
   **title** contains "for", "fits", "compatible with", "works with", "designed for" or
   "replacement for"). It refuses an existing output directory.

   Done 2026-11-25 (user approved the export): `data/processed/accessory-links-mi-v2/`, 24,556
   products, 7,668 sources (31%). A first export searched all text and offered 20,076 products
   (82%), mostly ordinary prose such as "great for beginners"; it is kept as
   `accessory-links-mi-v1/` and not used. Peak memory 0.8 GB, 8 seconds. The directory is
   git-ignored. Brands are the current unmerged ones; links point to product ids, so they stay
   valid after O1.
2. The user gives their agent the prompt below, shell access to `Amazon4U/`, and the export
   directory. The agent writes `links.jsonl`.
3. Review: `.venv/bin/python -m scripts.accessory_links review --dir <export dir> --links links.jsonl --out data/reports/accessory-links-mi-v1`.
   It writes `report.json`, `accepted.jsonl`, `missing_sources.json` and `hand-check.md`.
4. The project agent reads the report and the 50-link sample, marks each sample link correct or
   not, and shows the result to the user. Draft 1 threshold: at least 90% correct. Draft 2
   rule: lift of 1.5 or more and at least 1% of products linked. If either fails,
   `accessory_for` is left out of the v3.0.0 graph and that is recorded.

## Mechanical review checks (`review`)

Each line is rejected and counted if: it is not JSON; its source is not in `sources.jsonl`;
the source appears twice; the status is not one of `linked`, `no_target`, `not_accessory`;
`linked` has no targets or another status has targets. Each target is rejected if: it is not a
catalogue product; it is the source itself; it repeats; its evidence is not an exact quote from
the source's text; or the quote does not name the target (a model word with a digit must
appear in the target's title, otherwise a word of 4 or more letters that is not generic). The
report also lists sources never answered and the 10 most-linked targets (a hub check).

## Prompt for the user's LLM agent

```text
You are linking accessories to the products they are made for, in an Amazon Musical
Instruments catalogue. Work only from the files and commands below. Do not use the internet
or your own memory of products to invent links.

Files (in <EXPORT_DIR>):
- sources.jsonl: one {"source": "<parent_asin>"} per line. Process every line, in order.
- catalog.jsonl: every product you may link to. Do not read it whole; use the commands.

Commands (run from the Amazon4U folder):
- .venv/bin/python -m scripts.accessory_links get --dir <EXPORT_DIR> <parent_asin>
  Prints one product: title, brand, category, features, description.
- .venv/bin/python -m scripts.accessory_links search --dir <EXPORT_DIR> [--brand <brand>] <model words>
  Prints up to 10 products whose title contains every model word. "P-45" and "P45" match.

For each source:
1. Run `get` on it. Decide if it is an accessory, part or add-on made for specific other
   products (strings for a guitar model, a pedal for a keyboard model, a case for a model).
   General accessories ("for guitar", "for all keyboards") are NOT links: answer not_accessory.
2. If it names specific target models, run `search` for each, with the brand when the text
   gives one. Pick only products that are clearly the named model. A bundle or a different
   model with a similar name is not a match. Never link a product to itself.
3. If no catalogue product is the named model, answer no_target.

Write exactly one JSON line per source to links.jsonl, appending as you go:
{"source": "<id>", "status": "linked" | "no_target" | "not_accessory",
 "targets": [{"target": "<id>", "evidence": "<exact words copied from the source's text that name this target>", "confidence": "high" | "medium"}]}

Rules:
- targets is [] unless status is linked.
- evidence must be copied exactly from the source's title, features or description, for
  example "for Yamaha P-45". Lines whose evidence is not an exact quote are rejected.
- At most 10 targets per source. If more models fit, keep the 10 named most clearly.
- If unsure, use "medium" or leave the target out. A missed link costs less than a wrong one.
- If you stop, resume after the last source already in links.jsonl. Never rewrite earlier lines.
```

## Data boundaries

The catalogue holds training products and their metadata text only: no purchases, ratings,
reviews, `bought_together`, validation or test data. Targets are training products, so every
link joins two nodes already in the training graph. The search tool returns titles, brands and
categories only.

## Limits

- The user's LLM is outside this project: its model, version and settings must be recorded
  with the output, and `links.jsonl` is frozen once reviewed. It is never called again during
  experiments.
- The review's checks are mechanical. A link can pass them and still be wrong; the hand check
  is the accuracy measure.
- Source count and cost on real data are not measured yet. Electronics has 15 times more
  products and needs its own export and run.
