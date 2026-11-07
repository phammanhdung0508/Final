# RQ4 proposal: recommending new products (not planned, not run)

> **Document status: proposal** (labelled 2026-11-05). Not part of any plan. See the [docs index](README.md).

Status: **proposal only.** The user chose to record this as a possible question, not as a
next step (2026-11-05): "It worth to know potential RQ but it create a lot of work for me
when i still uncertain and fully understand about RQ1 - 3." Nothing here is approved, frozen
or scheduled. It does not change the frozen v2.2.0 questions or plan
([`research-questions.md`](research-questions.md), [`final-test-plan.md`](final-test-plan.md)),
and the Musical_Instruments test results ([`final-test-results.md`](final-test-results.md))
do not answer it.

## The question

> **RQ4.** When a product has no sales yet, can the knowledge graph still recommend it to
> the right shoppers, and how does that compare with recommending popular products?

## Example

A shop adds a new Fender guitar strap today, and nobody has bought it yet. Anna bought a
Fender guitar and a Fender tuner last month.

- **LightGCN** cannot suggest the strap. It learns each product only from who bought it,
  and nobody bought the strap.
- **The current KG + GNN** cannot suggest it either. It also learns a separate profile for
  each product from its sales.
- **KG-only** can suggest it. The strap's facts (brand Fender, type strap) match Anna's
  past purchases.

The model never learns from the strap's own sales. It uses older sales of other products
("Anna buys Fender") and the strap's facts ("strap, Fender"). The strap's later sales are
used only afterwards, to mark whether the suggestion was right.

## Why it matters

- Shops add products all the time. A system that ignores a product until someone buys it
  by chance misses those sales.
- For a brand-new product, the facts in the KG are the only information available. This
  is where a KG should help most, and where a model that learns only from sales cannot
  compete.
- The final test found that the KG changes what is suggested but does not make it more
  accurate for products that already have sales. RQ4 asks about the case the test left
  out.

## Why the current test does not answer it

The test left out targets whose product had no training sales: 106 of about 57,000 test
purchases (all ratings) and 237 (ratings 4+). With ratings 4+, a product rated only 1 to
3 stars in training also counts as new. These are too few for a study, and the learned
models cannot score them.

## How it would be tested

This is the standard **strict item cold-start split** used in recommendation research:

1. Pick about 20% of products at random, grouped by product, with a fixed seed.
2. Remove every sale of those products from training. Keep their facts in the KG.
3. Split the hidden products into two halves: cold validation and cold test.
4. Rank with full candidate lists and report three slices: cold (hidden products only),
   warm (normal products only) and all products together. Always remove each shopper's
   training items.

A time-based split (products first sold after a date) is more realistic. This data has
too few such products for it.

Published examples of the random split: CLCRec (Wei et al., 2021), GPatch (2022),
ALDI (SIGIR 2023), ColdLLM (2024) and "Keeping the Index Open" (2026). DropoutNet and
Heater are the usual comparison models.

## What it would take

| Size | Work |
|---|---|
| Small | Hidden-product split; compare KG-only with Popularity only. No model change, no GPU. |
| Full | Also change the KG + GNN to build a new product's profile from its facts, and add DropoutNet or Heater as rivals. Needs retraining. |

Either size needs its own plan, approved and frozen before any test. Under the project
rules, new-product results also need checks that the model really uses facts and no
learned profile for hidden products (see `AGENTS.md`, "Feedback, candidates and cold
start"). The Musical_Instruments test split is used up for model choices; new work would
use validation data, then a new frozen plan.

## Sources

- [CLCRec: Contrastive Learning for Cold-Start Recommendation](https://arxiv.org/pdf/2107.05315)
- [ColdLLM: Large Language Model Simulator for Cold-Start Recommendation](https://arxiv.org/pdf/2402.09176)
- [ALDI: Aligning Distillation for Cold-start Item Recommendation](https://web.comp.polyu.edu.hk/xiaohuang/docs/2023SIGIR_Feiran.pdf)
- [GPatch: Patching Graph Neural Networks for Cold-Start Recommendations](https://arxiv.org/pdf/2209.12215)
- [Keeping the Index Open (2026)](https://arxiv.org/html/2608.24079)
