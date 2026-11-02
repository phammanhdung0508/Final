# Research questions: decisions and evidence

> **Document status: current** (labelled 2026-10-30). Still in use. See the [docs index](README.md).

Status: **agreed in discussion with the user (2026-10-30)**. The user asked to "write it
down, with example and decision why RQ are being choose". **Frozen in
`amazon4u-protocol-v2.2.0` on 2026-11-02**, before any test result; how each question is
measured on test is in [`final-test-plan.md`](final-test-plan.md). The short version is in
the README under "Research questions".

The goal, in the user's words: to learn what a knowledge graph (KG) does in a
recommendation system. Each question must be unanswered today, measurable with this
data, about the KG, useful whether the answer is yes or no, and clear enough that someone
else would measure it the same way.

All evidence below comes from Musical_Instruments **training data only**, with the last
training purchase of each user standing in for "the next purchase". No test data was
read.

## Main question

> Does knowledge-graph information improve top-K recommendations over methods without it?

Answered two ways:

- (a) the same KG + GNN model with the product facts against the same model without them;
- (b) KG methods (KG-only, KG + GNN) against methods with no KG (Popularity, LightGCN).

**Why.** The user changed the wording on 2026-10-29 from "brand, category" to KG
information in general, to match the learning goal. The two-way split was added because
(b) alone mixes two differences: the facts and the model design. Validation already shows
the split matters. Without facts, KG + GNN drops about 14% (`docs/kg-gnn-graph-check-plan.md`,
runs 3 and 4), but LightGCN still scores highest (0.0313 against 0.0216).

**Example.** If KG + GNN beats its no-facts version but loses to LightGCN, the answer is
"the KG helps the model that uses it, but a strong model without a KG still wins".

**What "knowledge" means here (agreed 2026-10-30).** The KG methods use the **extended
graph** (brand, category, product attributes and instrument families). It replaces the
basic graph (brand and category only) as the KG for the research. The user wrote: "my pick
also extended. write it down, replace with basic one". The basic-graph models and their
validation results are kept as history, not deleted. KG + GNN on the extended graph needs
retraining, because the graph-check runs saved scores, not models. The change to the test
line-up is a protocol amendment, recorded before any test result exists. Reasons: KG-only gains about 28% on the extended graph, KG + GNN shows no
clear difference (−3% and −1%, intervals include zero), and four kinds of facts answer the
concern that two are thin. This choice is made after seeing validation results and must
be fixed before the test.

**Stated limit.** The KG is small: 4 relation types against 9 to 42 in the KGAT research
benchmarks and thousands in Amazon's product graph. Published work (KG4RecEval,
arXiv 2404.03164) also finds that KG recommenders often do no worse when the KG is
removed.

## RQ1. Similar products

> How often do the models suggest products of the same type as something the user already
> bought? Is that more or less than real shoppers, whose next purchase is the same type
> 19.1% of the time?

**Definition (agreed 2026-10-30).**

- **Same type (main check):** the product's most specific Amazon category, any brand.
  Example: a Fender and a Yamaha solid-body electric guitar are the same type. Colour,
  size and other attributes do not matter.
- **Second check:** one category level up, and never higher. Example: a solid-body and a
  hollow-body electric guitar match, because both sit under "Electric Guitars". The user
  limited it to one level to avoid broad groups such as "Musical Instruments". A product
  already in a second-level category stays at that level.
- An electric and a classical guitar are different types at both levels, because Amazon
  files them in separate branches all the way up. This is a stated limit.

**Example.** A model gives a guitar owner 10 suggestions, and 4 are solid-body guitars like
theirs. That is 40% same type, about twice the 19.1% real rate, so the model suggests the
same type too often.

**Why.**

- KG models know which products share a category, so they may suggest the same type more
  than shoppers want. Models without a KG learn it only from purchases.
- Brand is left out of "same type" and handled in RQ3, so the two questions do not
  overlap. The user pointed out that a Fender then a Yamaha guitar is similar.
- The user asked whether RQ1 is pointless because nobody buys the same product twice.
  RQ1 is about the same **type**, not the same product.
- Two checks: if both levels point the same way, the answer is more convincing.

**Change (2026-10-30).** An earlier wording split one-time products (guitars) from repeat
products (strings). That split was the agent's suggestion on 2026-10-26 and was carried
into the README without a clear decision by the user. The user questioned it, and it is
dropped: sorting 582 types would need a rule and a cut-off chosen by hand. Guitars and
strings can still appear in the write-up as examples.

**Evidence (training data only).**

| Check | Groups | Next purchase is the same | 
|---|---|---|
| Most specific category | 582 types | 19.1% |
| One level up | 159 groups | 33.2% |
| Two or more levels up (not used) | 83 groups | 57.6% |

- 97% of training products have a category (23,778 of 24,556). 92% sit 4 or more levels
  deep. The largest type, "Straps", holds under 3% of products.
- 98% of shoppers can be measured (56,418).
- Going two levels up was tested and rejected: it puts strings, picks and straps in one
  group and still keeps electric and classical guitars apart.
- In the test, about 56,000 shoppers × 10 suggestions give the suggestion rates. About
  2,250 correct suggestions are expected, roughly 430 of the same type.

**Limits.** 3% of products have no category and are left out. Amazon sometimes files the
same kind of product under different labels; 54 guitars are labelled only "Guitars".

## RQ2. Shoppers with few purchases

> Does the KG help shoppers with short purchase histories more than shoppers with long
> ones? Shoppers are grouped by training purchases (3, 4–5, 6–9, 10+). In each group,
> KG models are compared with models without a KG.

**Example.** Anna bought 3 things: a Fender guitar, a strap and a tuner. Ben bought 12:
guitars, strings, picks, pedals, cables and a capo. A model without a KG learns only from
who bought what, so it has plenty to go on for Ben and little for Anna. A KG model also
knows Anna's guitar is a Fender and a guitar, so it can link her to other Fender products
and guitar accessories. If the KG works as claimed, its advantage is bigger for Anna than
for Ben.

**Why.** It tests a common claim for KGs: product facts fill in when purchase data is
thin. The user chose it over "less popular products" and "variety" because it was the
easiest to picture and the most useful.

**Evidence.**

| Training purchases | Shoppers | Share | Expected correct suggestions in test (at ~4%) |
|---|---|---|---|
| 3 | 16,965 | 30% | ~680 |
| 4–5 | 17,281 | 30% | ~690 |
| 6–9 | 13,306 | 23% | ~530 |
| 10+ | 9,887 | 17% | ~400 |

**Limit.** The dataset keeps only users with at least 5 ratings, so every shopper has at
least 3 training purchases. New shoppers with 0 to 2 purchases are not covered.

## RQ3. Brand loyalty

> Can models detect brand-loyal shoppers? For shoppers who repeatedly buy one brand, do
> the models recommend that brand more than for other shoppers, and do they weigh brand
> more than product type? Is that closer to what loyal shoppers actually buy, and do KG
> models do this better than models without a KG?

**Example.** A shopper bought Fender strings and a Fender cable. A good model notices and
suggests more Fender products to this shopper, but not to a shopper who switches brands
every time.

**Definition.** A loyal shopper bought the same brand **2 or more times** before the next
purchase. Also reported with 3 or more as a check. This must stay fixed before the test.

**Why.**

- Brand is one of the KG facts, so it shows how the KG model uses them. It does not prove
  cause on its own: LightGCN can learn brand patterns from purchases alone. Part (a) of
  the main question, with and without facts, is the fairer test.
- The user reworded it from "do models suggest the same brand" to "can models detect
  loyal shoppers", which asks whether models suggest the brand **to the right people**.
- 2 or more was chosen because the group stays large and the loyalty is already clear.

**Evidence.**

| Loyal means | Shoppers | Next purchase from a past brand | By chance |
|---|---|---|---|
| 2+ times | 13,016 (23%) | 22% | 6% |
| 3+ times | 3,475 (6%) | 28% | 8% |
| 4+ times | 1,282 (2%) | 31% | 10% |

Other shoppers return to a past brand 10% of the time (2% by chance). Loyal shoppers'
next purchase is the same **type** 29% of the time and from a past **brand** 22%, so even
loyal shoppers follow type a little more than brand. That is the benchmark for "do models
weigh brand more than type".

**Limits.** 31% of products have no brand, so they are left out of brand counts. About 100
correct same-brand suggestions are expected among loyal shoppers in the test, so those
intervals will be wide.

## Dropped (future work)

- **Complementary products** (strings or a capo after a guitar). Dropped 2026-10-30 at the
  user's call: the data has no reliable answer key. Amazon's `bought_together` field is
  empty for all 213,593 products. The instrument-family facts are a title rule, cover only
  39% of products and were never checked by hand (one sample tagged a "Bass Guitar Nut"
  as guitar only). Real next purchases link to an earlier purchase this way 6.8% of the
  time, against 5.2% for a random product. Instrument owners show a clearer signal (11.1%
  against 5.7%), but the user judged the question not worth keeping on this data.
- **Old against recent interests.** Proposed by the user and dropped: it is about time,
  not the KG, none of the four models uses purchase order, so the answer is mostly
  predictable, and many users have too short a history.
- **Re-buying the exact same product.** The training data has no repeat purchase of the
  same product by the same user, and evaluation removes items a user already rated.

## How they are answered

- Every question is answered from one test run, per category and feedback condition.
- Part (a) of the main question needs the no-facts KG + GNN in the test run. Runs 3 and 4
  did not save their models, so this needs retraining, a code change to save the model,
  and approval.
- KG + GNN on the extended graph (the agreed KG) needs retraining with its model saved.
  KG-only on the extended graph needs no training.
- Test contrasts beyond the frozen list need a protocol amendment before the test.

## Previous version (2026-10-27)

Kept for the record. Replaced by the version above on 2026-10-30.

- Main question: does knowledge-graph information (brand, category) improve top-K
  recommendations over methods without it?
- RQ1. Similar products: same sub-category **with matching details such as brand**.
- RQ2. Complementary products: correct recommendations from a different sub-category.
- RQ3. Brand loyalty: products from brands the user bought before, compared with how often
  users return to a brand.
- It said all four are answered from the already-trained models with no retraining. That
  no longer holds if part (a) or the extended graph is adopted.
