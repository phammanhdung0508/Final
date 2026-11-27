"""The v3.0.0 graph facts: brand resolution (O1), leaf categories only (O2) and new links (O5).

Rules are fixed in `docs/kg-v3-graph-build.md` before any v3.0.0 result. Input is the
KG-v2 + C graph for training products only: KG-v2 brands and attributes, attempt C's
instrument roles, the KG-v1 category paths and each product's title.

- **O1 brands.** Names that differ only in case, punctuation, spacing or a trailing company
  word ("Inc.", "Corp.", "Music") are one brand (`suffix` rule). A name that is another
  name plus trailing descriptor words ("Gator Frameworks", "Meinl Percussion") joins it
  when the two share a leaf category (`prefix` rule). `ALIASES` covers known misses. Each
  group takes the name with the most products.
- **O2 categories.** Each product links to its deepest category only; the graph builder
  still adds the full category tree above it.
- **O5 `series`.** The first model code in a title ("EXL110", "SM58", "PSR-E243") gives
  the product the series of the code's letters within its brand and leaf category
  ("daddario:exl / Guitars > Strings > Electric Guitar Strings"); see `series_of` for which
  codes count. A code the brand uses in `CATALOGUE_LEAVES` or more leaf categories is a
  part-number prefix and gives no series. A series node is kept when it has 2 or more
  products, so every product in it links to the others.
- **O5 `brand_parent`.** `BRAND_PARENTS`, a hand-made list of owned brands, as Brand to
  Brand links. It failed its lift test, so the build drops it; the code stays on record.
- **O5 `accessory_for`.** Reviewed links from the user's outside LLM agent (`--accessory`),
  accessory product to the product it is made for.

A relation that fails its lift test is dropped. The table is written only when every
Draft 1 threshold passes on the rows that would be written.

The table rows are `(subject, relation, value)`. The subject is a product id, except for
`brand_parent`, whose subject is the child brand.

Usage: python -m scripts.kg_v3_graph --data <dataset dir> --manifest-sha256 <sha> \\
    --meta '<raw_meta glob>' --facts <kg-v2 facts dir> --out <new dir> --report <new dir>
"""

import argparse
import glob
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

SCHEMA = 'amazon4u-graph-facts-v3'
TABLE = 'graph-facts.parquet'
MANIFEST = 'graph-facts-manifest.json'
PRODUCT_RELATIONS = ('category', 'brand', 'attribute', 'is_family', 'serves_family', 'series', 'accessory_for', 'has_accessory')
RELATIONS = PRODUCT_RELATIONS + ('brand_parent',)
SAMPLE_SIZE, SAMPLE_SEED = 50, 20261125
# A code a brand uses in this many leaf categories is a catalogue prefix, not a product line.
CATALOGUE_LEAVES = 3

COMPANY_WORDS = frozenset({
    'inc', 'incorporated', 'corp', 'corporation', 'co', 'company', 'ltd', 'limited', 'llc', 'gmbh',
    'usa', 'us', 'international', 'mfg', 'manufacturing', 'enterprises', 'industries', 'products',
    'group', 'music', 'musical', 'instrument', 'instruments'})
DESCRIPTOR_WORDS = frozenset({
    'accessories', 'guitar', 'guitars', 'amps', 'amplification', 'audio', 'percussion', 'case', 'cases',
    'gear', 'stands', 'strings', 'drums', 'engineering', 'electronics', 'labs', 'woodwinds', 'accordions',
    'pianos', 'keyboards', 'pro', 'professional', 'pickups', 'effects', 'microphones', 'frameworks',
    'leathers'})
MIN_PREFIX_CHARS = 4
# Known variants the two rules miss, as brand key -> brand key (both keys of `brand_key`).
ALIASES = {'dunlop': 'jimdunlop', 'cfmartin': 'martin'}
# Letters of a model code that are units or connectors, not a product line.
NOT_SERIES = frozenset({
    'mm', 'cm', 'in', 'ft', 'mp', 'usb', 'xlr', 'ts', 'trs', 'db', 'hz', 'khz', 'ac', 'dc', 'aa', 'aaa',
    'cd', 'led', 'hd', 'pc', 'ch', 'pcs', 'pack', 'midi', 'size', 'no', 'vol', 'gen', 'mk', 'mkii', 'ver',
    'v', 'x', 'w', 'oz', 'lb', 'lbs', 'kg', 'ohm', 'ohms', 'watt', 'watts', 'key', 'keys', 'string', 'pc',
    'piece', 'set', 'sets', 'inch', 'feet', 'foot', 'meter', 'ipad', 'iphone', 'ios', 'mac', 'dmx'})
# Whole codes that are a standard, not a product line: IP65 water rating, TA4F mini-XLR plug.
SPEC_CODE = re.compile(r'IP\d\d|TA\d[FM]')
# A brand's catalogue prefix inside one leaf category, holding several product lines.
CATALOGUE_CODES = frozenset({'vandoren:cr'})
# Owned brand -> owner, by brand key. Ownership as of the 2023 metadata snapshot.
BRAND_PARENTS = {
    'squier': 'Fender', 'jackson': 'Fender', 'evh': 'Fender', 'charvel': 'Fender', 'presonus': 'Fender',
    'bigsby': 'Fender',
    'epiphone': 'Gibson', 'kramer': 'Gibson', 'steinberger': 'Gibson', 'maestro': 'Gibson',
    'mesaboogie': 'Gibson',
    'mxr': 'JIM DUNLOP', 'wayhuge': 'JIM DUNLOP', 'crybaby': 'JIM DUNLOP',
    'sterlingbymusicman': 'Ernie Ball', 'musicman': 'Ernie Ball',
    'line6': 'Yamaha', 'ampeg': 'Yamaha', 'steinberg': 'Yamaha',
    'boss': 'Roland', 'drumworkshop': 'Roland',
    'latinpercussion': 'Drum Workshop, Inc.', 'pdp': 'Drum Workshop, Inc.', 'slingerland': 'Drum Workshop, Inc.',
    'ovation': 'Drum Workshop, Inc.',
    'evans': "D'Addario", 'promark': "D'Addario", 'planetwaves': "D'Addario", 'rico': "D'Addario",
    'ricobydaddario': "D'Addario", 'royalbydaddario': "D'Addario",
    'vicfirth': 'Avedis Zildjian Company',
    'ibanez': 'Hoshino Gakki', 'tama': 'Hoshino Gakki',
    'behringer': 'Music Tribe', 'tcelectronic': 'Music Tribe', 'tchelicon': 'Music Tribe', 'midas': 'Music Tribe',
    'bugera': 'Music Tribe', 'klarkteknik': 'Music Tribe', 'labgruppen': 'Music Tribe', 'turbosound': 'Music Tribe',
    'akaiprofessional': 'inMusic', 'akai': 'inMusic', 'alesis': 'inMusic', 'maudio': 'inMusic',
    'numark': 'inMusic', 'rane': 'inMusic', 'denondj': 'inMusic', 'altoprofessional': 'inMusic',
    'stanton': 'inMusic',
    'jbl': 'Harman', 'akg': 'Harman', 'soundcraft': 'Harman',
    'gibraltar': 'KMC Music', 'toca': 'KMC Music',
    'neumann': 'Sennheiser', 'guild': 'Cordoba Music Group', 'vox': 'Korg',
    'ludwig': 'Conn-Selmer', 'vincentbach': 'Conn-Selmer', 'bach': 'Conn-Selmer'}

_BRAND_ROLE_RE = re.compile(
    r'\s*\((?:Author|Artist|Composer|Arranger|Editor|Illustrator|Foreword|Narrator|Contributor)[^)]*\)',
    re.IGNORECASE
)
_BRAND_FORMAT_RE = re.compile(r'\s+Format:.*', re.IGNORECASE)


def strip_brand_roles(name):
    """Strip role notes such as '(Author)' and '(Artist)', and format annotations, from a brand name."""
    if not name:
        return name
    clean = _BRAND_ROLE_RE.sub('', name)
    clean = _BRAND_FORMAT_RE.sub('', clean).strip().rstrip(' ,;:-')
    return clean if clean else name


def brand_words(name):
    """The name's lowercase words without trailing company words, keeping at least one word.

    Punctuation splits words, so "Vio-Music" and "Vio Music" both lose "music"; the key
    joins the words, so "Pro-Tec" and "Pro Tec" are one key.
    """
    w = re.findall(r'[a-z0-9]+', unicodedata.normalize('NFKC', name or '').casefold())
    while len(w) > 1 and w[-1] in COMPANY_WORDS:
        w.pop()
    return tuple(w)


def brand_key(name):
    return ''.join(brand_words(name))


def _canonical(counts, names):
    return min(names, key=lambda n: (-counts[n], n))


def resolve_brands(product_brand, product_leaf):
    """`({name: canonical name}, [merge records])` for the brand names of `product_brand`."""
    raw_counts = Counter(product_brand.values())
    orig_to_clean = {name: strip_brand_roles(name) for name in raw_counts}
    counts = Counter()
    for name, cnt in raw_counts.items():
        counts[orig_to_clean[name]] += cnt

    by_key = defaultdict(set)
    for name in counts:
        by_key[brand_key(name)].add(name)
    parent = {k: k for k in by_key}

    def root(k):
        while parent[k] != k:
            k = parent[k]
        return k

    rule = {}
    key_words = {k: sorted({brand_words(n) for n in names}) for k, names in by_key.items()}
    key_leaves = defaultdict(set)
    for p, name in product_brand.items():
        cname = orig_to_clean[name]
        if p in product_leaf:
            key_leaves[brand_key(cname)].add(product_leaf[p])
    for long_key, splits in sorted(key_words.items()):
        best = None
        for long_words in splits:
            for n in range(len(long_words) - 1, 0, -1):
                short_key = ''.join(long_words[:n])
                if (short_key in by_key and len(short_key) >= MIN_PREFIX_CHARS
                        and set(long_words[n:]) <= DESCRIPTOR_WORDS and key_leaves[short_key] & key_leaves[long_key]):
                    best = short_key
                    break
            if best:
                break
        if best:
            parent[long_key] = best
            rule[long_key] = 'prefix'
    for alias, target in sorted(ALIASES.items()):
        if alias in by_key and target in by_key and root(alias) != root(target):
            parent[root(alias)] = root(target)
            rule[alias] = 'alias'
    groups = defaultdict(set)
    for k in by_key:
        groups[root(k)].update(by_key[k])
    canonical_clean = {}
    for root_k, names in groups.items():
        target = _canonical(counts, by_key[root_k])
        for name in names:
            canonical_clean[name] = target

    canonical = {}
    for orig_name, clean_name in orig_to_clean.items():
        canonical[orig_name] = canonical_clean[clean_name]

    merges = []
    for name in sorted(canonical):
        if canonical[name] != name:
            clean_name = orig_to_clean[name]
            clean_k = brand_key(clean_name)
            into_k = brand_key(canonical[name])
            if clean_k != into_k:
                label = rule.get(clean_k) or rule.get(into_k) or 'suffix'
            elif orig_to_clean[name] != name and brand_key(clean_name) == brand_key(canonical[name]):
                label = 'role_note'
            else:
                label = 'suffix'
            merges.append({'name': name, 'into': canonical[name], 'products': raw_counts[name], 'rule': label})
    return canonical, merges


def rough_variants(names):
    """W2's check: groups of names equal after casefold, punctuation and company-word removal."""
    groups = defaultdict(set)
    for name in names:
        w = [x for x in re.sub(r'[^\w\s]', ' ', name.casefold()).split()]
        while len(w) > 1 and w[-1] in COMPANY_WORDS:
            w.pop()
        groups[' '.join(w)].add(name)
    return sorted(sorted(g) for g in groups.values() if len(g) > 1)


TRIGGERS = frozenset({'for', 'fits', 'fit', 'compatible', 'replacement', 'works', 'designed', 'with'})


def series_of(title, brand):
    """`'<brand key>:<code letters>'` from the first model code in `title`, else None.

    A model code is a word of 2 or more uppercase letters and then a digit ("EXL110",
    "PSR-E243"). Only the title before "for", "with", "compatible" and similar words is
    read, so an accessory does not take the code of the product it fits. Letters that are
    the brand's initials or start of its name, and a code after "#", are a company part
    number, not a line. `SPEC_CODE` standards and `CATALOGUE_CODES` give no series.
    """
    if not brand:
        return None
    skip = set(brand_words(brand))
    key = brand_key(brand)
    initials = ''.join(w[0] for w in brand_words(brand))
    text = unicodedata.normalize('NFKC', title or '').replace('\u2019', "'")
    for found in re.finditer(r"[A-Za-z0-9]+(?:[-./'][A-Za-z0-9]+)*", text):
        w = re.sub(r"[-./']", '', found.group())
        if w.lower() in TRIGGERS:
            break
        if w.lower() in skip or text[found.start() - 1:found.start()] == '#' or SPEC_CODE.fullmatch(w):
            continue
        m = re.match(r'([A-Za-z]{2,})\d', w)
        if not m or not m.group(1).isupper():
            continue
        letters = m.group(1).lower()
        if letters in NOT_SERIES or letters == initials or key.startswith(letters):
            continue
        code = f'{key}:{letters}'
        return None if code in CATALOGUE_CODES else code
    return None


def leaf_label(path):
    """The category path below "Musical Instruments", so equal leaf names stay apart."""
    parts = json.loads(path[2:])
    return ' > '.join(parts[1:] or parts)


def leaf_category(paths):
    return max(paths, key=lambda p: len(json.loads(p[2:]))) if paths else None


def fact_rows(products, brands, attributes, roles, categories, titles):
    """The v3.0.0 rows and the brand merge records, for training `products` only.

    `brands` and `attributes` are KG-v2 facts, `roles` maps a product to
    `(is_families, serves_families)`, `categories` to its KG-v1 path prefixes and `titles`
    to its title.
    """
    products = sorted(products)
    leaves = {p: leaf_category(categories.get(p)) for p in products if categories.get(p)}
    canonical, merges = resolve_brands({p: brands[p] for p in products if p in brands}, leaves)
    brand = {p: canonical[brands[p]] for p in products if p in brands}
    codes = {p: c for p in products if p in leaves and (c := series_of(titles.get(p), brand.get(p)))}
    spread = defaultdict(set)
    for p, c in codes.items():
        spread[c].add(leaves[p])
    series = {p: f'{c} / {leaf_label(leaves[p])}' for p, c in codes.items() if len(spread[c]) < CATALOGUE_LEAVES}
    sizes = Counter(series.values())
    rows = set()
    for p in products:
        if p in leaves:
            rows.add((p, 'category', leaves[p]))
        if p in brand:
            rows.add((p, 'brand', brand[p]))
        rows.update((p, 'attribute', a) for a in attributes.get(p, ()))
        is_, serves = roles.get(p, ((), ()))
        rows.update((p, 'is_family', f) for f in is_)
        rows.update((p, 'serves_family', f) for f in serves)
        if sizes.get(series.get(p), 0) >= 2:
            rows.add((p, 'series', series[p]))
    present = {brand_key(b): b for b in set(brand.values())}
    for child_key, owner in sorted(BRAND_PARENTS.items()):
        child = present.get(child_key)
        owner = present.get(brand_key(owner), owner)
        if child and child != owner:
            rows.add((child, 'brand_parent', owner))
    return sorted(rows), merges


def check_coherency(rows, products):
    """Problems that fail the build: unknown subjects, bad category ids, broken parent links."""
    from scripts.differentiable_models import validate_category_id
    problems = Counter()
    products = set(products)
    brands = {v for _, r, v in rows if r == 'brand'}
    seen = set()
    for s, r, v in rows:
        if (s, r, v) in seen:
            problems['duplicate_row'] += 1
        seen.add((s, r, v))
        if r not in RELATIONS:
            problems['unknown_relation'] += 1
        elif r == 'brand_parent':
            if s not in brands:
                problems['parent_link_from_unknown_brand'] += 1
        elif s not in products:
            problems['unknown_product'] += 1
        elif r in ('accessory_for', 'has_accessory') and (v not in products or v == s):
            problems['bad_accessory_target'] += 1
        if not isinstance(v, str) or not v:
            problems['empty_value'] += 1
        if r == 'category':
            try:
                validate_category_id(v)
            except ValueError:
                problems['bad_category_id'] += 1
    per_product = Counter(s for s, r, _ in rows if r == 'category')
    problems['products_with_several_categories'] = sum(n > 1 for n in per_product.values())
    owners = defaultdict(set)
    for s, r, v in rows:
        if r == 'brand_parent':
            owners[s].add(v)
    problems['brands_with_several_owners'] = sum(len(v) > 1 for v in owners.values())
    for start in owners:
        seen_chain, b = {start}, start
        while owners.get(b):
            b = next(iter(owners[b]))
            if b in seen_chain:
                problems['owner_cycle'] += 1
                break
            seen_chain.add(b)
    fwd = {(s, v) for s, r, v in rows if r == 'accessory_for'}
    bwd = {(v, s) for s, r, v in rows if r == 'has_accessory'}
    if fwd != bwd:
        problems['unmatched_accessory_bijection'] = len(fwd ^ bwd)
    return {k: n for k, n in sorted(problems.items()) if n}


def measures(products, category_links, brand, attribute_products, family_products):
    """Draft 1 measures for one graph. `category_links` maps a product to its linked categories."""
    n = len(products)
    per_brand = Counter(brand.values())
    hub = Counter(c for cats in category_links.values() for c in cats)
    tree = Counter(a for cats in category_links.values() for a in {a for c in cats for a in _ancestors(c)})
    categorised = [p for p in products if category_links.get(p)]
    return {
        'products': n,
        'share_with_category': len(categorised) / n,
        'share_with_brand': sum(p in brand for p in products) / n,
        'share_with_attribute': len(attribute_products & set(products)) / n,
        'share_with_family': len(family_products & set(products)) / n,
        'brand_nodes': len(per_brand),
        'brand_nodes_with_two_or_more_products_share': sum(c >= 2 for c in per_brand.values()) / len(per_brand),
        'rough_rule_brand_variant_groups': len(rough_variants(per_brand)),
        'category_links_per_categorised_product': sum(len(category_links[p]) for p in categorised) / len(categorised),
        'max_category_links_per_product': max(len(category_links[p]) for p in categorised),
        'largest_category_node': hub.most_common(1)[0][0],
        'largest_category_node_product_share': hub.most_common(1)[0][1] / n,
        'largest_category_tree_node_below_root': tree.most_common(1)[0][0] if tree else None,
        'largest_category_tree_node_below_root_product_share': tree.most_common(1)[0][1] / n if tree else 0.0,
    }


def _ancestors(category):
    """The category and the nodes above it that the graph builder adds, without the root."""
    parts = json.loads(category[2:])
    return [f'c:{json.dumps(parts[:i], ensure_ascii=False)}' for i in range(2, len(parts) + 1)]


def fact_sharing(products, facts):
    """Linkability (Hogan §7.2.1): share of products that share a fact node with another product.

    `facts` maps a relation to `{product: values}`. Gives the share over all relations and
    for each relation alone.
    """
    def share(maps):
        holders = defaultdict(set)
        for values in maps:
            for p, vs in values.items():
                for v in vs:
                    holders[(id(values), v)].add(p)
        linked = set().union(*(h for h in holders.values() if len(h) >= 2)) if holders else set()
        return len(linked & set(products)) / len(products)
    return {'all_relations': share(list(facts.values())), **{r: share([v]) for r, v in facts.items()}}


def thresholds(before, after, coherency):
    """Draft 1's mechanical thresholds, measured on the table that is written.

    The hand checks are judged by a person after the build, from its hand-check tables.
    """
    checks = {
        'coherency': not coherency,
        'brand_name_variants_at_most_10': after['rough_rule_brand_variant_groups'] <= 10,
        'one_category_link_per_categorised_product': after['max_category_links_per_product'] == 1,
        'largest_category_node_at_most_half': after['largest_category_node_product_share'] <= 0.5,
        'brands_with_two_or_more_products_share_higher':
            after['brand_nodes_with_two_or_more_products_share'] > before['brand_nodes_with_two_or_more_products_share'],
    }
    for k in ('category', 'brand', 'attribute', 'family'):
        checks[f'{k}_completeness_not_lower'] = after[f'share_with_{k}'] >= before[f'share_with_{k}']
    return checks


def group_lift(events, group, brand, weights, *, draws=20, seed=20261027):
    """Lift of "next product is another brand of an owner group already in the history"."""
    rng = random.Random(seed)
    population, cum = list(weights), list(weights.values())
    linked = chance = eligible = 0

    def hit(held, held_brands, p):
        return group.get(p) in held and brand.get(p) not in held_brands

    for history, nxt in events:
        held = {group[p] for p in history if p in group}
        if not held:
            continue
        held_brands = {brand.get(p) for p in history}
        eligible += 1
        linked += hit(held, held_brands, nxt)
        chance += sum(hit(held, held_brands, p) for p in rng.choices(population, cum, k=draws)) / draws
    if not eligible:
        return {'events_with_history_value': 0}
    return {'events_with_history_value': eligible, 'linked_rate': linked / eligible,
            'random_rate': chance / eligible, 'lift': (linked / chance) if chance else None}


def owner_groups(rows):
    """`{product: top owner}` for products whose brand is in an owner group of 2 or more brands."""
    owner = {s: v for s, r, v in rows if r == 'brand_parent'}

    def top(b):
        while b in owner:
            b = owner[b]
        return b
    brand = {s: v for s, r, v in rows if r == 'brand'}
    members = defaultdict(set)
    for b in set(brand.values()):
        members[top(b)].add(b)
    return {p: top(b) for p, b in brand.items() if len(members[top(b)]) >= 2}, brand


def sample(items, size=SAMPLE_SIZE, seed=SAMPLE_SEED):
    items = sorted(items)
    return random.Random(seed).sample(items, min(size, len(items)))


def _cell(text, n=110):
    return (text or '').replace('|', '/').replace('\n', ' ')[:n]


def hand_check_tables(rows, merges, titles):
    """Markdown tables for the Draft 1 hand checks, 50 random items each (seed 20261125).

    Series are sampled by node, one pair of products per node, so a large series counts no
    more than a two-product one. Relations absent from `rows` get no table.
    """
    by_brand, by_series = defaultdict(list), defaultdict(list)
    for s, r, v in rows:
        if r == 'brand':
            by_brand[v].append(s)
        elif r == 'series':
            by_series[v].append(s)
    rng = random.Random(SAMPLE_SEED)
    out = {}
    lines = ['| # | Name | Merged into | Rule | Products | Correct? |', '|---|---|---|---|---|---|']
    picked = sample([(m['name'], m['into'], m['rule'], m['products']) for m in merges])
    for i, (name, into, rule, n) in enumerate(picked, 1):
        lines.append(f'| {i} | {_cell(name)} | {_cell(into)} | {rule} | {n} | |')
    out['brands'] = lines
    lines = ['| # | Series | Product title | Another product of the series | Correct? |', '|---|---|---|---|---|']
    for i, v in enumerate(sample(by_series), 1):
        p, other = rng.sample(sorted(by_series[v]), 2)
        lines.append(f'| {i} | {v} | {_cell(titles.get(p))} | {_cell(titles.get(other))} | |')
    out['series'] = lines
    parents = [x for x in rows if x[1] == 'brand_parent']
    if parents:
        lines = ['| # | Brand | Owner | Products | Example title | Correct? |', '|---|---|---|---|---|---|']
        for i, (s, _, v) in enumerate(sample(parents), 1):
            example = titles.get(sorted(by_brand[s])[0]) if by_brand[s] else ''
            lines.append(f'| {i} | {_cell(s)} | {_cell(v)} | {len(by_brand[s])} | {_cell(example)} | |')
        out['brand_parent'] = lines
    lines = ['| # | Product title | Relation | Family | Correct? |', '|---|---|---|---|---|']
    fam = [x for x in rows if x[1] in ('is_family', 'serves_family')]
    for i, (s, r, v) in enumerate(sample(fam), 1):
        lines.append(f'| {i} | {_cell(titles.get(s))} | {r} | {v} | |')
    out['families'] = lines
    return {k: '\n'.join(v) + '\n' for k, v in out.items()}


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_table(rows, out_dir, provenance):
    import pyarrow as pa
    import pyarrow.parquet as pq
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    columns = list(zip(*rows))
    pq.write_table(pa.table({'subject': list(columns[0]), 'relation': list(columns[1]),
                             'value': list(columns[2])}), out_dir / TABLE)
    manifest = {'schema_version': SCHEMA, 'rules': 'docs/kg-v3-graph-build.md', 'table': TABLE,
                'table_sha256': _sha256(out_dir / TABLE), 'counts': dict(sorted(Counter(r for _, r, _ in rows).items())),
                **provenance}
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


def _events(train):
    by_user = defaultdict(list)
    for u, p, _, t in train:
        by_user[u].append((t, p))
    events = []
    for u in sorted(by_user):
        seq = [p for _, p in sorted(by_user[u])]
        events += [(seq[:i], seq[i]) for i in range(1, len(seq))]
    return events


def load_training(root, manifest_sha256):
    """The verified dataset's training rows and product category paths.

    The dataset check hashes every staged file, the validation CSV included, against the
    pinned manifest; only the training CSV is parsed.
    """
    import pyarrow.parquet as pq
    from scripts.profiling_data import ProfilingDataError, _read_split, _strip, verify_dataset
    root = Path(root)
    manifest = verify_dataset(root, manifest_sha256)
    train = _read_split(root / f"{manifest['category']}.train.csv")
    nodes = {_strip(r['node_id'], 'p:') for r in pq.read_table(root / 'kg.products.parquet').to_pylist()}
    if nodes != {p for _, p, *_ in train}:
        raise ProfilingDataError('KG product nodes differ from the training split')
    categories = defaultdict(list)
    for r in pq.read_table(root / 'kg.belongs_to.parquet').to_pylist():
        categories[_strip(r['source'], 'p:')].append(r['target'])
    return SimpleNamespace(manifest=manifest, train=train,
                           product_categories={p: sorted(c) for p, c in categories.items()})


def load_inputs(args):
    """Training products and their facts, roles and titles, as the build reads them."""
    import duckdb
    from scripts.kg_accessory import load_roles
    from scripts.kg_v2_facts import load_facts
    data = load_training(args.data, args.manifest_sha256)
    products = sorted({p for _, p, *_ in data.train})
    brands, attributes, facts_manifest = load_facts(args.facts)
    meta_files = sorted(glob.glob(args.meta))
    roles = load_roles(meta_files, set(products))
    con = duckdb.connect()
    con.execute("SET memory_limit='512MB'")
    titles = dict(con.execute('select parent_asin, title from read_parquet(?) where parent_asin in (select unnest(?))',
                              [meta_files, products]).fetchall())
    return data, products, brands, attributes, facts_manifest, roles, titles


def linkability(products, brands, attributes, roles, categories, rows):
    """`fact_sharing` for the v2.2.0 extended graph and for the v3.0.0 `rows`."""
    def by_relation(triples):
        out = defaultdict(lambda: defaultdict(list))
        for p, r, v in triples:
            out[r][p].append(v)
        return out
    old = [(p, 'category', c) for p in products for c in categories.get(p, ())]
    old += [(p, 'brand', brands[p]) for p in products if p in brands]
    old += [(p, 'attribute', a) for p in products for a in attributes.get(p, ())]
    old += [(p, rel, f) for p in products for rel, fams in zip(('is_family', 'serves_family'), roles.get(p, ((), ())))
            for f in fams]
    new = [r for r in rows if r[1] not in ('brand_parent', 'accessory_for', 'has_accessory')]
    new += [(p, 'accessory_for', f'{s}>{t}') for s, r, t in rows if r == 'accessory_for' for p in (s, t)]
    return {'before_v2_2_0_graph': fact_sharing(products, by_relation(old)),
            'after_v3_0_0_graph': fact_sharing(products, by_relation(new))}


def add_linkability(args):
    """Write `linkability.json` into an existing report, after checking the build reproduces its table."""
    import pyarrow.parquet as pq
    target = Path(args.report) / 'linkability.json'
    if target.exists():
        raise SystemExit(f'{target} exists; overwrite refused')
    manifest = json.loads((Path(args.out) / MANIFEST).read_text())
    if _sha256(Path(args.out) / TABLE) != manifest['table_sha256']:
        raise SystemExit('graph table differs from its manifest')
    data, products, brands, attributes, _, roles, titles = load_inputs(args)
    rows, _ = fact_rows(products, brands, attributes, roles, data.product_categories, titles)
    if args.accessory:
        rows = sorted(set(rows) | set(accessory_rows(args.accessory, set(products))))
    kept = set(manifest['counts'])
    rows = [r for r in rows if r[1] in kept]
    stored = sorted((r['subject'], r['relation'], r['value']) for r in pq.read_table(Path(args.out) / TABLE).to_pylist())
    if stored != rows:
        raise SystemExit('the current rules do not reproduce this graph table')
    result = {'schema_version': 'amazon4u-kg-v3-linkability-v1',
              'graph_manifest_sha256': _sha256(Path(args.out) / MANIFEST),
              **linkability(products, brands, attributes, roles, data.product_categories, rows)}
    target.write_text(json.dumps(result, indent=2) + '\n')
    return result


def accessory_rows(path, products):
    """`(source, 'accessory_for', target)` and `(target, 'has_accessory', source)` rows from a reviewed `accepted.jsonl`."""
    with open(path) as f:
        links = [json.loads(line) for line in f if line.strip()]
    fwd = {(a['source'], 'accessory_for', a['target']) for a in links}
    bwd = {(a['target'], 'has_accessory', a['source']) for a in links}
    rows = sorted(fwd | bwd)
    if any(s not in products or t not in products for s, _, t in rows):
        raise SystemExit('accessory links name products outside the training catalogue')
    return rows


def accessory_values(rows):
    """`{product: {link ids}}`, so two products share a value exactly when one is made for the other."""
    values = defaultdict(set)
    for s, r, t in rows:
        if r == 'accessory_for':
            values[s].add(f'{s}>{t}')
            values[t].add(f'{s}>{t}')
    return dict(values)


def run(args):
    from scripts.relation_lift import EVENTS, SEED, lift

    report = Path(args.report)
    if report.exists() or Path(args.out).exists():
        raise SystemExit('output or report directory exists; overwrite refused')
    data, products, brands, attributes, facts_manifest, roles, titles = load_inputs(args)
    rows, merges = fact_rows(products, brands, attributes, roles, data.product_categories, titles)
    if args.accessory:
        rows = sorted(set(rows) | set(accessory_rows(args.accessory, set(products))))
    events = _events(data.train)
    events = random.Random(SEED).sample(events, min(EVENTS, len(events)))
    weights = Counter(p for _, p, *_ in data.train)
    series = {p: {v} for p, r, v in rows if r == 'series'}
    groups, brand = owner_groups(rows)
    o5 = {'series': {**lift(events, series, weights), 'products_with_value': len(series) / len(products)},
          'brand_parent': {**group_lift(events, groups, brand, weights),
                           'products_with_value': len(groups) / len(products)}}
    if args.accessory:
        linked = accessory_values(rows)
        o5['accessory_for'] = {**lift(events, linked, weights), 'products_with_value': len(linked) / len(products),
                               'accepted_links': args.accessory}
    for v in o5.values():
        v['passes'] = bool(v.get('lift') and v['lift'] >= 1.5 and v['products_with_value'] >= 0.01)

    dropped = {relation for relation, v in o5.items() if not v['passes']}
    if 'accessory_for' in dropped:
        dropped.add('has_accessory')
    out_rows = [r for r in rows if r[1] not in dropped]
    coherency = check_coherency(out_rows, products)
    before = measures(products, {p: data.product_categories.get(p, []) for p in products},
                      {p: brands[p] for p in products if p in brands},
                      {p for p, a in attributes.items() if a}, {p for p, (i, s) in roles.items() if i or s})
    after = measures(products, _by_subject(out_rows, ('category',)), {p: v for p, r, v in out_rows if r == 'brand'},
                     set(_by_subject(out_rows, ('attribute',))), set(_by_subject(out_rows, ('is_family', 'serves_family'))))
    checks = thresholds(before, after, coherency)
    passed = all(checks.values())
    manifest = None
    if passed:
        manifest = write_table(out_rows, args.out, {
            'kg_v2_facts_sha256': facts_manifest['facts_sha256'], 'dataset_manifest_sha256': args.manifest_sha256,
            'test_split_included': data.manifest['test_split_included'],
            'training_products': len(products), 'brand_merges': len(merges)})
    report.mkdir(parents=True)
    quality = {'schema_version': 'amazon4u-kg-v3-quality-v1', 'graph_written': passed,
               'graph_manifest_sha256': _sha256(Path(args.out) / MANIFEST) if passed else None,
               'before_v2_2_0_graph': before, 'after_v3_0_0_graph': after, 'coherency_problems': coherency,
               'thresholds': checks, 'hand_checks': 'judged by a person from the hand-check tables', 'o5_lift': o5,
               'rough_rule_variants_left': rough_variants({v for _, r, v in out_rows if r == 'brand'}),
               'counts': dict(sorted(Counter(r for _, r, _ in out_rows).items())),
               'linkability': linkability(products, brands, attributes, roles, data.product_categories, out_rows)}
    (report / 'quality.json').write_text(json.dumps(quality, indent=2) + '\n')
    (report / 'brand-merges.json').write_text(json.dumps(merges, indent=1, ensure_ascii=False) + '\n')
    for name, text in hand_check_tables(out_rows, merges, titles).items():
        (report / f'hand-check-{name}.md').write_text(text)
    if not passed:
        raise SystemExit(f'Draft 1 checks failed, no graph written: {sorted(k for k, ok in checks.items() if not ok)}')
    return quality


def _by_subject(rows, relations):
    out = defaultdict(list)
    for s, r, v in rows:
        if r in relations:
            out[s].append(v)
    return dict(out)


def load_graph_inputs(graph_dir):
    """`graph_variants.build_variant_graph` keyword inputs from a built table, checked against its manifest."""
    import pyarrow.parquet as pq
    graph_dir = Path(graph_dir)
    manifest = json.loads((graph_dir / MANIFEST).read_text())
    if hashlib.sha256((graph_dir / TABLE).read_bytes()).hexdigest() != manifest['table_sha256']:
        raise SystemExit('graph table differs from its manifest')
    out = {'product_categories': defaultdict(list), 'kg_v2_brands': {}, 'attributes': defaultdict(list),
           'roles': defaultdict(lambda: ([], [])), 'series': {}, 'accessory_for': set(), 'has_accessory': set()}
    for r in pq.read_table(graph_dir / TABLE).to_pylist():
        s, rel, v = r['subject'], r['relation'], r['value']
        if rel == 'category':
            out['product_categories'][s].append(v)
        elif rel == 'brand':
            out['kg_v2_brands'][s] = v
        elif rel == 'attribute':
            out['attributes'][s].append(v)
        elif rel in ('is_family', 'serves_family'):
            out['roles'][s][rel == 'serves_family'].append(v)
        elif rel == 'series':
            out['series'][s] = v
        elif rel in ('accessory_for', 'has_accessory'):
            out[rel].add((s, v))
        else:
            raise SystemExit(f'unknown relation {rel!r} in the graph table')
    out = {k: dict(v) if isinstance(v, defaultdict) else v for k, v in out.items()}
    out['roles'] = {p: (tuple(i), tuple(s)) for p, (i, s) in out['roles'].items()}
    return out, manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ('--data', '--manifest-sha256', '--meta', '--facts', '--out', '--report'):
        ap.add_argument(flag, required=True)
    ap.add_argument('--accessory', help="reviewed accessory_for links (accessory_links review's accepted.jsonl)")
    ap.add_argument('--linkability-only', action='store_true',
                    help='add linkability.json to an existing build and report instead of building')
    args = ap.parse_args(argv)
    if args.linkability_only:
        print(json.dumps(add_linkability(args), indent=1))
        return
    q = run(args)
    print(json.dumps({k: q[k] for k in ('thresholds', 'o5_lift', 'coherency_problems', 'counts')}, indent=1))


if __name__ == '__main__':
    main()
