"""Tools for an outside LLM agent that finds `accessory_for` links (v3.0.0, O5).

An accessory product A is linked to a target product B when A's own text says it is made
for B ("for Yamaha P-45", "fits the DGX-660"). The agent reads one source product at a
time, searches the catalogue for the named target, and writes one JSON line per source.
The agent never sees purchases, ratings, reviews or held-out data: the catalogue holds
training products and their metadata text only. See `docs/accessory-for-linking.md`.

Usage, from Amazon4U/:
  python -m scripts.accessory_links export --data <dataset dir> --manifest-sha256 <sha> \\
      --meta '<raw_meta glob>' --facts <kg-v2 facts dir> --out <new dir>
  python -m scripts.accessory_links get --dir <dir> <parent_asin>
  python -m scripts.accessory_links search --dir <dir> [--brand B] <model words>
  python -m scripts.accessory_links review --dir <dir> --links <links.jsonl> --out <new dir>
"""
import argparse
import glob
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

TEXT_LIMIT = 1500
SEARCH_LIMIT = 10
SAMPLE_SIZE = 50
SAMPLE_SEED = 20261125
STATUSES = ('linked', 'no_target', 'not_accessory')
TRIGGER = re.compile(r'\b(for|fits?|compatible with|replacement for|designed for|works with)\b', re.I)
STOPWORDS = {'for', 'with', 'and', 'the', 'fits', 'fit', 'compatible', 'replacement', 'designed',
             'works', 'model', 'models', 'series', 'guitar', 'bass', 'piano', 'keyboard', 'drum',
             'electric', 'acoustic', 'digital'}


def tokens(text):
    """Lowercase alphanumeric words; joiners inside a model name are dropped, so P-45 == P45."""
    text = re.sub(r'(?<=[a-z0-9])[-./](?=[a-z0-9])', '', (text or '').lower())
    return re.findall(r'[a-z0-9]+', text)


def squash(text):
    return ' '.join((text or '').split())


def catalog_row(asin, title, features, description, brand, category_leaf):
    def joined(value):
        if isinstance(value, (list, tuple)):
            value = ' '.join(str(v) for v in value)
        return squash(value)[:TEXT_LIMIT]
    return {'parent_asin': asin, 'title': squash(title), 'brand': brand, 'category': category_leaf,
            'features': joined(features), 'description': joined(description)}


def source_text(row):
    return ' '.join(x for x in (row['title'], row['features'], row['description']) if x)


def is_source(row):
    """A product is offered to the agent when its title says what it is for.

    Features and descriptions use "for" in ordinary prose: on Musical_Instruments, searching
    all text offered 82% of products, the title alone 31%.
    """
    return bool(TRIGGER.search(row['title']))


class Catalog:
    def __init__(self, rows):
        self.rows = {r['parent_asin']: r for r in rows}
        if len(self.rows) != len(rows):
            raise ValueError('duplicate parent_asin in catalogue')
        self._title_tokens = {a: set(tokens(r['title'])) for a, r in self.rows.items()}

    @classmethod
    def load(cls, directory):
        with open(Path(directory) / 'catalog.jsonl') as f:
            return cls([json.loads(line) for line in f])

    def get(self, asin):
        return self.rows.get(asin)

    def search(self, words, brand=None, limit=SEARCH_LIMIT):
        """Products whose title holds every query word, optionally of one brand (case-insensitive)."""
        wanted = set(tokens(words))
        if not wanted:
            return []
        brand = (brand or '').strip().lower()
        hits = [r for a, r in self.rows.items()
                if wanted <= self._title_tokens[a]
                and (not brand or brand in (r['brand'] or '').lower())]
        hits.sort(key=lambda r: (len(r['title']), r['parent_asin']))
        return [{k: r[k] for k in ('parent_asin', 'title', 'brand', 'category')} for r in hits[:limit]]


def export(products, meta, brands, leaves, out_dir):
    """Write catalog.jsonl (every training product) and sources.jsonl (ids offered to the agent)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    rows = []
    for asin in sorted(products):
        title, features, description = meta.get(asin, ('', [], []))
        rows.append(catalog_row(asin, title, features, description, brands.get(asin), leaves.get(asin)))
    with open(out_dir / 'catalog.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    sources = [r['parent_asin'] for r in rows if is_source(r)]
    with open(out_dir / 'sources.jsonl', 'w') as f:
        for asin in sources:
            f.write(json.dumps({'source': asin}) + '\n')
    return {'products': len(rows), 'sources': len(sources)}


def _evidence_supports(evidence, target_title):
    """The quote must name the target: a model word with a digit, else a longer non-generic word."""
    words = [w for w in tokens(evidence) if w not in STOPWORDS]
    model_words = [w for w in words if any(c.isdigit() for c in w)]
    title = set(tokens(target_title))
    pool = model_words or [w for w in words if len(w) >= 4]
    return any(w in title for w in pool)


def review(catalog, sources, lines):
    """Check every agent line mechanically; return accepted links and counted problems."""
    expected = set(sources)
    seen, accepted, problems = set(), [], Counter()
    status_counts = Counter()
    for number, line in enumerate(lines, 1):
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            problems['bad_json'] += 1
            continue
        src, status, targets = rec.get('source'), rec.get('status'), rec.get('targets', [])
        if src not in expected:
            problems['unknown_source'] += 1
            continue
        if src in seen:
            problems['duplicate_source'] += 1
            continue
        seen.add(src)
        if status not in STATUSES or not isinstance(targets, list):
            problems['bad_status'] += 1
            continue
        status_counts[status] += 1
        if (status == 'linked') != bool(targets):
            problems['status_target_mismatch'] += 1
            continue
        text = squash(source_text(catalog.get(src)))
        kept = set()
        for t in targets:
            tgt, evidence = t.get('target'), squash(t.get('evidence'))
            if tgt not in catalog.rows:
                problems['unknown_target'] += 1
            elif tgt == src:
                problems['self_link'] += 1
            elif tgt in kept:
                problems['duplicate_target'] += 1
            elif not evidence or evidence.lower() not in text.lower():
                problems['evidence_not_in_source'] += 1
            elif not _evidence_supports(evidence, catalog.get(tgt)['title']):
                problems['evidence_does_not_name_target'] += 1
            else:
                kept.add(tgt)
                accepted.append({'source': src, 'target': tgt, 'evidence': evidence,
                                 'confidence': t.get('confidence')})
    missing = sorted(expected - seen)
    fan_in = Counter(a['target'] for a in accepted)
    report = {
        'sources_expected': len(expected), 'sources_answered': len(seen), 'sources_missing': len(missing),
        'status_counts': dict(status_counts), 'links_accepted': len(accepted),
        'problems': dict(problems),
        'products_linked_share': len({a['source'] for a in accepted} | set(fan_in)) / len(catalog.rows),
        'top_targets': fan_in.most_common(10),
    }
    return accepted, report, missing


def hand_check_sample(accepted, catalog, size=SAMPLE_SIZE, seed=SAMPLE_SEED):
    sample = random.Random(seed).sample(accepted, min(size, len(accepted)))
    lines = ['| # | Source title | Evidence | Target title | Correct? |', '|---|---|---|---|---|']
    for i, a in enumerate(sample, 1):
        cell = lambda s: s.replace('|', '/')[:120]
        lines.append(f"| {i} | {cell(catalog.get(a['source'])['title'])} | {cell(a['evidence'])} "
                     f"| {cell(catalog.get(a['target'])['title'])} | |")
    return '\n'.join(lines) + '\n'


def _load_real(args):
    import duckdb
    from scripts.kg_v2_facts import load_facts
    from scripts.profiling_data import ProfilingData
    data = ProfilingData(args.data, args.manifest_sha256)
    brands, _, _ = load_facts(args.facts)
    products = sorted({p for _, p, *_ in data.train})
    con = duckdb.connect()
    con.execute("SET memory_limit='512MB'")
    meta = {a: (t, f, d) for a, t, f, d in con.execute(
        'select parent_asin, title, features, description from read_parquet(?) '
        'where parent_asin in (select unnest(?))',
        [sorted(glob.glob(args.meta)), products]).fetchall()}
    leaves = {p: json.loads(max(c, key=len)[2:])[-1] for p, c in data.product_categories.items() if c}
    return products, meta, brands, leaves


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    e = sub.add_parser('export')
    for flag in ('--data', '--manifest-sha256', '--meta', '--facts', '--out'):
        e.add_argument(flag, required=True)
    g = sub.add_parser('get')
    g.add_argument('--dir', required=True)
    g.add_argument('asin')
    s = sub.add_parser('search')
    s.add_argument('--dir', required=True)
    s.add_argument('--brand')
    s.add_argument('words', nargs='+')
    r = sub.add_parser('review')
    for flag in ('--dir', '--links', '--out'):
        r.add_argument(flag, required=True)
    args = p.parse_args(argv)

    if args.cmd == 'export':
        print(json.dumps(export(*_load_real(args), args.out)))
        return
    catalog = Catalog.load(args.dir)
    if args.cmd == 'get':
        row = catalog.get(args.asin)
        if row is None:
            sys.exit(f'unknown parent_asin {args.asin}')
        print(json.dumps(row, ensure_ascii=False, indent=1))
    elif args.cmd == 'search':
        print(json.dumps(catalog.search(' '.join(args.words), args.brand), ensure_ascii=False, indent=1))
    else:
        with open(Path(args.dir) / 'sources.jsonl') as f:
            sources = [json.loads(line)['source'] for line in f]
        with open(args.links) as f:
            accepted, report, missing = review(catalog, sources, [l for l in f if l.strip()])
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=False)
        with open(out / 'accepted.jsonl', 'w') as f:
            for a in accepted:
                f.write(json.dumps(a, ensure_ascii=False) + '\n')
        (out / 'missing_sources.json').write_text(json.dumps(missing))
        (out / 'report.json').write_text(json.dumps(report, indent=1))
        (out / 'hand-check.md').write_text(hand_check_sample(accepted, catalog))
        print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
