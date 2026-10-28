"""The KG-v2 + C fact table that KG + GNN reads on Kaggle (docs/kg-gnn-graph-check-plan.md).

Kaggle has no raw metadata, so the facts that `graph_variants.KG_V2_C` needs are packed
into one small table, staged as its own private dataset next to the unchanged profiling
dataset. Rows are `(parent_asin, relation, value)` for training products only:

- `brand`: the KG-v2 brand display name (`kg_v2_facts`, `details.Brand` else `store`);
- `attribute`: a KG-v2 `field=value` fact;
- `is_family` / `serves_family`: attempt C's instrument roles (`kg_accessory`).

A manifest pins the table's SHA-256 and the KG-v2 facts build it came from; the loader
refuses anything else, and any file whose name mentions the test split.

Usage: python -m scripts.graph_facts --facts <kg-v2 facts dir> --meta '<raw_meta glob>' \\
    --train <train csv> --out <new dir>
"""

import argparse
import csv
import glob
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.kg_accessory import load_roles
from scripts.kg_v2_facts import load_facts

SCHEMA = 'amazon4u-graph-facts-v1'
TABLE = 'graph-facts.parquet'
MANIFEST = 'graph-facts-manifest.json'
RELATIONS = ('brand', 'attribute', 'is_family', 'serves_family')


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fact_rows(brands, attributes, roles, products):
    """Sorted `(parent_asin, relation, value)` rows for `products` only."""
    rows = set()
    for p in products:
        if p in brands:
            rows.add((p, 'brand', brands[p]))
        rows.update((p, 'attribute', a) for a in attributes.get(p, ()))
        is_, serves = roles.get(p, ((), ()))
        rows.update((p, 'is_family', f) for f in is_)
        rows.update((p, 'serves_family', f) for f in serves)
    return sorted(rows)


def build(facts_dir, meta_glob, train_csv, out_dir):
    if 'test' in Path(train_csv).name.lower():
        raise ValueError('the test split is never read')
    with open(train_csv, newline='', encoding='utf-8') as f:
        products = sorted({r['parent_asin'] for r in csv.DictReader(f)})
    brands, attributes, facts_manifest = load_facts(facts_dir)
    roles = load_roles(sorted(glob.glob(meta_glob)), set(products))
    return write(fact_rows(brands, attributes, roles, products), out_dir,
                 kg_v2_facts_sha256=facts_manifest['facts_sha256'], training_products=len(products))


def write(rows, out_dir, *, kg_v2_facts_sha256, training_products):
    """Stage `rows` as the table plus its manifest in a new directory; return the manifest."""
    out_dir = Path(out_dir)
    out_dir.mkdir(mode=0o700)
    columns = list(zip(*rows))
    pq.write_table(pa.table({'parent_asin': list(columns[0]), 'relation': list(columns[1]),
                             'value': list(columns[2])}), out_dir / TABLE)
    counts = defaultdict(int)
    for _, rel, _ in rows:
        counts[rel] += 1
    manifest = {'schema_version': SCHEMA, 'plan': 'docs/kg-gnn-graph-check-plan.md',
                'table': TABLE, 'table_sha256': _sha256(out_dir / TABLE),
                'kg_v2_facts_sha256': kg_v2_facts_sha256,
                'training_products': training_products, 'counts': dict(sorted(counts.items())),
                'test_split_included': False}
    (out_dir / MANIFEST).write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    return manifest


def load(root, manifest_sha256):
    """`(brands, attributes, roles)` from a staged directory pinned by its manifest SHA-256."""
    root = Path(root)
    found = sorted(p.name for p in root.iterdir() if p.name != 'dataset-metadata.json')
    if any('test' in n.lower() for n in found):
        raise ValueError('test-split files are never staged or loaded')
    if found != sorted([TABLE, MANIFEST]):
        raise ValueError(f'graph facts directory must hold exactly {TABLE} and {MANIFEST}: {found}')
    if _sha256(root / MANIFEST) != manifest_sha256:
        raise ValueError('graph facts manifest differs from the pinned SHA-256')
    manifest = json.loads((root / MANIFEST).read_text())
    if manifest.get('schema_version') != SCHEMA or _sha256(root / TABLE) != manifest['table_sha256']:
        raise ValueError('graph facts table differs from its manifest')
    brands, attributes, roles = {}, defaultdict(list), defaultdict(lambda: (set(), set()))
    for r in pq.read_table(root / TABLE).to_pylist():
        p, rel, v = r['parent_asin'], r['relation'], r['value']
        if rel == 'brand':
            brands[p] = v
        elif rel == 'attribute':
            attributes[p].append(v)
        elif rel in ('is_family', 'serves_family'):
            roles[p][rel == 'serves_family'].add(v)
        else:
            raise ValueError(f'unknown relation {rel!r}')
    return brands, dict(attributes), dict(roles)


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ('--facts', '--meta', '--train', '--out'):
        ap.add_argument(name, required=True)
    args = ap.parse_args(argv)
    manifest = build(args.facts, args.meta, args.train, args.out)
    print(json.dumps(manifest['counts']), _sha256(Path(args.out) / MANIFEST))


if __name__ == '__main__':
    main()
