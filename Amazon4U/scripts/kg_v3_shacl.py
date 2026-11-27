"""SHACL check of the v3.0.0 graph facts with Neosemantics (n10s) in Neo4j.

`export` turns a graph-facts table into N-Triples. Each fact keeps its relation, mapped to
a schema.org property where one fits (`brand`, `category`, `isAccessoryOrSparePartFor`).
Three facts come from their own sources, so the rules test the table against them:

- `a4u:inTraining true` for each training product, from the dataset's training split;
- `a4u:Category` and `a4u:childOf` for the category tree, from the KG-v1 category tables;
- `a4u:InstrumentFamily` for the fixed family list, `kg_accessory.INSTRUMENTS`.

Every product that is a subject or an accessory target is an `a4u:Product`. A product
with accessory links also gets `a4u:self`, a link to itself, so `sh:disjoint` can reject
an accessory link to itself. `validate` loads the triples and `configs/kg-v3-shacl-shapes.ttl`
into an empty Neo4j database over its HTTP API and returns every violation.

Usage:
  python -m scripts.kg_v3_shacl export --graph <graph dir> --data <dataset dir> \\
      --manifest-sha256 <sha> --out <new file.nt>
  NEO4J_PASSWORD=... python -m scripts.kg_v3_shacl validate --nt <file in the import dir> \\
      --shapes configs/kg-v3-shacl-shapes.ttl --url http://127.0.0.1:7475 --out <new report.json>
"""

import argparse
import base64
import hashlib
import json
import os
import urllib.request
from collections import Counter
from pathlib import Path
from urllib.parse import quote

A4U = 'http://amazon4u.local/vocab#'
SCHEMA = 'https://schema.org/'
RDF_TYPE = 'http://www.w3.org/1999/02/22-rdf-syntax-ns#type'
XSD = 'http://www.w3.org/2001/XMLSchema#'
ID = 'http://amazon4u.local/id/'
PREDICATES = {'category': SCHEMA + 'category', 'brand': SCHEMA + 'brand', 'attribute': A4U + 'attribute',
              'is_family': A4U + 'isFamily', 'serves_family': A4U + 'servesFamily', 'series': A4U + 'inSeries',
              'accessory_for': SCHEMA + 'isAccessoryOrSparePartFor',
              'has_accessory': A4U + 'hasAccessory'}
LITERAL_RELATIONS = {'attribute'}


def node(kind, value):
    return f'<{ID}{kind}/{quote(value, safe="")}>'


def literal(value, datatype='string'):
    text = json.dumps(value, ensure_ascii=False)[1:-1] if isinstance(value, str) else str(value).lower()
    return f'"{text}"^^<{XSD}{datatype}>'


def triples(rows, training, categories, category_edges, families):
    """N-Triples lines for graph-facts `rows` and the three outside sources.

    `categories` are category ids, `category_edges` `(child, parent)` pairs and `families`
    the allowed family names. A relation outside `PREDICATES` keeps its own `a4u:` name, so
    the closed product shape reports it.
    """
    out = set()
    a = f'<{RDF_TYPE}>'
    products = set()
    for s, r, v in rows:
        products.add(s)
        p = f'<{PREDICATES.get(r, A4U + r)}>'
        if r in LITERAL_RELATIONS:
            out.add(f'{node("product", s)} {p} {literal(v)} .')
            continue
        kind = {'category': 'category', 'brand': 'brand', 'series': 'series', 'accessory_for': 'product',
                'has_accessory': 'product',
                'is_family': 'family', 'serves_family': 'family'}.get(r, 'value')
        out.add(f'{node("product", s)} {p} {node(kind, v)} .')
        if r == 'brand':
            out.add(f'{node("brand", v)} {a} <{SCHEMA}Brand> .')
            out.add(f'{node("brand", v)} <{A4U}name> {literal(v)} .')
        elif r == 'series':
            out.add(f'{node("series", v)} {a} <{A4U}Series> .')
            out.add(f'{node("series", v)} <{A4U}name> {literal(v)} .')
        elif r in ('accessory_for', 'has_accessory'):
            products.add(v)
            out.add(f'{node("product", s)} <{A4U}self> {node("product", s)} .')
    out.update(f'{node("product", p)} {a} <{A4U}Product> .' for p in products)
    out.update(f'{node("product", p)} <{A4U}inTraining> {literal(True, "boolean")} .' for p in training)
    out.update(f'{node("category", c)} {a} <{A4U}Category> .' for c in categories)
    out.update(f'{node("category", c)} <{A4U}childOf> {node("category", p)} .' for c, p in category_edges)
    out.update(f'{node("family", f)} {a} <{A4U}InstrumentFamily> .' for f in families)
    return sorted(out)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(args):
    import pyarrow.parquet as pq
    from scripts.kg_accessory import INSTRUMENTS
    from scripts.kg_v3_graph import MANIFEST, TABLE, load_training
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; overwrite refused')
    graph = Path(args.graph)
    manifest = json.loads((graph / MANIFEST).read_text())
    if _sha256(graph / TABLE) != manifest['table_sha256']:
        raise SystemExit('graph table differs from its manifest')
    rows = [(r['subject'], r['relation'], r['value']) for r in pq.read_table(graph / TABLE).to_pylist()]
    if args.plant:
        rows += [tuple(r) for r in json.loads(Path(args.plant).read_text())['rows']]
    training = {p for _, p, *_ in load_training(args.data, args.manifest_sha256).train}
    if args.plant:
        training |= set(json.loads(Path(args.plant).read_text())['training'])
    root = Path(args.data)
    categories = [r['node_id'] for r in pq.read_table(root / 'kg.categories.parquet').to_pylist()]
    edges = [(r['source'], r['target']) for r in pq.read_table(root / 'kg.category_child_of.parquet').to_pylist()]
    lines = triples(rows, training, categories, edges, sorted(INSTRUMENTS))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')
    record = {'schema_version': 'amazon4u-kg-v3-rdf-v1', 'triples': len(lines), 'nt_sha256': _sha256(out),
              'graph_manifest_sha256': _sha256(graph / MANIFEST), 'dataset_manifest_sha256': args.manifest_sha256,
              'planted': args.plant, 'rows': len(rows)}
    Path(f'{out}.json').write_text(json.dumps(record, indent=2) + '\n')
    return record


def cypher(url, password, statement, params=None):
    body = json.dumps({'statements': [{'statement': statement, 'parameters': params or {}}]}).encode()
    request = urllib.request.Request(f'{url}/db/neo4j/tx/commit', body, {
        'Content-Type': 'application/json',
        'Authorization': 'Basic ' + base64.b64encode(f'neo4j:{password}'.encode()).decode()})
    with urllib.request.urlopen(request, timeout=1800) as response:
        result = json.load(response)
    if result['errors']:
        raise SystemExit(f'Neo4j error: {result["errors"]}')
    columns = result['results'][0]['columns'] if result['results'] else []
    return [dict(zip(columns, row['row'])) for row in (result['results'][0]['data'] if result['results'] else [])]


def local_names(shapes):
    """The shapes with our vocabularies in n10s's own namespace.

    The import keeps local names only (`handleVocabUris: 'IGNORE'`), and n10s then wants the
    shapes in `neo4j://graph.schema#`. Local names are unique across the two vocabularies.
    """
    for namespace in (A4U, SCHEMA):
        shapes = shapes.replace(f'<{namespace}>', '<neo4j://graph.schema#>')
    return shapes


def validate(args):
    """Empty the database, load the triples and shapes, return every SHACL violation."""
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; overwrite refused')
    password = os.environ['NEO4J_PASSWORD']
    run = lambda q, p=None: cypher(args.url, password, q, p)  # noqa: E731
    run('MATCH (n) CALL { WITH n DETACH DELETE n } IN TRANSACTIONS OF 10000 ROWS')
    if not run("SHOW CONSTRAINTS YIELD name WHERE name = 'n10s_unique_uri' RETURN name"):
        run('CREATE CONSTRAINT n10s_unique_uri FOR (r:Resource) REQUIRE r.uri IS UNIQUE')
    run("CALL n10s.graphconfig.init({handleVocabUris: 'IGNORE', handleMultival: 'ARRAY', "
        "multivalPropList: [$attribute], keepLangTag: false, keepCustomDataTypes: false})",
        {'attribute': A4U + 'attribute'})
    loaded = run('CALL n10s.rdf.import.fetch($file, "N-Triples") YIELD terminationStatus, triplesLoaded, '
                 'triplesParsed, extraInfo RETURN *', {'file': f'file:///import/{Path(args.nt).name}'})
    if not loaded or loaded[0].get('terminationStatus') != 'OK' or loaded[0].get('triplesLoaded', 0) == 0:
        raise SystemExit(f'Neo4j RDF import failed: {loaded}')
    shapes = run('CALL n10s.validation.shacl.import.inline($ttl, "Turtle") YIELD target, propertyOrRelationshipPath, '
                 'param, value RETURN *', {'ttl': local_names(Path(args.shapes).read_text())})
    violations = run('CALL n10s.validation.shacl.validate() YIELD focusNode, nodeType, shapeId, propertyShape, '
                     'offendingValue, resultPath, severity, resultMessage RETURN *')
    counts = run('MATCH (n) UNWIND labels(n) AS label RETURN label, count(*) AS nodes ORDER BY label')
    report = {'schema_version': 'amazon4u-kg-v3-shacl-v1', 'nt': args.nt, 'nt_sha256': _sha256(args.nt),
              'shapes': args.shapes, 'shapes_sha256': _sha256(args.shapes), 'import': loaded,
              'shapes_loaded': len(shapes), 'nodes_by_label': counts, 'violation_count': len(violations),
              'violations_by_rule': dict(Counter(f'{v["nodeType"]} {v["resultPath"]} '
                                                 f'{v["propertyShape"].rsplit("#", 1)[-1]}' for v in violations)),
              'violations': violations}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='command', required=True)
    e = sub.add_parser('export')
    for flag in ('--graph', '--data', '--manifest-sha256', '--out'):
        e.add_argument(flag, required=True)
    e.add_argument('--plant', help='JSON with extra "rows" and "training" ids, for the planted-error check')
    v = sub.add_parser('validate')
    for flag in ('--nt', '--shapes', '--url', '--out'):
        v.add_argument(flag, required=True)
    args = ap.parse_args(argv)
    result = export(args) if args.command == 'export' else validate(args)
    print(json.dumps({k: v for k, v in result.items() if k != 'violations'}, indent=1, ensure_ascii=False)[:4000])


if __name__ == '__main__':
    main()
