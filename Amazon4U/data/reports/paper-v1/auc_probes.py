"""Sampled AUC and fact-probe macro-F1 for the paper's learned models at their selected epochs.

Uses scripts.epoch_diagnostics.EpochDiagnostics, the same fixed samples the training runs record
per epoch (2,000 users, 100 negatives, seed 20261201), so run 78's numbers must equal its recorded
diagnostics. Attribute and family labels come from the kg_v3 graph for every model, so the probes
ask the same question of models trained with and without facts. Validation only, no training.
Usage: python auc_probes.py <out.json, must not exist>
"""
import gc
import json
import sys

import torch

from scripts.epoch_diagnostics import EpochDiagnostics
from scripts.graph_check_run import ALL_DESIGNS, LIGHTGCN_DESIGN, LOSSES, ProfilingData, _first_labels, \
    lightgcn_model, load_model, variant_graph
from scripts.graph_variants import PARAMETER_NAMES, SchemaHeteroGNN

B = '/home/sunf/FSB/Final/Amazon4U/'
H = B + 'data/reports/kg-gnn-v3-hillclimb-v1/'
MANIFEST = '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc'
FACTS = 'c572f637ac83ada524b48bcae7127fa7893ce3ab4e386d0231b5cf7627266e7c'
RUNS = {'SchemaHeteroGNN': ['runs-vast/run-78'],
        'SchemaHeteroGNN-base': ['runs/run-19', 'runs/run-27', 'runs/run-28'],
        'SchemaHeteroGNN-base, no facts': ['runs/run-41', 'runs/run-42', 'runs/run-43'],
        'LightGCN': ['runs/run-21', 'runs/run-29', 'runs/run-30']}
KEYS = ('auc_train', 'auc_validation')
PROBES = ('brand_probe', 'category_probe', 'attribute_probe', 'family_probe')

out = open(sys.argv[1], 'x')
data = ProfilingData(B + 'data/reports/profiling-mi-v1/dataset-flat', MANIFEST)
kg = variant_graph(data, 'kg_v3', 'all_ratings', B + 'data/processed/kg-v3-graph-mi-v8', FACTS,
                   manifest_sha256=MANIFEST, with_times=False)
attributes, families = (_first_labels(kg.edges, r) for r in ('has_attribute', 'is_family'))
graphs = {'kg_v3': kg}


def build(spec):
    loss = LOSSES[spec.get('loss', 'bpr')]
    if spec['design'] == LIGHTGCN_DESIGN:
        m = lightgcn_model(data, spec['condition'], spec['seed'], torch.device('cpu'), loss)
        return m, m.graph.users, m.graph.warm_items
    if spec['graph'] not in graphs:
        graphs[spec['graph']] = variant_graph(data, spec['graph'], spec['condition'], None, None,
                                              manifest_sha256=MANIFEST, with_times=False)
    g = graphs[spec['graph']]
    return SchemaHeteroGNN(g, spec['seed'], torch.device('cpu'), ALL_DESIGNS[spec['design']], loss=loss), g.users, g.products


res = {}
for name, paths in RUNS.items():
    res[name] = {}
    for path in paths:
        r = json.load(open(H + path + '/result.json'))
        model, users, products = build(r['spec'])
        saved = load_model(H + path + '/best_model.pt', r['model']['sha256'])
        with torch.no_grad():
            for n, p in model.named_parameters():
                p.copy_(saved['parameters'][n])
        del saved
        diag = EpochDiagnostics(data.context('all_ratings'), data.validation_targets(), users, products,
                                data.product_brands, data.product_categories, attributes, families)
        with torch.no_grad():
            m = diag.measure(*model.representations())
        row = {k: m[k] for k in KEYS} | {k: m[k] for k in PROBES if k in m}
        recorded = [e for e in r['epochs'] if e['epoch'] == r['selected_epoch']][0].get('diagnostics')
        if recorded is not None and any(abs(recorded[k] - row[k]) > 1e-6 for k in KEYS):
            raise SystemExit(f'{path}: AUC does not reproduce the recorded diagnostics')
        res[name][path] = row
        print(name, path, {k: round(v, 4) if isinstance(v, float) else {a: round(b, 3) for a, b in v.items()}
                           for k, v in row.items()}, flush=True)
        del model, diag
        gc.collect()
out.write(json.dumps(res, indent=1))
out.close()
