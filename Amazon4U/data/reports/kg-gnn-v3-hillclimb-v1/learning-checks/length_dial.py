"""Idea E step 2 (docs/kg-gnn-v3-redesign.md): a product-length dial at scoring time.

score = user . product / |product|^gamma. gamma 0 is the trained model, gamma 1 removes length.
Loads one saved run on CPU (KG + GNN or LightGCN), requires it to reproduce its recorded
validation metrics, then re-scores validation at each gamma: NDCG@10, HitRate@10,
CatalogCoverage@10, NDCG@10 by the target's training buyers, and the paired bootstrap
against gamma 0. No training. Validation split only.
Usage: python length_dial.py <run> <out.json, must not exist>
"""
import json
import sys
from collections import Counter

import torch

from scripts.bootstrap import paired_bootstrap
from scripts.graph_check_run import ALL_DESIGNS, LIGHTGCN_DESIGN, LOSSES, ProfilingData, lightgcn_model, \
    load_model, variant_graph
from scripts.graph_variants import SchemaHeteroGNN
from scripts.vectorized_evaluation import evaluate_model

B = '/home/sunf/FSB/Final/Amazon4U/'
GAMMAS = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
GROUPS = ((1, 4), (5, 19), (20, 99), (100, None))
run, out_path = sys.argv[1], sys.argv[2]
out = open(out_path, 'x')
R = B + f'data/reports/kg-gnn-v3-hillclimb-v1/runs/run-{run}/'
res = json.load(open(R + 'result.json'))
spec = res['spec']
data = ProfilingData(B + 'data/reports/profiling-mi-v1/dataset-flat', spec['dataset_manifest_sha256'])
loss = LOSSES[spec.get('loss', 'bpr')]
if spec['design'] == LIGHTGCN_DESIGN:
    model = lightgcn_model(data, spec['condition'], spec['seed'], torch.device('cpu'), loss)
else:
    vg = variant_graph(data, spec['graph'], spec['condition'],
                       B + 'data/processed/kg-v3-graph-mi-v8' if spec['graph_facts_manifest_sha256'] else None,
                       spec['graph_facts_manifest_sha256'], manifest_sha256=spec['dataset_manifest_sha256'],
                       with_times=False)
    model = SchemaHeteroGNN(vg, spec['seed'], torch.device('cpu'), ALL_DESIGNS[spec['design']], loss=loss)
saved = load_model(R + 'best_model.pt', res['model']['sha256'])
with torch.no_grad():
    for name, p in model.named_parameters():
        p.copy_(saved['parameters'][name])
del saved
targets = data.validation_targets()
buyers = Counter(p for _, p in {(u, p) for u, p, *_ in data.train})
target = {u: p for u, p, *_ in targets}


def group(n):
    for lo, hi in GROUPS:
        if n >= lo and (hi is None or n <= hi):
            return f'{lo}+' if hi is None else f'{lo}-{hi}'
    return '0'


def per_user(report):
    return {r['user_id']: r['metrics']['NDCG@10'] for r in report['per_user_results']}


original = model.representations
with torch.no_grad():
    user_table, item_table = original()
lengths = item_table.norm(dim=1, keepdim=True).clamp(min=1e-12)
rows, base = [], None
for gamma in GAMMAS:
    model.representations = lambda g=gamma: (user_table, item_table / lengths ** g)
    with torch.no_grad():
        report = evaluate_model(model, targets, chunk_users=1024)
    if gamma == 0.0:
        if report['overall_metrics'] != res['selected_validation']:
            raise SystemExit('saved model does not reproduce the recorded validation metrics')
        base = per_user(report)
    scores = per_user(report)
    groups = {}
    for u, v in scores.items():
        groups.setdefault(group(buyers[target[u]]), []).append(v)
    m = report['overall_metrics']
    rows.append({'gamma': gamma, 'NDCG@10': m['NDCG@10'], 'HitRate@10': m['HitRate@10'],
                 'CatalogCoverage@10': m.get('CatalogCoverage@10'),
                 'NDCG@10_by_target_buyers': {g: sum(v) / len(v) for g, v in sorted(groups.items())},
                 'minus_gamma_0': paired_bootstrap(scores, base, resamples=10000, seed=12345)})
    print(json.dumps({k: rows[-1][k] for k in ('gamma', 'NDCG@10', 'CatalogCoverage@10')}), flush=True)
model.representations = original
out.write(json.dumps({'run': int(run), 'design': spec['design'], 'graph': spec['graph'], 'seed': spec['seed'],
                      'gammas': rows}, indent=1))
out.close()
