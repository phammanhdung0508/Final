"""Every number in the paper (docs/paper-outline.md), from saved validation runs. No training.

Per method: overall metrics (mean and min-max over seeds), CatalogCoverage@5/@20 from the saved
top-20 lists, RQ1/RQ3 shares (scripts.rq_behaviour, the final test's definitions), RQ2 NDCG@10
by training-purchase group (3, 4-5, 6-9, 10+), and paired bootstraps (10,000 resamples, seed
12345) for the agreed contrasts, seed-matched where both sides have seeds. Validation only.
Usage: python paper_numbers.py <out.json, must not exist>
"""
import json
import sys
from collections import Counter

from scripts.bootstrap import paired_bootstrap
from scripts.popularity import evaluate_popularity
from scripts.profiling_data import ProfilingData
from scripts.report_extras import catalog_coverage
from scripts.rq_behaviour import behaviour, product_types, summarize

B = '/home/sunf/FSB/Final/Amazon4U/'
H = B + 'data/reports/kg-gnn-v3-hillclimb-v1/'
KG_ONLY = B + 'data/reports/kg-only-ppr-v2/parts/all_ratings/a0.3-w2-without-accessory+series.json'
MANIFEST = '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc'
SEEDED = {'KG + GNN (combined)': {42: 'runs-vast/run-78'},
          'KG + GNN (run 19 design)': {42: 'runs/run-19', 2026: 'runs/run-27', 3407: 'runs/run-28'},
          'KG + GNN without facts': {42: 'runs/run-41', 2026: 'runs/run-42', 3407: 'runs/run-43'},
          'LightGCN': {42: 'runs/run-21', 2026: 'runs/run-29', 3407: 'runs/run-30'},
          'restart (A)': {42: 'runs-vast/run-67'}, 'restart + self-links (A)': {42: 'runs-vast/run-68'},
          'link attention (A2)': {42: 'runs-vast/run-69'}, 'user facts (B)': {42: 'runs-vast/run-73'},
          'neighbour cap (C)': {42: 'runs-vast/run-75'}}
GROUPS = ((3, 3), (4, 5), (6, 9), (10, None))
METRICS = ('NDCG@5', 'NDCG@10', 'NDCG@20', 'HitRate@10', 'CatalogCoverage@10')

out_path = sys.argv[1]
out = open(out_path, 'x')
data = ProfilingData(B + 'data/reports/profiling-mi-v1/dataset-flat', MANIFEST)
context = data.context('all_ratings')
targets = {u: p for u, p, _ in data.validation_targets()}
histories = {}
for u, p, *_ in data.train:
    histories.setdefault(u, []).append(p)
purchases = {u: len(set(ps)) for u, ps in histories.items()}
types = product_types(data.product_categories)
brands = {p: b[2:] for p, b in data.product_brands.items()}
pool = len(context.warm_items)


def group(n):
    for lo, hi in GROUPS:
        if n >= lo and (hi is None or n <= hi):
            return f'{lo}+' if hi is None else (f'{lo}' if lo == hi else f'{lo}-{hi}')
    return 'other'


def describe(per_user_ndcg, top_20, overall):
    rows = [{'user_id': u, 'top_10': top[:10], 'target_item': targets[u]} for u, top in top_20.items()]
    by = {}
    for u, v in per_user_ndcg.items():
        by.setdefault(group(purchases[u]), []).append(v)
    cov = catalog_coverage(top_20.values(), pool)
    if abs(cov['CatalogCoverage@10'] - overall['CatalogCoverage@10']) > 1e-12:
        raise SystemExit('saved top-20 lists do not reproduce the recorded coverage')
    return {'overall': {k: overall[k] for k in METRICS if k in overall} | cov,
            'RQ2_NDCG@10': {g: {'users': len(v), 'mean': sum(v) / len(v)} for g, v in sorted(by.items())},
            'RQ': summarize(behaviour({'per_user_results': rows}, histories, types, brands))}


result, per_user = {'split': 'validation', 'condition': 'all_ratings', 'test_execution': 'not_run_test_split_not_loaded',
                    'methods': {}}, {}
for name, seeds in SEEDED.items():
    result['methods'][name] = {'runs': {}}
    for seed, path in seeds.items():
        r = json.load(open(H + path + '/result.json'))
        if r['spec']['seed'] != seed or r['spec'].get('condition') != 'all_ratings':
            raise SystemExit(f'{path}: unexpected spec')
        result['methods'][name]['runs'][seed] = {'run': path} | describe(r['per_user']['NDCG@10'], r['top_20'],
                                                                         r['selected_validation'])
        per_user[(name, seed)] = r['per_user']['NDCG@10']
    print(name, flush=True)

kg = json.load(open(KG_ONLY))
result['methods']['KG-only (PPR)'] = {'runs': {'deterministic': describe(kg['per_user']['NDCG@10'], kg['per_user']['top_20'],
                                                                          kg['overall_metrics'])}}
per_user[('KG-only (PPR)', None)] = kg['per_user']['NDCG@10']
pop = evaluate_popularity(context, list(data.validation_targets()))
pop_ndcg = {r['user_id']: r['metrics']['NDCG@10'] for r in pop['per_user_results']}
result['methods']['Popularity'] = {'runs': {'deterministic': describe(
    pop_ndcg, {r['user_id']: r['top_20'] for r in pop['per_user_results']}, pop['overall_metrics'])}}
per_user[('Popularity', None)] = pop_ndcg

for m in result['methods'].values():
    runs = list(m['runs'].values())
    m['mean'] = {k: sum(r['overall'][k] for r in runs) / len(runs) for k in runs[0]['overall']}
    m['min'] = {k: min(r['overall'][k] for r in runs) for k in runs[0]['overall']}
    m['max'] = {k: max(r['overall'][k] for r in runs) for k in runs[0]['overall']}


def contrast(a, b, seeds):
    return {str(s): paired_bootstrap(per_user[(a, sa)], per_user[(b, sb)], resamples=10000, seed=12345)
            for s, sa, sb in seeds}


three = [(s, s, s) for s in (42, 2026, 3407)]
result['contrasts'] = {
    'combined minus LightGCN': contrast('KG + GNN (combined)', 'LightGCN', [(42, 42, 42)]),
    'combined minus KG + GNN without facts': contrast('KG + GNN (combined)', 'KG + GNN without facts', [(42, 42, 42)]),
    'combined minus run 19 design': contrast('KG + GNN (combined)', 'KG + GNN (run 19 design)', [(42, 42, 42)]),
    'run 19 design minus KG + GNN without facts': contrast('KG + GNN (run 19 design)', 'KG + GNN without facts', three),
    'run 19 design minus LightGCN': contrast('KG + GNN (run 19 design)', 'LightGCN', three),
    'KG-only minus LightGCN': contrast('KG-only (PPR)', 'LightGCN', [(s, None, s) for s in (42, 2026, 3407)]),
    'combined minus KG-only': contrast('KG + GNN (combined)', 'KG-only (PPR)', [(42, 42, None)]),
    'combined minus Popularity': contrast('KG + GNN (combined)', 'Popularity', [(42, 42, None)]),
}
for name in ('restart (A)', 'restart + self-links (A)', 'link attention (A2)', 'user facts (B)', 'neighbour cap (C)',
             'KG + GNN (run 19 design)'):
    result['contrasts'][f'{name} minus combined'] = contrast(name, 'KG + GNN (combined)', [(42, 42, 42)])
out.write(json.dumps(result, indent=1))
out.close()
print('done')
