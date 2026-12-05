"""Where does the KG gain come from? Validation only, no training.

KG gain = SchemaHeteroGNN-base (runs 19, 27, 28) minus the same model without facts (runs 41, 42, 43),
seed-matched, per-user NDCG@10, paired bootstrap (10,000 resamples, seed 12345). Users split by:
- whether their validation purchase shares the deepest category with a past purchase;
- whether it is from a brand they bought before;
- the validation product's training buyers (1-4, 5-19, 20-99, 100+).
Also the same splits for SchemaHeteroGNN-base minus LightGCN (runs 21, 29, 30).
Usage: python why_kg_helps.py <out.json, must not exist>
"""
import json
import sys
from collections import Counter

from scripts.bootstrap import paired_bootstrap
from scripts.profiling_data import ProfilingData
from scripts.rq_behaviour import product_types

B = '/home/sunf/FSB/Final/Amazon4U/'
H = B + 'data/reports/kg-gnn-v3-hillclimb-v1/runs/'
out = open(sys.argv[1], 'x')
data = ProfilingData(B + 'data/reports/profiling-mi-v1/dataset-flat', '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc')
targets = {u: p for u, p, _ in data.validation_targets()}
hist = {}
for u, p, *_ in data.train:
    hist.setdefault(u, set()).add(p)
buyers = Counter(p for _, p in {(u, p) for u, p, *_ in data.train})
types = {p: t[0] for p, t in product_types(data.product_categories).items()}
brands = {p: b[2:] for p, b in data.product_brands.items()}


def same(values, u):
    t = targets[u]
    past = {values[p] for p in hist[u] if p in values}
    if t not in values or not past:
        return 'unknown'
    return 'yes' if values[t] in past else 'no'


def buyer_group(u):
    n = buyers[targets[u]]
    return '1-4' if n <= 4 else '5-19' if n <= 19 else '20-99' if n <= 99 else '100+'


SPLITS = {'target_same_category': lambda u: same(types, u), 'target_past_brand': lambda u: same(brands, u),
          'target_buyers': buyer_group}


def nd(run):
    return json.load(open(H + f'run-{run}/result.json'))['per_user']['NDCG@10']


CONTRASTS = {'KG gain (base minus no facts)': [(19, 41), (27, 42), (28, 43)],
             'base minus LightGCN': [(19, 21), (27, 29), (28, 30)]}
res = {}
for name, pairs in CONTRASTS.items():
    res[name] = {}
    loaded = [(nd(a), nd(b)) for a, b in pairs]
    for split, f in SPLITS.items():
        groups = {}
        for u in loaded[0][0]:
            groups.setdefault(f(u), []).append(u)
        res[name][split] = {}
        for g, users in sorted(groups.items()):
            per_seed = [paired_bootstrap({u: a[u] for u in users}, {u: b[u] for u in users}, resamples=10000, seed=12345)
                        for a, b in loaded]
            res[name][split][g] = {'users': len(users),
                                   'mean_difference': sum(x['mean_difference'] for x in per_seed) / 3,
                                   'per_seed': [{'mean_difference': x['mean_difference'], 'ci95': x['ci95']} for x in per_seed],
                                   'share_of_total_gain': None}
        total = sum(v['mean_difference'] * v['users'] for v in res[name][split].values())
        for v in res[name][split].values():
            v['share_of_total_gain'] = v['mean_difference'] * v['users'] / total if total else None
out.write(json.dumps(res, indent=1))
out.close()
for name, splits in res.items():
    print('==', name)
    for split, groups in splits.items():
        print(' ', split)
        for g, v in groups.items():
            print(f"    {g:8s} users {v['users']:6d} mean {v['mean_difference']:+.4f} share {v['share_of_total_gain']:+.2f} ci",
                  [[round(c, 4) for c in s['ci95']] for s in v['per_seed']])
