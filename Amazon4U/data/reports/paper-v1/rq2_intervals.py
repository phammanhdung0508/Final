"""RQ2 intervals: per training-purchase group (3, 4-5, 6-9, 10+), paired bootstrap of per-user
NDCG@10 for the paper's KG contrasts (10,000 resamples, seed 12345). Validation only.
Usage: python rq2_intervals.py <out.json, must not exist>"""
import json
import sys

from scripts.bootstrap import paired_bootstrap
from scripts.profiling_data import ProfilingData

B = '/home/sunf/FSB/Final/Amazon4U/'
H = B + 'data/reports/kg-gnn-v3-hillclimb-v1/'
out = open(sys.argv[1], 'x')
data = ProfilingData(B + 'data/reports/profiling-mi-v1/dataset-flat', '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc')
hist = {}
for u, p, *_ in data.train:
    hist.setdefault(u, set()).add(p)


def group(n):
    return '3' if n == 3 else '4-5' if n <= 5 else '6-9' if n <= 9 else '10+'


def nd(path):
    return json.load(open(H + path + '/result.json'))['per_user']['NDCG@10']


kg = json.load(open(B + 'data/reports/kg-only-ppr-v2/parts/all_ratings/a0.3-w2-without-accessory+series.json'))['per_user']['NDCG@10']
pairs = {'combined minus LightGCN (seed 42)': (nd('runs-vast/run-78'), nd('runs/run-21')),
         'combined minus KG + GNN without facts (seed 42)': (nd('runs-vast/run-78'), nd('runs/run-41')),
         'KG-only minus LightGCN (seed 42)': (kg, nd('runs/run-21'))}
res = {}
for name, (a, b) in pairs.items():
    res[name] = {}
    for g in ('3', '4-5', '6-9', '10+'):
        users = [u for u in a if group(len(hist[u])) == g]
        res[name][g] = paired_bootstrap({u: a[u] for u in users}, {u: b[u] for u in users}, resamples=10000, seed=12345)
out.write(json.dumps(res, indent=1))
out.close()
for n, v in res.items():
    print(n, {g: (round(x['mean_difference'], 4), [round(y, 4) for y in x['ci95']]) for g, x in v.items()})
