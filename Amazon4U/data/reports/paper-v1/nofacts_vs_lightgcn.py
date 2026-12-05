"""SchemaHeteroGNN-base without facts (runs 41-43) minus LightGCN (21, 29, 30), seed-matched paired
bootstrap of per-user NDCG@10 (10,000 resamples, seed 12345). Validation only.
Usage: python nofacts_vs_lightgcn.py <out.json, must not exist>"""
import json
import sys

from scripts.bootstrap import paired_bootstrap

H = '/home/sunf/FSB/Final/Amazon4U/data/reports/kg-gnn-v3-hillclimb-v1/runs/'
out = open(sys.argv[1], 'x')
nd = lambda r: json.load(open(H + f'run-{r}/result.json'))['per_user']['NDCG@10']
res = {str(s): paired_bootstrap(nd(a), nd(b), resamples=10000, seed=12345) for s, a, b in ((42, 41, 21), (2026, 42, 29), (3407, 43, 30))}
out.write(json.dumps(res, indent=1))
out.close()
print({s: (round(v['mean_difference'], 4), [round(x, 4) for x in v['ci95']]) for s, v in res.items()})
