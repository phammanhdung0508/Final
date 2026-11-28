"""KG-only minus LightGCN on Musical_Instruments validation, paired over shoppers.

KG-only is the KG-only of record (`kg-only-ppr-v2`, no seeds: the walk is deterministic).
LightGCN is the mean over its three seeds of each shopper's metric, from the reuse check
(`lightgcn-reuse-v2`), as the frozen reporting rule asks. The paired bootstrap uses 10,000
resamples and seed 12345. Validation only; no model is run.

Usage: python -m scripts.kg_only_lightgcn_contrast --kg-only <kg-only-ppr-v2 dir> \\
    --lightgcn <lightgcn-reuse-v2/check.json> --out <new json file>
"""

import argparse
import hashlib
import json
import statistics
from pathlib import Path

from scripts.bootstrap import paired_bootstrap
from scripts.kg_ppr_validation import BOOTSTRAP_SEED, METRICS, RESAMPLES, setting_name, write_new


def seed_mean(runs, metric):
    """`{user: mean over runs}`; every run must rank the same shoppers."""
    users = runs[0]['per_user'][metric].keys()
    if any(r['per_user'][metric].keys() != users for r in runs):
        raise ValueError('LightGCN seeds rank different shoppers')
    return {u: sum(r['per_user'][metric][u] for r in runs) / len(runs) for u in users}


def contrast(kg_only, lightgcn_runs, resamples=RESAMPLES):
    out = {}
    for m in METRICS:
        out[m] = paired_bootstrap(kg_only[m], seed_mean(lightgcn_runs, m), resamples=resamples, seed=BOOTSTRAP_SEED)
        per_seed = [r['overall_metrics'][m] for r in lightgcn_runs]
        out[m]['kg_only'] = sum(kg_only[m].values()) / len(kg_only[m])
        out[m]['lightgcn_seed_mean'] = statistics.mean(per_seed)
        out[m]['lightgcn_seed_sd'] = statistics.stdev(per_seed)
    return out


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(args):
    final_path = Path(args.kg_only) / 'final.json'
    final = json.loads(final_path.read_text())
    lightgcn = json.loads(Path(args.lightgcn).read_text())
    if final['dataset_manifest_sha256'] != lightgcn['dataset_manifest_sha256']:
        raise SystemExit('KG-only and LightGCN were scored on different datasets')
    out = {'schema_version': 'amazon4u-kg-only-lightgcn-contrast-v1', 'split': 'validation',
           'test_execution': 'not_run_test_split_not_loaded', 'contrast': 'KG-only - LightGCN',
           'kg_only': str(final_path), 'kg_only_sha256': _sha(final_path),
           'lightgcn': str(args.lightgcn), 'lightgcn_sha256': _sha(args.lightgcn),
           'bootstrap': {'resamples': RESAMPLES, 'seed': BOOTSTRAP_SEED}, 'conditions': {}}
    for condition, record in final['conditions'].items():
        s = record['setting']
        part_path = Path(args.kg_only) / 'parts' / condition / f'{setting_name(s["alpha"], s["fact_weight"], tuple(s["without"]))}.json'
        part = json.loads(part_path.read_text())
        if part['overall_metrics'] != record['kg_only']['overall_metrics']:
            raise SystemExit(f'{part_path} is not the KG-only of record')
        out['conditions'][condition] = contrast(part['per_user'], lightgcn['conditions'][condition])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('--kg-only', '--lightgcn', '--out'):
        ap.add_argument(name, required=True)
    args = ap.parse_args(argv)
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; overwrite refused')
    write_new(args.out, run(args), indent=2)


if __name__ == '__main__':
    main()
