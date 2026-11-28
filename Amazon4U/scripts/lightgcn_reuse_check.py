"""Check that the v2.2.0 LightGCN validation runs can be reused under v3 (Draft 6).

For each chosen run (`configs/final-test-plan.json`, LightGCN), on CPU and without training:

1. Provenance. The run's dataset fingerprint is the one given, the saved checkpoint matches
   its recorded SHA-256, and each file the reload uses is compared with the commit the run
   was built from.
2. Reproduction. The selected epoch's weights are loaded and validation is scored with
   today's code. The overall metrics must equal the recorded ones exactly, or the check fails.

Per-user NDCG@10 and HitRate@10 and each user's top 20 are saved for later paired
contrasts and coverage. Validation only; the test split is never read.

Usage: python -m scripts.lightgcn_reuse_check --data <dataset dir> --manifest-sha256 <sha> \\
    --runs <training-mi-v1 dir> --out <new json file>
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from scripts.checkpoint_real_data import build
from scripts.checkpoint_storage import _decode, _policy
from scripts.profiling_data import CONDITIONS, ProfilingData
from scripts.vectorized_evaluation import evaluate_model

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / 'configs/final-test-plan.json'
TOP = 20


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def code_drift(commit, files):
    """`{file: 'same' | 'changed' | 'new'}` for each `scripts/` file, against `commit`."""
    out = {}
    for f in files:
        old = subprocess.run(['git', 'show', f'{commit}:Amazon4U/{f}'], cwd=ROOT, capture_output=True)
        out[f] = 'new' if old.returncode else 'same' if old.stdout == (ROOT / f).read_bytes() else 'changed'
    return out


def reload_path():
    """The loaded `scripts/` files, as project-relative paths."""
    return sorted(Path(m.__file__).resolve().relative_to(ROOT).as_posix() for n, m in sys.modules.items()
                  if n.startswith('scripts.') and getattr(m, '__file__', None))


def reload(data, run_dir):
    """(model, result) for a LightGCN run's selected epoch, after checking its checkpoint hash."""
    result = json.loads((run_dir / 'result.json').read_text())
    record = json.loads((run_dir / 'record.json').read_text())
    spec = result['spec']
    if spec['method'] != 'LightGCN':
        raise ValueError(f'{run_dir} is not a LightGCN run')
    if _sha256(run_dir / 'final.a4ucp') != record['files']['final.a4ucp']['sha256']:
        raise RuntimeError(f'{run_dir}/final.a4ucp differs from its recorded SHA-256')
    trainer, expectations, _ = build(data, 'LightGCN', spec['condition'], seed=spec['seed'],
                                     batch_size=spec['batch_size'], fingerprint=None, version=2,
                                     learning_rate=spec['learning_rate'])
    best = _decode((run_dir / 'final.a4ucp').read_bytes(), _policy(expectations['io_policy']))['best_model']
    if best['epoch'] != result['selected_epoch']:
        raise RuntimeError(f'{run_dir} checkpoint is not the selected epoch')
    with torch.no_grad():
        for key, p in trainer.model.named_parameters():
            p.copy_(best['state_dict'][key])
    return trainer.model, result, record


def check_run(data, run_dir, manifest_sha256):
    model, result, record = reload(data, run_dir)
    spec = result['spec']
    if record['dataset_manifest_sha256'] != manifest_sha256 or spec['dataset_manifest_sha256'] != manifest_sha256:
        raise RuntimeError(f'{run_dir} was trained on another dataset')
    report = evaluate_model(model, data.validation_targets(), chunk_users=512)
    recorded = result['selected_validation']['overall_metrics']
    if report['overall_metrics'] != recorded:
        raise RuntimeError(f'{run_dir} does not reproduce its recorded validation result: '
                           f'{report["overall_metrics"]} != {recorded}')
    rows = report['per_user_results']
    return {'run': run_dir.name, 'condition': spec['condition'], 'seed': spec['seed'],
            'learning_rate': spec['learning_rate'], 'selected_epoch': result['selected_epoch'],
            'bundle_sha256': result['run_binding']['bundle_sha256'],
            'overall_metrics': report['overall_metrics'], 'reproduced': True,
            'per_user': {'NDCG@10': {r['user_id']: r['metrics']['NDCG@10'] for r in rows},
                         'HitRate@10': {r['user_id']: r['metrics']['HitRate@10'] for r in rows},
                         f'top_{TOP}': {r['user_id']: r[f'top_{TOP}'] for r in rows}}}


def run(args):
    data = ProfilingData(args.data, args.manifest_sha256)
    plan = json.loads(PLAN.read_text())['models']['LightGCN']
    runs = Path(args.runs) / 'runs'
    index = json.loads((Path(args.runs) / 'bundles/final-index.json').read_text())
    path = reload_path()
    out = {'schema_version': 'amazon4u-lightgcn-reuse-check-v1', 'plan': 'docs/protocol-v3-amendment-proposal.md (Draft 6)',
           'split': 'validation', 'test_execution': 'not_run_test_split_not_loaded',
           'dataset_manifest_sha256': args.manifest_sha256, 'trained_from_commit': index['git_commit'],
           'code_since_training': code_drift(index['git_commit'], path), 'conditions': {}}
    for condition in CONDITIONS:
        out['conditions'][condition] = [check_run(data, runs / f'run-{i}', args.manifest_sha256)
                                        for i in plan[condition]]
        print(condition, [(r['run'], r['overall_metrics']['NDCG@10']) for r in out['conditions'][condition]], flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('--data', '--manifest-sha256', '--runs', '--out'):
        ap.add_argument(name, required=True)
    args = ap.parse_args(argv)
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; overwrite refused')
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    result = run(args)
    from scripts.kg_ppr_validation import write_new
    write_new(args.out, result, indent=2)


if __name__ == '__main__':
    main()
