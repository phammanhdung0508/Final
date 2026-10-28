"""Re-score a finished training run's selected model on CPU and save per-user NDCG@10.

Plan: docs/kg-gnn-graph-check-plan.md. The campaign runs kept only overall validation
metrics, so the paired bootstrap needs per-user scores recomputed from `final.a4ucp`. The
selected (best) model is loaded into a fresh CPU model of the same method and condition
and evaluated with the trainer's own `evaluate_model`. The re-scored metrics must equal
the run's recorded `selected_validation` exactly, or nothing is written.

The checkpoint is decoded with the storage layer's integrity and bound checks only; the
device-identity check is skipped because the run was a CUDA run being read on CPU. The
test split is never read.

Usage: python -m scripts.rescore_checkpoint --data <dataset dir> --manifest-sha256 <sha> \\
    --run-dir <runs/run-N> --out <new file>
"""

import argparse
import json
from pathlib import Path

import torch

from scripts.checkpoint_real_data import build
from scripts.checkpoint_storage import _decode, _policy
from scripts.kg_v2_validation import per_user_ndcg
from scripts.profiling_data import ProfilingData
from scripts.training_run import BATCH_SIZE
from scripts.vector_trainer import evaluate_model

SCHEMA = 'amazon4u-rescore-v1'


def rescore(data_dir, manifest_sha256, run_dir):
    run_dir = Path(run_dir)
    result = json.loads((run_dir / 'result.json').read_text())
    spec = result['spec']
    if spec['dataset_manifest_sha256'] != manifest_sha256:
        raise ValueError('run was trained on a different dataset manifest')
    data = ProfilingData(data_dir, manifest_sha256)
    trainer, expectations, _ = build(data, spec['method'], spec['condition'], seed=spec['seed'],
                                     batch_size=BATCH_SIZE[spec['method']], fingerprint=None, version=2,
                                     learning_rate=spec['learning_rate'])
    best = _decode((run_dir / 'final.a4ucp').read_bytes(), _policy(expectations['io_policy']))['best_model']
    if best['epoch'] != result['selected_epoch']:
        raise RuntimeError(f'checkpoint best epoch {best["epoch"]} != recorded {result["selected_epoch"]}')
    with torch.no_grad():
        for name, p in trainer.model.named_parameters():
            p.copy_(best['state_dict'][name])
    report = evaluate_model(trainer.model, trainer.targets, chunk_users=256)
    if report['overall_metrics'] != result['selected_validation']['overall_metrics']:
        raise RuntimeError('re-scored metrics do not reproduce the recorded validation result')
    return {'schema_version': SCHEMA, 'plan': 'docs/kg-gnn-graph-check-plan.md', 'run': run_dir.name,
            'spec': spec, 'selected_epoch': best['epoch'], 'dataset_manifest_sha256': manifest_sha256,
            'split': 'validation', 'test_execution': 'not_run_test_split_not_loaded',
            'reproduces_recorded_overall_metrics': True, 'overall_metrics': report['overall_metrics'],
            'ndcg': per_user_ndcg(report)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ('--data', '--manifest-sha256', '--run-dir', '--out'):
        ap.add_argument(name, required=True)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; overwrite refused')
    result = rescore(args.data, args.manifest_sha256, args.run_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(f'{result["run"]} NDCG@10={result["overall_metrics"]["NDCG@10"]} reproduced; {len(result["ndcg"])} users')


if __name__ == '__main__':
    main()
