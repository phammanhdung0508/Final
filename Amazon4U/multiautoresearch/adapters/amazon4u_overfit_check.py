"""KG + GNN overfit check on Kaggle: 3 diagnostic runs (docs/kg-gnn-overfit-check-plan.md).

Each run trains the no-facts KG + GNN with one more design part removed: run 1 without
the learned matrices, run 2 also without the ReLU, run 4 also averaging all layers. Run 3
was the first bundle of that last design; Kaggle refused it at submission because two GPU
sessions were already running, and run 4 replaces it. The
graph, condition, seed and learning rate are those of research training run 7, so only
the design differs. The runs are labelled diagnostic variants, validation only; they are
never part of the test.

Everything else is the research training campaign's (`amazon4u_research_training`): the
kernel saves the selected model, collection checks it, and the approval binds the plan,
sources, dataset and cap. The ledger is in `data/reports/kg-gnn-overfit-check-v1/runs/`,
capped at three bookings; the refused run 3 stays booked.

Usage:
  python -m multiautoresearch.adapters.amazon4u_overfit_check plan --manifest-sha256 <sha>
  python -m multiautoresearch.adapters.amazon4u_overfit_check bundle --run 1 \\
      --dataset-ref <owner/slug> --manifest-sha256 <sha> --out <fresh dir>
  python -m multiautoresearch.adapters.amazon4u_overfit_check launch --bundle <dir> \\
      --approval <file> --kaggle <kaggle executable>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_research_training as rt
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_gpu import _canonical, _sha256
from multiautoresearch.adapters.amazon4u_profile import KaggleDatasetCli, launch as profile_launch
from multiautoresearch.adapters.amazon4u_training import training_ledger

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'data/reports/kg-gnn-overfit-check-v1/runs'
PURPOSE = 'kg_gnn_overfit_check_v1'
SCHEMA_PLAN = 'amazon4u-overfit-check-plan-v1'
SCHEMA_APPROVAL = 'amazon4u-overfit-check-approval-v1'
RUNS = {1: 'no_matrices', 2: 'no_matrices_no_relu', 4: 'lightgcn_like'}
REPLACED = {3: 4}
GRAPH, CONDITION, LEARNING_RATE, SEED = 'no_metadata', 'all_ratings', 0.0005, 42
CAP_GPU_SECONDS = len(RUNS) * gc.BOOKING
APPROVAL_KEYS = {'schema_version', 'plan_sha256', 'source_bundle_sha256', 'dataset_ref',
                 'dataset_manifest_sha256', 'cap_gpu_seconds', 'approved_by', 'approved_on', 'statement'}


def run_spec(run, manifest_sha256):
    if run in REPLACED:
        raise Amazon4UError(f'run {run} was refused by Kaggle at submission; run {REPLACED[run]} replaces it')
    if run not in RUNS:
        raise Amazon4UError(f'run must be one of {sorted(RUNS)}')
    return {'graph': GRAPH, 'condition': CONDITION, 'learning_rate': LEARNING_RATE, 'seed': SEED,
            'batch_size': 1024, 'dataset_manifest_sha256': manifest_sha256,
            'graph_facts_manifest_sha256': None, 'stage': 'diagnostic', 'design': RUNS[run]}


def plan(manifest_sha256):
    return {'schema_version': SCHEMA_PLAN, 'documentation': 'docs/kg-gnn-overfit-check-plan.md',
            'category': 'Musical_Instruments', 'split': 'validation', 'compared_with': 'research-training-v1 run 7',
            'runs': {str(r): run_spec(r, manifest_sha256) for r in RUNS},
            'replaced_runs': {str(old): new for old, new in REPLACED.items()}, 'saves_model': gc.MODEL_NAME,
            'booking_seconds': gc.BOOKING, 'cap_gpu_seconds': CAP_GPU_SECONDS}


def plan_sha256(manifest_sha256):
    return _sha256(_canonical(plan(manifest_sha256)))


def build_bundle(run, dataset_ref, manifest_sha256, out_dir, *, root=ROOT):
    gc._check_refs(dataset_ref, manifest_sha256)
    return gc.write_bundle(run, run_spec(run, manifest_sha256), dataset_ref, None, None, out_dir, purpose=PURPOSE,
                           slug_prefix='amazon4u-overfit-check-run', kernel_template=rt.KERNEL,
                           plan_sha256=plan_sha256(manifest_sha256), max_runs=max(RUNS),
                           cap_gpu_seconds=CAP_GPU_SECONDS, saves_model=True, root=root)


def approve(approval, manifest, manifest_sha):
    if manifest.get('purpose') != PURPOSE or not manifest.get('saves_model'):
        raise Amazon4UError('not an overfit check bundle')
    if manifest['spec'] != run_spec(manifest['run'], manifest['dataset_manifest_sha256']) \
            or manifest['extra_dataset_refs']:
        raise Amazon4UError('bundle spec is not the planned run')
    if type(approval) is not dict or set(approval) != APPROVAL_KEYS \
            or approval['schema_version'] != SCHEMA_APPROVAL or approval['approved_by'] != 'user':
        raise Amazon4UError('approval must be a user overfit check approval')
    for key, want in (('plan_sha256', manifest['plan_sha256']),
                      ('source_bundle_sha256', manifest['source_bundle_sha256']),
                      ('dataset_ref', manifest['dataset_ref']),
                      ('dataset_manifest_sha256', manifest['dataset_manifest_sha256']),
                      ('cap_gpu_seconds', CAP_GPU_SECONDS)):
        if approval[key] != want:
            raise Amazon4UError(f'approval {key} does not match this bundle; launch refused')
    if type(approval['statement']) is not str or not approval['statement'].strip():
        raise Amazon4UError('approval must quote the user statement')


def launch(bundle_dir, approval_path, transport, datasets, *, reports=REPORTS, **kw):
    return profile_launch(bundle_dir, approval_path, transport, datasets, reports=reports, collect=gc.collect,
                          approve=approve, ledger=training_ledger, **kw)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='amazon4u_overfit_check')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('plan').add_argument('--manifest-sha256', required=True)
    b = sub.add_parser('bundle')
    b.add_argument('--run', type=int, required=True)
    for name in ('--dataset-ref', '--manifest-sha256', '--out'):
        b.add_argument(name, required=True)
    lp = sub.add_parser('launch')
    for name in ('--bundle', '--approval', '--kaggle'):
        lp.add_argument(name, required=True)
    lp.add_argument('--reports', default=str(REPORTS))
    args = parser.parse_args(argv)
    if args.command == 'plan':
        print(json.dumps({'plan': plan(args.manifest_sha256), 'plan_sha256': plan_sha256(args.manifest_sha256)},
                         indent=2))
        return 0
    if args.command == 'bundle':
        manifest = build_bundle(args.run, args.dataset_ref, args.manifest_sha256, args.out)
        print(json.dumps({'run': manifest['run'], 'kernel_ref': manifest['kernel_ref'], 'spec': manifest['spec'],
                          'source_bundle_sha256': manifest['source_bundle_sha256'],
                          'plan_sha256': manifest['plan_sha256']}, indent=2))
        return 0
    from multiautoresearch.adapters.amazon4u_kaggle import KaggleCliTransport
    record = launch(args.bundle, args.approval, KaggleCliTransport(args.kaggle), KaggleDatasetCli(args.kaggle),
                    reports=Path(args.reports))
    print(json.dumps({'run': record['run'], 'result_status': record['result_status']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
