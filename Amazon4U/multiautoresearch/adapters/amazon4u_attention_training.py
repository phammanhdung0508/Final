"""Attention KG + GNN training on Kaggle (configs/attention-training-amendment.json).

The labelled variant "Attention KG + GNN" (docs/attention-variant-plan.md) is the no-matrices
KG + GNN with node-aware relation attention, trained on the extended graph only: the no-facts
twin equals the existing no-matrices no-facts model by construction and is not retrained.
It reuses the research training kernel, collection, result checks and final rule
(`amazon4u_research_training`). What differs:

- **Runs.** Tuning runs 1 to 6 try learning rates 0.0005, 0.001 and 0.002 at seed 42 for
  each condition. Final runs 7 to 10 train seeds 2026 and 3407 at the condition's best
  collected tuning rate.
- **Booking.** 18,000 s per run: attention measured 2.4x slower per CPU forward and backward
  pass, so a 100-epoch run must still fit.
- **Ledger** in `data/reports/attention-training-v1/runs/`, one cap for all 10 runs.

Usage:
  python -m multiautoresearch.adapters.amazon4u_attention_training plan --manifest-sha256 <sha> \\
      --facts-sha256 <sha>
  python -m multiautoresearch.adapters.amazon4u_attention_training bundle --run 1 \\
      --dataset-ref <owner/slug> --manifest-sha256 <sha> --facts <dir> --facts-sha256 <sha> --out <fresh dir>
  python -m multiautoresearch.adapters.amazon4u_attention_training launch --bundle <dir> \\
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
from multiautoresearch.adapters.amazon4u_profile import KaggleDatasetCli, launch as profile_launch, \
    recover as profile_recover
from multiautoresearch.adapters.amazon4u_training import LEARNING_RATES, training_ledger

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'data/reports/attention-training-v1/runs'
PURPOSE = 'attention_training_v1'
SCHEMA_PLAN = 'amazon4u-attention-training-plan-v1'
SCHEMA_APPROVAL = 'amazon4u-attention-training-approval-v1'
GRAPH, DESIGN = 'kg_v2_c', 'no_matrices_attention'
TUNING = {i + 1: (c, lr) for i, (c, lr) in enumerate((c, lr) for c in rt.CONDITIONS for lr in LEARNING_RATES)}
FINAL = {len(TUNING) + i + 1: (c, seed) for i, (c, seed) in
         enumerate((c, seed) for c in rt.CONDITIONS for seed in rt.FINAL_SEEDS)}
# Run 11 repeats run 1 under a new kernel: run 1's push was reported as canceled and its kernel
# never left Kaggle's queue. Run 1 stays recorded as failed (user, 2026-11-10: "yes please").
REPLACEMENTS = {11: 1}
MAX_RUNS = len(TUNING) + len(FINAL) + len(REPLACEMENTS)
BOOKING = 18000
CAP_GPU_SECONDS = 20 * 3600
APPROVAL_KEYS = gc.APPROVAL_KEYS


def run_spec(run, manifest_sha256, facts_sha256, reports=REPORTS):
    """The runner's `spec` for planned run `run`; a final run needs its condition's tuning collected."""
    run = REPLACEMENTS.get(run, run)
    if run in TUNING:
        condition, lr = TUNING[run]
        spec = rt._spec(GRAPH, condition, lr, rt.TUNING_SEED, 'tuning', manifest_sha256, facts_sha256)
    elif run in FINAL:
        condition, seed = FINAL[run]
        lr = rt.select_learning_rate(reports, GRAPH, condition)
        if lr is None:
            raise Amazon4UError('final runs wait until all three tuning runs of the condition are collected')
        spec = rt._spec(GRAPH, condition, lr, seed, 'final', manifest_sha256, facts_sha256)
    else:
        raise Amazon4UError(f'run must be 1 to {MAX_RUNS}')
    return spec | {'design': DESIGN}


def plan(manifest_sha256, facts_sha256):
    return {'schema_version': SCHEMA_PLAN, 'documentation': 'docs/attention-variant-plan.md',
            'amendment': 'configs/attention-training-amendment.json', 'category': 'Musical_Instruments',
            'split': 'validation', 'design': DESIGN,
            'tuning_runs': {str(r): run_spec(r, manifest_sha256, facts_sha256) for r in TUNING},
            'final_runs': {str(r): {'graph': GRAPH, 'condition': c, 'seed': seed} for r, (c, seed) in FINAL.items()},
            'replacement_runs': {str(r): {'repeats': old} for r, old in REPLACEMENTS.items()},
            'final_rule': rt.plan(manifest_sha256, facts_sha256)['final_rule'],
            'saves_model': gc.MODEL_NAME, 'graph_facts_dataset_ref': gc.FACTS_DATASET,
            'booking_seconds': BOOKING, 'cap_gpu_seconds': CAP_GPU_SECONDS}


def plan_sha256(manifest_sha256, facts_sha256):
    return _sha256(_canonical(plan(manifest_sha256, facts_sha256)))


def build_bundle(run, dataset_ref, manifest_sha256, facts_dir, facts_sha256, out_dir, *, root=ROOT, reports=REPORTS):
    gc._check_refs(dataset_ref, manifest_sha256, facts_sha256)
    return gc.write_bundle(run, run_spec(run, manifest_sha256, facts_sha256, reports), dataset_ref, facts_dir,
                           facts_sha256, out_dir, purpose=PURPOSE, slug_prefix='amazon4u-attention-train-run',
                           kernel_template=rt.KERNEL, plan_sha256=plan_sha256(manifest_sha256, facts_sha256),
                           max_runs=MAX_RUNS, cap_gpu_seconds=CAP_GPU_SECONDS, saves_model=True,
                           booking=BOOKING, root=root)


def approver(reports):
    """The user's approval of all 10 runs, bound to the plan, sources, data, facts and cap."""
    def approve(approval, manifest, manifest_sha):
        if manifest.get('purpose') != PURPOSE or not manifest.get('saves_model'):
            raise Amazon4UError('not an attention training bundle')
        spec = manifest['spec']
        if spec != run_spec(manifest['run'], manifest['dataset_manifest_sha256'],
                            manifest['graph_facts_manifest_sha256'], reports):
            raise Amazon4UError('bundle spec is not the planned run')
        if manifest['timeout_seconds'] != BOOKING:
            raise Amazon4UError('bundle booking is not the planned one')
        if manifest['extra_dataset_refs'] != [gc.FACTS_DATASET]:
            raise Amazon4UError('bundle graph facts dataset is not the planned one')
        if type(approval) is not dict or set(approval) != APPROVAL_KEYS \
                or approval['schema_version'] != SCHEMA_APPROVAL or approval['approved_by'] != 'user':
            raise Amazon4UError('approval must be a user attention training approval')
        for key, want in (('plan_sha256', manifest['plan_sha256']),
                          ('source_bundle_sha256', manifest['source_bundle_sha256']),
                          ('dataset_ref', manifest['dataset_ref']),
                          ('dataset_manifest_sha256', manifest['dataset_manifest_sha256']),
                          ('graph_facts_dataset_ref', gc.FACTS_DATASET),
                          ('graph_facts_manifest_sha256', manifest['graph_facts_manifest_sha256']),
                          ('cap_gpu_seconds', CAP_GPU_SECONDS)):
            if approval[key] != want:
                raise Amazon4UError(f'approval {key} does not match this bundle; launch refused')
        if type(approval['statement']) is not str or not approval['statement'].strip():
            raise Amazon4UError('approval must quote the user statement')
    return approve


def launch(bundle_dir, approval_path, transport, datasets, *, reports=REPORTS, **kw):
    return profile_launch(bundle_dir, approval_path, transport, datasets, reports=reports, collect=gc.collect,
                          approve=approver(reports), ledger=training_ledger, **kw)


def recover(bundle_dir, approval_path, transport, *, reports=REPORTS, **kw):
    return profile_recover(bundle_dir, approval_path, transport, reports=reports, collect=gc.collect,
                           approve=approver(reports), **kw)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='amazon4u_attention_training')
    sub = parser.add_subparsers(dest='command', required=True)
    pl = sub.add_parser('plan')
    for name in ('--manifest-sha256', '--facts-sha256'):
        pl.add_argument(name, required=True)
    b = sub.add_parser('bundle')
    b.add_argument('--run', type=int, required=True)
    for name in ('--dataset-ref', '--manifest-sha256', '--facts', '--facts-sha256', '--out'):
        b.add_argument(name, required=True)
    b.add_argument('--reports', default=str(REPORTS))
    for command in ('launch', 'recover'):
        lp = sub.add_parser(command)
        for name in ('--bundle', '--approval', '--kaggle'):
            lp.add_argument(name, required=True)
        lp.add_argument('--reports', default=str(REPORTS))
    args = parser.parse_args(argv)
    if args.command == 'plan':
        print(json.dumps({'plan': plan(args.manifest_sha256, args.facts_sha256),
                          'plan_sha256': plan_sha256(args.manifest_sha256, args.facts_sha256)}, indent=2))
        return 0
    if args.command == 'bundle':
        manifest = build_bundle(args.run, args.dataset_ref, args.manifest_sha256, args.facts, args.facts_sha256,
                                args.out, reports=Path(args.reports))
        print(json.dumps({'run': manifest['run'], 'kernel_ref': manifest['kernel_ref'], 'spec': manifest['spec'],
                          'timeout_seconds': manifest['timeout_seconds'],
                          'source_bundle_sha256': manifest['source_bundle_sha256'],
                          'plan_sha256': manifest['plan_sha256']}, indent=2))
        return 0
    from multiautoresearch.adapters.amazon4u_kaggle import KaggleCliTransport
    transport = KaggleCliTransport(args.kaggle)
    if args.command == 'recover':
        record = recover(args.bundle, args.approval, transport, reports=Path(args.reports))
    else:
        record = launch(args.bundle, args.approval, transport, KaggleDatasetCli(args.kaggle),
                        reports=Path(args.reports))
    print(json.dumps({'run': record['run'], 'result_status': record['result_status']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
