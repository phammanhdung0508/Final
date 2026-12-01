"""Two fixes for KG + GNN on Kaggle, each tested on its own: 9 planned validation runs and a repeat.

A diagnostic, not a model of record (docs/kg-gnn-v3-negatives-plan.md). Every run is the
step 4 recipe (all ratings, learning rate 0.0005, `no_matrices` design) at seeds 42, 2026
and 3407, with one fix:

- runs 1 to 3, `kg_v3`, and runs 4 to 6, `no_metadata`: each negative is drawn in
  proportion to `round(1000 * buyers ** 0.75)` (`graph_check_run --negatives popularity_0.75`);
- runs 7 to 9, `kg_v3`: the fact-table penalty (`graph_check_run --fact-penalty`);
- run 10 repeats run 4, which Kaggle refused before it started.

The kernel, graph dataset, graph check, bookings and queue limit are step 4's
(`amazon4u_kg_gnn_v3`). All runs are one batch with one user approval, bound to the plan
digest, the source bundle digest, both datasets, the graph manifest and the cap. The cap is
below the bookings together, so later runs launch only once earlier ones are collected
and count their actual use. The ledger is `data/reports/kg-gnn-v3-negatives-v1/runs/`. This
module loads no retired v2 script (tests/test_amazon4u_kg_gnn_v3_fixes.py).

Usage:
  python -m multiautoresearch.adapters.amazon4u_kg_gnn_v3_fixes plan --manifest-sha256 <sha>
  python -m multiautoresearch.adapters.amazon4u_kg_gnn_v3_fixes bundle --run 1 \\
      --dataset-ref <owner/slug> --manifest-sha256 <sha> --graph <dir> --out <fresh dir>
  python -m multiautoresearch.adapters.amazon4u_kg_gnn_v3_fixes launch --bundle <dir> \\
      --approval <file> --kaggle <kaggle executable>
  python -m multiautoresearch.adapters.amazon4u_kg_gnn_v3_fixes recover --bundle <dir> \\
      --approval <file> --kaggle <kaggle executable>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_kg_gnn_v3 as v3
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_gpu import _canonical, _sha256
from multiautoresearch.adapters.amazon4u_kg_gnn_v3 import BOOKINGS, GRAPH_DATASET, KERNEL, QUEUE_LIMIT_SECONDS, \
    check_graph
from multiautoresearch.adapters.amazon4u_profile import KaggleDatasetCli, launch as profile_launch, \
    recover as profile_recover
from multiautoresearch.adapters.amazon4u_training import training_ledger
from scripts.graph_check_run import FACT_PENALTY

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'data/reports/kg-gnn-v3-negatives-v1/runs'
PURPOSE = 'kg_gnn_v3_fixes_v1'
SCHEMA_PLAN = 'amazon4u-kg-gnn-v3-fixes-plan-v1'
SCHEMA_APPROVAL = 'amazon4u-kg-gnn-v3-fixes-approval-v1'
DOCUMENTATION = 'docs/kg-gnn-v3-negatives-plan.md'
SLUG_PREFIX = 'amazon4u-kg-gnn-v3-fix-run'
DESIGN, CONDITION, LEARNING_RATE = 'no_matrices', 'all_ratings', 0.0005
SEEDS = (42, 2026, 3407)
FIXES = {'negatives': {'negatives': 'popularity_0.75'}, 'fact_penalty': {'fact_penalty': FACT_PENALTY}}
RUNS = {i + 1: (graph, fix, seed) for i, (graph, fix, seed) in enumerate(
    (graph, fix, seed) for graph, fix in (('kg_v3', 'negatives'), ('no_metadata', 'negatives'), ('kg_v3', 'fact_penalty'))
    for seed in SEEDS)}
# Run 10 repeats run 4, whose push Kaggle refused at its two-session limit before it started.
RUNS[10] = RUNS[4]
BATCH, CAP_GPU_SECONDS = 1, 43200
APPROVAL_KEYS = {'schema_version', 'batch', 'plan_sha256', 'source_bundle_sha256', 'dataset_ref',
                 'dataset_manifest_sha256', 'graph_dataset_ref', 'graph_manifest_sha256', 'cap_gpu_seconds',
                 'approved_by', 'approved_on', 'statement'}


def run_spec(run, manifest_sha256):
    """The runner's `spec` for planned run `run`; refuses any run outside the plan."""
    if run not in RUNS:
        raise Amazon4UError(f'run must be one of {sorted(RUNS)}')
    graph, fix, seed = RUNS[run]
    # Read at call time, as `check_graph` reads it, so both see the same pinned graph.
    return {'graph': graph, 'condition': CONDITION, 'learning_rate': LEARNING_RATE, 'seed': seed,
            'batch_size': 1024, 'dataset_manifest_sha256': manifest_sha256,
            'graph_facts_manifest_sha256': v3.GRAPH_MANIFEST_SHA256 if graph == 'kg_v3' else None,
            'design': DESIGN, **FIXES[fix]}


def plan(manifest_sha256):
    return {'schema_version': SCHEMA_PLAN, 'documentation': DOCUMENTATION, 'category': 'Musical_Instruments',
            'split': 'validation', 'design': DESIGN,
            'runs': {str(r): run_spec(r, manifest_sha256) for r in RUNS},
            'batches': {str(BATCH): {'runs': sorted(RUNS), 'cap_gpu_seconds': CAP_GPU_SECONDS}},
            'dropped_v3_link_types': ['series', 'accessory'], 'saves_model': gc.MODEL_NAME,
            'graph_dataset_ref': GRAPH_DATASET, 'booking_seconds': BOOKINGS,
            'queue_limit_seconds': QUEUE_LIMIT_SECONDS}


def plan_sha256(manifest_sha256):
    return _sha256(_canonical(plan(manifest_sha256)))


def build_bundle(run, dataset_ref, manifest_sha256, graph_dir, out_dir, *, root=ROOT):
    gc._check_refs(dataset_ref, manifest_sha256)
    spec = run_spec(run, manifest_sha256)
    return gc.write_bundle(run, spec, dataset_ref, graph_dir, spec['graph_facts_manifest_sha256'], out_dir,
                           purpose=PURPOSE, slug_prefix=SLUG_PREFIX, kernel_template=KERNEL,
                           plan_sha256=plan_sha256(manifest_sha256), max_runs=len(RUNS),
                           cap_gpu_seconds=CAP_GPU_SECONDS, saves_model=True, booking=BOOKINGS[spec['graph']],
                           root=root, facts_dataset=GRAPH_DATASET,
                           check_facts=lambda d, _sha: check_graph(d, manifest_sha256))


def approve(approval, manifest, manifest_sha):
    """The user's approval of the batch, bound to the plan, sources, data, graph and cap."""
    if manifest.get('purpose') != PURPOSE or not manifest.get('saves_model'):
        raise Amazon4UError('not a KG + GNN v3 fixes bundle')
    spec = manifest['spec']
    if spec != run_spec(manifest['run'], manifest['dataset_manifest_sha256']):
        raise Amazon4UError('bundle spec is not the planned run')
    if manifest['timeout_seconds'] != BOOKINGS[spec['graph']] \
            or manifest['max_total_gpu_seconds'] != CAP_GPU_SECONDS:
        raise Amazon4UError('bundle booking or cap is not the planned one')
    if manifest['extra_dataset_refs'] != ([GRAPH_DATASET] if spec['graph'] == 'kg_v3' else []):
        raise Amazon4UError('bundle graph dataset is not the planned one')
    if type(approval) is not dict or set(approval) != APPROVAL_KEYS \
            or approval['schema_version'] != SCHEMA_APPROVAL or approval['approved_by'] != 'user':
        raise Amazon4UError('approval must be a user KG + GNN v3 fixes approval')
    if approval['batch'] != BATCH:
        raise Amazon4UError(f'run {manifest["run"]} is not in approved batch {approval["batch"]}')
    for key, want in (('plan_sha256', manifest['plan_sha256']),
                      ('source_bundle_sha256', manifest['source_bundle_sha256']),
                      ('dataset_ref', manifest['dataset_ref']),
                      ('dataset_manifest_sha256', manifest['dataset_manifest_sha256']),
                      ('graph_dataset_ref', GRAPH_DATASET),
                      ('graph_manifest_sha256', v3.GRAPH_MANIFEST_SHA256),
                      ('cap_gpu_seconds', CAP_GPU_SECONDS)):
        if approval[key] != want:
            raise Amazon4UError(f'approval {key} does not match this bundle; launch refused')
    if type(approval['statement']) is not str or not approval['statement'].strip():
        raise Amazon4UError('approval must quote the user statement')


def launch(bundle_dir, approval_path, transport, datasets, *, reports=REPORTS, **kw):
    return profile_launch(bundle_dir, approval_path, transport, datasets, reports=reports, collect=gc.collect,
                          approve=approve, ledger=training_ledger, queue_limit=QUEUE_LIMIT_SECONDS, **kw)


def recover(bundle_dir, approval_path, transport, *, reports=REPORTS, **kw):
    """Collect a run given up in Kaggle's queue that started later, without a new push."""
    return profile_recover(bundle_dir, approval_path, transport, reports=reports, collect=gc.collect,
                           approve=approve, **kw)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='amazon4u_kg_gnn_v3_fixes')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('plan').add_argument('--manifest-sha256', required=True)
    b = sub.add_parser('bundle')
    b.add_argument('--run', type=int, required=True)
    for name in ('--dataset-ref', '--manifest-sha256', '--graph', '--out'):
        b.add_argument(name, required=True)
    for command in ('launch', 'recover'):
        lp = sub.add_parser(command)
        for name in ('--bundle', '--approval', '--kaggle'):
            lp.add_argument(name, required=True)
        lp.add_argument('--reports', default=str(REPORTS))
    args = parser.parse_args(argv)
    if args.command == 'plan':
        print(json.dumps({'plan': plan(args.manifest_sha256), 'plan_sha256': plan_sha256(args.manifest_sha256)},
                         indent=2))
        return 0
    if args.command == 'bundle':
        manifest = build_bundle(args.run, args.dataset_ref, args.manifest_sha256, args.graph, args.out)
        print(json.dumps({'run': manifest['run'], 'kernel_ref': manifest['kernel_ref'], 'spec': manifest['spec'],
                          'timeout_seconds': manifest['timeout_seconds'],
                          'source_bundle_sha256': manifest['source_bundle_sha256'],
                          'plan_sha256': manifest['plan_sha256']}, indent=2))
        return 0
    from multiautoresearch.adapters.amazon4u_kaggle import KaggleCliTransport
    if args.command == 'recover':
        record = recover(args.bundle, args.approval, KaggleCliTransport(args.kaggle), reports=Path(args.reports))
    else:
        record = launch(args.bundle, args.approval, KaggleCliTransport(args.kaggle), KaggleDatasetCli(args.kaggle),
                        reports=Path(args.reports))
    print(json.dumps({'run': record['run'], 'result_status': record['result_status']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
