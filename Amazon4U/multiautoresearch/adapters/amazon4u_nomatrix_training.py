"""No-matrices KG + GNN training on Kaggle (configs/nomatrix-training-amendment.json).

The labelled variant "KG + GNN (no matrices)" is trained on the extended graph and on the
no-facts graph under the research training rule (`amazon4u_research_training`): the same
20 run numbers, 12 tuning runs and 8 final runs unlocked by their group's collected tuning
runs. Every spec adds `design: no_matrices`; everything else, including the saved model
and its collection checks, is the research training campaign's.

What differs:

- **Batches.** Batch 1 is the 12 tuning runs. Batch 2 is the 8 final runs, approved
  separately; `approve` refuses a run under another batch's approval.
- **Bookings per graph.** Extended-graph runs book 10,800 s so a 100-epoch run fits;
  no-facts runs keep 7,470 s.
- **Ledger** in `data/reports/nomatrix-training-v1/runs/`, counted per batch: batch 1
  capped at 64,800 s, batch 2 at 36,000 s (the user's remaining weekly Kaggle quota).

Usage:
  python -m multiautoresearch.adapters.amazon4u_nomatrix_training plan --manifest-sha256 <sha> \\
      --facts-sha256 <sha>
  python -m multiautoresearch.adapters.amazon4u_nomatrix_training bundle --run 1 \\
      --dataset-ref <owner/slug> --manifest-sha256 <sha> --facts <dir> --facts-sha256 <sha> --out <fresh dir>
  python -m multiautoresearch.adapters.amazon4u_nomatrix_training launch --bundle <dir> \\
      --approval <file> --kaggle <kaggle executable>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_research_training as rt
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_gpu import _canonical, _sha256
from multiautoresearch.adapters.amazon4u_profile import KaggleDatasetCli, launch as profile_launch
from multiautoresearch.adapters.amazon4u_training import training_ledger

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'data/reports/nomatrix-training-v1/runs'
PURPOSE = 'nomatrix_training_v1'
SCHEMA_PLAN = 'amazon4u-nomatrix-training-plan-v1'
SCHEMA_APPROVAL = 'amazon4u-nomatrix-training-approval-v1'
DESIGN = 'no_matrices'
BOOKINGS = {'no_metadata': gc.BOOKING, 'kg_v2_c': 10800}
BATCHES = {1: (sorted(rt.TUNING), 64800), 2: (sorted(rt.FINAL), 36000)}
APPROVAL_KEYS = rt.APPROVAL_KEYS | {'batch'}


def run_spec(run, manifest_sha256, facts_sha256, reports=REPORTS):
    return rt.run_spec(run, manifest_sha256, facts_sha256, reports) | {'design': DESIGN}


def batch_of(run):
    return next((b for b, (runs, _) in BATCHES.items() if run in runs), None)


def plan(manifest_sha256, facts_sha256):
    return {'schema_version': SCHEMA_PLAN, 'amendment': 'configs/nomatrix-training-amendment.json',
            'category': 'Musical_Instruments', 'split': 'validation', 'design': DESIGN,
            'tuning_runs': {str(r): run_spec(r, manifest_sha256, facts_sha256) for r in rt.TUNING},
            'final_runs': {str(r): {'graph': g, 'condition': c, 'seed': seed} for r, (g, c, seed) in rt.FINAL.items()},
            'final_rule': rt.plan(manifest_sha256, facts_sha256)['final_rule'],
            'batches': {str(b): {'runs': runs, 'cap_gpu_seconds': cap} for b, (runs, cap) in BATCHES.items()},
            'saves_model': gc.MODEL_NAME, 'graph_facts_dataset_ref': gc.FACTS_DATASET, 'booking_seconds': BOOKINGS}


def plan_sha256(manifest_sha256, facts_sha256):
    return _sha256(_canonical(plan(manifest_sha256, facts_sha256)))


def build_bundle(run, dataset_ref, manifest_sha256, facts_dir, facts_sha256, out_dir, *, root=ROOT, reports=REPORTS):
    gc._check_refs(dataset_ref, manifest_sha256, facts_sha256)
    batch = batch_of(run)
    if batch is None:
        raise Amazon4UError(f'run {run} is in no approved batch')
    spec = run_spec(run, manifest_sha256, facts_sha256, reports)
    return gc.write_bundle(run, spec, dataset_ref, facts_dir, facts_sha256, out_dir, purpose=PURPOSE,
                           slug_prefix='amazon4u-nomatrix-train-run', kernel_template=rt.KERNEL,
                           plan_sha256=plan_sha256(manifest_sha256, facts_sha256),
                           max_runs=len(rt.TUNING) + len(rt.FINAL), cap_gpu_seconds=BATCHES[batch][1],
                           saves_model=True, booking=BOOKINGS[spec['graph']], root=root)


def approver(reports):
    """The user's approval of one batch, bound to the plan, sources, data, facts and cap."""
    def approve(approval, manifest, manifest_sha):
        if manifest.get('purpose') != PURPOSE or not manifest.get('saves_model'):
            raise Amazon4UError('not a no-matrices training bundle')
        spec = manifest['spec']
        if spec != run_spec(manifest['run'], manifest['dataset_manifest_sha256'],
                            manifest['graph_facts_manifest_sha256'], reports):
            raise Amazon4UError('bundle spec is not the planned run')
        if manifest['timeout_seconds'] != BOOKINGS[spec['graph']]:
            raise Amazon4UError('bundle booking is not the planned one')
        if manifest['extra_dataset_refs'] != ([gc.FACTS_DATASET] if spec['graph'] == 'kg_v2_c' else []):
            raise Amazon4UError('bundle graph facts dataset is not the planned one')
        if type(approval) is not dict or set(approval) != APPROVAL_KEYS \
                or approval['schema_version'] != SCHEMA_APPROVAL or approval['approved_by'] != 'user':
            raise Amazon4UError('approval must be a user no-matrices training approval')
        batch = batch_of(manifest['run'])
        if approval['batch'] != batch:
            raise Amazon4UError(f'run {manifest["run"]} is not in approved batch {approval["batch"]}')
        for key, want in (('plan_sha256', manifest['plan_sha256']),
                          ('source_bundle_sha256', manifest['source_bundle_sha256']),
                          ('dataset_ref', manifest['dataset_ref']),
                          ('dataset_manifest_sha256', manifest['dataset_manifest_sha256']),
                          ('graph_facts_dataset_ref', gc.FACTS_DATASET),
                          ('graph_facts_manifest_sha256', manifest['graph_facts_manifest_sha256']),
                          ('cap_gpu_seconds', BATCHES[batch][1])):
            if approval[key] != want:
                raise Amazon4UError(f'approval {key} does not match this bundle; launch refused')
        if type(approval['statement']) is not str or not approval['statement'].strip():
            raise Amazon4UError('approval must quote the user statement')
    return approve


def batch_ledger(batch):
    """`training_ledger` over one batch's runs only, so each batch is held to its own cap."""
    runs = set(BATCHES[batch][0])

    def ledger(reports):
        with tempfile.TemporaryDirectory() as tmp:
            for path in Path(reports).glob('run-*.reserved.json'):
                run = int(path.name.split('.')[0].split('-')[1])
                if run in runs:
                    shutil.copyfile(path, Path(tmp) / path.name)
                    if (Path(reports) / f'run-{run}' / 'record.json').is_file():
                        (Path(tmp) / f'run-{run}').mkdir()
                        shutil.copyfile(Path(reports) / f'run-{run}' / 'record.json', Path(tmp) / f'run-{run}' / 'record.json')
            return training_ledger(tmp)
    return ledger


def launch(bundle_dir, approval_path, transport, datasets, *, reports=REPORTS, **kw):
    batch = batch_of(json.loads((Path(bundle_dir) / 'bundle.json').read_text())['run'])
    return profile_launch(bundle_dir, approval_path, transport, datasets, reports=reports, collect=gc.collect,
                          approve=approver(reports), ledger=batch_ledger(batch), **kw)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='amazon4u_nomatrix_training')
    sub = parser.add_subparsers(dest='command', required=True)
    pl = sub.add_parser('plan')
    for name in ('--manifest-sha256', '--facts-sha256'):
        pl.add_argument(name, required=True)
    b = sub.add_parser('bundle')
    b.add_argument('--run', type=int, required=True)
    for name in ('--dataset-ref', '--manifest-sha256', '--facts', '--facts-sha256', '--out'):
        b.add_argument(name, required=True)
    b.add_argument('--reports', default=str(REPORTS))
    lp = sub.add_parser('launch')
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
    record = launch(args.bundle, args.approval, KaggleCliTransport(args.kaggle), KaggleDatasetCli(args.kaggle),
                    reports=Path(args.reports))
    print(json.dumps({'run': record['run'], 'result_status': record['result_status']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
