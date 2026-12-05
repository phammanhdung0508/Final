"""KG + GNN hill-climb on Kaggle: screening designs and their spares (docs/kg-gnn-v3-hillclimb.md).

Development of a candidate design, not a model of record. Every run is the step 4 recipe
(all ratings, learning rate 0.0005, seed 42) with one hill-climb design, each built on
`no_matrices`. Round 1, batch 1 (`graph_variants.HILLCLIMB_DESIGNS`, all on `kg_v3`):

- run 1, `no_product_ids`: product ID vectors fixed at zero and not trained;
- run 2, `product_id_dropout`: each product's ID vector zeroed with probability 0.5 per
  training batch, kept whole for scoring;
- run 3, `three_layers`: a third propagation layer;
- runs 4, 5 and 6 repeat runs 1, 2 and 3. They launch only if that run stays stuck in
  Kaggle's queue (docs/kaggle-stuck-queue.md).

Round 2, batch 2 (`graph_variants.ROUND2_DESIGNS`), scores each candidate against each of the
shopper's training products instead of one user vector:

- runs 7 and 8, `item_attention` on `kg_v3` and on `no_metadata`;
- runs 9 and 10, `item_softmax` on `kg_v3` and on `no_metadata`;
- runs 11 to 14 repeat runs 7 to 10, as spares.

Round 3, batch 3 (`graph_variants.ROUND3_DESIGNS`), keeps the buyers' message at full weight
and adds the facts as one averaged group:

- runs 15 and 16, `buyers_full_weight` on `kg_v3` at seeds 42 and 2026;
- runs 17 and 18 repeat runs 15 and 16, as spares.

On `no_metadata` the design equals `no_matrices` exactly (no fact relations), so its no-facts
twins are step 4's no-metadata runs at the same seeds (tests/test_round3_buyers_weight.py).

Round 4, batch 4, changes the training loss for KG + GNN and LightGCN alike
(`vectorized_models.LOSSES`): each positive is ranked against every uniform negative in its
batch, by dot product (`softmax_dot`, temperature 1) or by cosine (`softmax_cos`, 0.1).
LightGCN (`graph_check_run.LIGHTGCN_DESIGN`) keeps its own recipe: batch 2048, learning rate
0.001, purchases only.

- runs 19 and 20, `buyers_full_weight` on `kg_v3`, `softmax_dot` and `softmax_cos`, seed 42;
- runs 21 and 22, LightGCN, `softmax_dot` and `softmax_cos`, seed 42;
- runs 23 to 26 repeat runs 19 to 22, as spares.

Round 4 confirmation, batch 5, `softmax_dot` only (run 20's cosine scored 0.0156): KG + GNN
`buyers_full_weight` on `kg_v3` at seeds 2026 and 3407 (runs 27, 28), LightGCN at seeds 2026
and 3407 (runs 29, 30), and the no-facts twin on `no_metadata` at seeds 42, 2026 and 3407
(runs 31 to 33). Ordered so the larger `kg_v3` bookings come first under the one cap. Runs
34 to 40 repeat runs 27 to 33, as spares.

Batch 6 repeats the no-facts twin under a raised cap. Runs 31 to 33 were refused at 13:44:55
on 2026-12-01: the ledger held 35,750 s, and one 7,470 s booking would pass 43,200 s by 20 s.
The user raised the cap to 51,000 s ("yes, i still have plenty quota. so you can run three
no-facts tests"). Runs 41 to 43 are runs 31 to 33. Runs 44 to 46 are their spares. Runs
31 to 33 stay in batch 5, refused and never run.

Round 5, batch 7 (`graph_variants.ROUND5_DESIGNS`), scales each product's fact messages by
k / (k + buyers) with k = 50, because facts helped validation targets with few buyers and hurt
those with 100 or more. Run 47 is `fact_shrinkage` on `kg_v3`, `softmax_dot`, seed 42; run 48
is its spare. It fits the 51,000 s cap; no-facts it equals `buyers_full_weight`, so runs 41 to
43 remain its no-facts twin.

Round 6, batch 8, tunes the dot-product softmax temperature for KG + GNN and LightGCN alike:
`buyers_full_weight` on `kg_v3` at temperatures 0.5 and 0.2 (runs 49, 50) and LightGCN at the
same two (runs 51, 52), seed 42. Runs 53 to 56 are their spares. The user raised the cap to
66,000 s on 2026-12-01 ("ok, raising the cap to 66,000"). Fact dropout
(`graph_variants.ROUND6_DESIGNS`) is planned once the winning temperature is known.

Batch 8 found temperature 1 best for both models, so batch 9 runs `fact_dropout` (30% of fact
links hidden per training step) on `kg_v3` with `softmax_dot`, seed 42: run 57, spare 58,
under the same 66,000 s cap.

Run 57 scored 0.0349 against run 19's 0.0346 (paired difference +0.0003, 95% interval -0.0002
to +0.0007), so batch 10 confirms it at seeds 2026 and 3407 (runs 59, 60; spares 61, 62).
On a graph without facts `fact_dropout` equals `buyers_full_weight` exactly, so runs 41 to 43
stay its no-facts twin, and LightGCN at temperature 1 (runs 21, 29, 30) stays its baseline.

Batch 11 (round 7, `graph_variants.ROUND7_DESIGNS`, docs/kg-gnn-v3-redesign.md idea A) tries
restart propagation on `kg_v3` with `softmax_dot`, seed 42: without self-links (run 63) and
with them (run 64); runs 65 and 66 are their spares, and runs 67 and 68 second spares, added
after runs 63 and 65 failed before training. Kaggle's quota is used up, so batch 11
runs on Vast.ai (`amazon4u_vast`), whose spending is a dollar ledger; the bundle still
carries the hill-climb's 66,000 s cap field, which the Vast launcher does not use.

Batch 12 (round 8, `graph_variants.ROUND8_DESIGNS`, idea A2) tries parameter-free link
attention on `buyers_full_weight`, `kg_v3`, `softmax_dot`, seed 42: run 69, spares 70 and 71.
It runs on Vast.ai under the user's unattended go-ahead of 2026-12-03.
Batch 13 (round 9, `graph_variants.ROUND9_DESIGNS`, idea B) adds direct user-to-fact
messages on `buyers_full_weight`, seed 42: run 72, spares 73 and 74, under the same go-ahead.
Batch 14 (round 10, `graph_variants.ROUND10_DESIGNS`, idea C's borrowed part) caps each
node at 20 sampled neighbours per link type in training: run 75, spares 76 and 77.
Batch 15 (round 11, `graph_variants.ROUND11_DESIGNS`) combines ideas A2, B and C at the
user's request ("new idea combine all of it", 2026-12-03): run 78, spares 79 and 80.

`RUNS` holds one row per run, and each batch has its own plan: `plan(manifest, batch)` lists
only that batch's runs, so batch 1's plan digest is the one its approval holds. The kernel,
graph dataset, graph check, per-graph bookings and queue limit are step 4's
(`amazon4u_kg_gnn_v3`). Each batch has one user approval, bound to its plan digest, the source
bundle digest, both datasets, the graph manifest and the cap. Both batches share the one
43,200 GPU-second cap through the one ledger, `data/reports/kg-gnn-v3-hillclimb-v1/runs/`.
This module loads no retired v2 script (tests/test_amazon4u_kg_gnn_v3_hillclimb.py).

Usage:
  python -m multiautoresearch.adapters.amazon4u_kg_gnn_v3_hillclimb plan --batch 3 --manifest-sha256 <sha>
  python -m multiautoresearch.adapters.amazon4u_kg_gnn_v3_hillclimb bundle --run 1 \\
      --dataset-ref <owner/slug> --manifest-sha256 <sha> --graph <dir> --out <fresh dir>
  python -m multiautoresearch.adapters.amazon4u_kg_gnn_v3_hillclimb launch --bundle <dir> \\
      --approval <file> --kaggle <kaggle executable>
  python -m multiautoresearch.adapters.amazon4u_kg_gnn_v3_hillclimb recover --bundle <dir> \\
      --approval <file> --kaggle <kaggle executable>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple, Optional

from multiautoresearch.adapters import amazon4u_graph_check as gc
from multiautoresearch.adapters import amazon4u_kg_gnn_v3 as v3
from multiautoresearch.adapters.amazon4u import Amazon4UError
from multiautoresearch.adapters.amazon4u_gpu import _canonical, _sha256
from multiautoresearch.adapters.amazon4u_kg_gnn_v3 import BOOKINGS, GRAPH_DATASET, KERNEL, QUEUE_LIMIT_SECONDS, \
    check_graph
from multiautoresearch.adapters.amazon4u_profile import KaggleDatasetCli, launch as profile_launch, \
    recover as profile_recover
from multiautoresearch.adapters.amazon4u_training import training_ledger
from scripts.checkpoint_real_data import HETERO, LIGHTGCN
from scripts.graph_check_run import LIGHTGCN_DESIGN
from scripts.graph_variants import HILLCLIMB_DESIGNS, ROUND2_DESIGNS, ROUND3_DESIGNS, ROUND5_DESIGNS, ROUND6_DESIGNS, \
    ROUND7_DESIGNS, ROUND8_DESIGNS, ROUND9_DESIGNS, ROUND10_DESIGNS, ROUND11_DESIGNS
from scripts.training_run import BATCH_SIZE

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / 'data/reports/kg-gnn-v3-hillclimb-v1/runs'
PURPOSE = 'kg_gnn_v3_hillclimb_v1'
SCHEMA_PLAN = 'amazon4u-kg-gnn-v3-hillclimb-plan-v1'
SCHEMA_APPROVAL = 'amazon4u-kg-gnn-v3-hillclimb-approval-v1'
DOCUMENTATION = 'docs/kg-gnn-v3-hillclimb.md'
SLUG_PREFIX = 'amazon4u-kg-gnn-v3-hc-run'
CONDITION = 'all_ratings'
# Each method's tuned rate: KG + GNN step 4 and LightGCN's reused v2.2.0 runs.
LEARNING_RATES = {HETERO: 0.0005, LIGHTGCN: 0.001}


class Run(NamedTuple):
    graph: str
    design: str
    seed: int
    batch: int
    repeats: Optional[int] = None
    loss: str = 'bpr'


RUNS = {1: Run('kg_v3', 'no_product_ids', 42, 1), 2: Run('kg_v3', 'product_id_dropout', 42, 1),
        3: Run('kg_v3', 'three_layers', 42, 1),
        4: Run('kg_v3', 'no_product_ids', 42, 1, repeats=1), 5: Run('kg_v3', 'product_id_dropout', 42, 1, repeats=2),
        6: Run('kg_v3', 'three_layers', 42, 1, repeats=3),
        7: Run('kg_v3', 'item_attention', 42, 2), 8: Run('no_metadata', 'item_attention', 42, 2),
        9: Run('kg_v3', 'item_softmax', 42, 2), 10: Run('no_metadata', 'item_softmax', 42, 2),
        11: Run('kg_v3', 'item_attention', 42, 2, repeats=7),
        12: Run('no_metadata', 'item_attention', 42, 2, repeats=8),
        13: Run('kg_v3', 'item_softmax', 42, 2, repeats=9),
        14: Run('no_metadata', 'item_softmax', 42, 2, repeats=10),
        15: Run('kg_v3', 'buyers_full_weight', 42, 3), 16: Run('kg_v3', 'buyers_full_weight', 2026, 3),
        17: Run('kg_v3', 'buyers_full_weight', 42, 3, repeats=15),
        18: Run('kg_v3', 'buyers_full_weight', 2026, 3, repeats=16),
        19: Run('kg_v3', 'buyers_full_weight', 42, 4, loss='softmax_dot'),
        20: Run('kg_v3', 'buyers_full_weight', 42, 4, loss='softmax_cos'),
        21: Run('no_metadata', LIGHTGCN_DESIGN, 42, 4, loss='softmax_dot'),
        22: Run('no_metadata', LIGHTGCN_DESIGN, 42, 4, loss='softmax_cos')}
RUNS.update({r + 4: RUNS[r]._replace(repeats=r) for r in range(19, 23)})
RUNS.update({27: Run('kg_v3', 'buyers_full_weight', 2026, 5, loss='softmax_dot'),
             28: Run('kg_v3', 'buyers_full_weight', 3407, 5, loss='softmax_dot'),
             29: Run('no_metadata', LIGHTGCN_DESIGN, 2026, 5, loss='softmax_dot'),
             30: Run('no_metadata', LIGHTGCN_DESIGN, 3407, 5, loss='softmax_dot'),
             31: Run('no_metadata', 'buyers_full_weight', 42, 5, loss='softmax_dot'),
             32: Run('no_metadata', 'buyers_full_weight', 2026, 5, loss='softmax_dot'),
             33: Run('no_metadata', 'buyers_full_weight', 3407, 5, loss='softmax_dot')})
RUNS.update({r + 7: RUNS[r]._replace(repeats=r) for r in range(27, 34)})
RUNS.update({r + 10: RUNS[r]._replace(batch=6) for r in range(31, 34)})
RUNS.update({r + 3: RUNS[r]._replace(repeats=r) for r in range(41, 44)})
RUNS.update({47: Run('kg_v3', 'fact_shrinkage', 42, 7, loss='softmax_dot'),
             48: Run('kg_v3', 'fact_shrinkage', 42, 7, repeats=47, loss='softmax_dot')})
RUNS.update({49: Run('kg_v3', 'buyers_full_weight', 42, 8, loss='softmax_dot_t0.5'),
             50: Run('kg_v3', 'buyers_full_weight', 42, 8, loss='softmax_dot_t0.2'),
             51: Run('no_metadata', LIGHTGCN_DESIGN, 42, 8, loss='softmax_dot_t0.5'),
             52: Run('no_metadata', LIGHTGCN_DESIGN, 42, 8, loss='softmax_dot_t0.2')})
RUNS.update({r + 4: RUNS[r]._replace(repeats=r) for r in range(49, 53)})
RUNS.update({57: Run('kg_v3', 'fact_dropout', 42, 9, loss='softmax_dot'),
             58: Run('kg_v3', 'fact_dropout', 42, 9, repeats=57, loss='softmax_dot')})
RUNS.update({59: Run('kg_v3', 'fact_dropout', 2026, 10, loss='softmax_dot'),
             60: Run('kg_v3', 'fact_dropout', 3407, 10, loss='softmax_dot')})
RUNS.update({r + 2: RUNS[r]._replace(repeats=r) for r in (59, 60)})
RUNS.update({63: Run('kg_v3', 'restart', 42, 11, loss='softmax_dot'),
             64: Run('kg_v3', 'restart_self_links', 42, 11, loss='softmax_dot')})
RUNS.update({r + 2: RUNS[r]._replace(repeats=r) for r in (63, 64)})
# Second spares: runs 63 and 65 both failed before training on Vast.ai (docs/kg-gnn-v3-redesign.md).
RUNS.update({r + 4: RUNS[r]._replace(repeats=r) for r in (63, 64)})
# Batch 12 (idea A2): run 69, spares 70 and 71.
RUNS.update({69: Run('kg_v3', 'link_attention', 42, 12, loss='softmax_dot')})
RUNS.update({r: RUNS[69]._replace(repeats=69) for r in (70, 71)})
# Batch 13 (idea B): run 72, spares 73 and 74.
RUNS.update({72: Run('kg_v3', 'user_facts', 42, 13, loss='softmax_dot')})
RUNS.update({r: RUNS[72]._replace(repeats=72) for r in (73, 74)})
# Batch 14 (idea C): run 75, spares 76 and 77.
RUNS.update({75: Run('kg_v3', 'neighbour_cap', 42, 14, loss='softmax_dot')})
RUNS.update({r: RUNS[75]._replace(repeats=75) for r in (76, 77)})
# Batch 15 (ideas A2, B and C combined, user request 2026-12-03): run 78, spares 79 and 80.
RUNS.update({78: Run('kg_v3', 'combined', 42, 15, loss='softmax_dot')})
RUNS.update({r: RUNS[78]._replace(repeats=78) for r in (79, 80)})
# One ledger for the whole hill-climb. Batch 6's cap was raised by the user (2026-12-01).
BATCHES = {1: 43200, 2: 43200, 3: 43200, 4: 43200, 5: 43200, 6: 51000, 7: 51000, 8: 66000, 9: 66000, 10: 66000, 11: 66000, 12: 66000, 13: 66000, 14: 66000, 15: 66000}
DESIGNS_OF_BATCH = {1: HILLCLIMB_DESIGNS, 2: ROUND2_DESIGNS, 3: ROUND3_DESIGNS,
                    4: {**ROUND3_DESIGNS, LIGHTGCN_DESIGN: None}, 5: {**ROUND3_DESIGNS, LIGHTGCN_DESIGN: None},
                    6: ROUND3_DESIGNS, 7: ROUND5_DESIGNS, 8: {**ROUND3_DESIGNS, LIGHTGCN_DESIGN: None}, 9: ROUND6_DESIGNS, 10: ROUND6_DESIGNS,
                    11: ROUND7_DESIGNS, 12: ROUND8_DESIGNS, 13: ROUND9_DESIGNS, 14: ROUND10_DESIGNS, 15: ROUND11_DESIGNS}
APPROVAL_KEYS = {'schema_version', 'batch', 'plan_sha256', 'source_bundle_sha256', 'dataset_ref',
                 'dataset_manifest_sha256', 'graph_dataset_ref', 'graph_manifest_sha256', 'cap_gpu_seconds',
                 'approved_by', 'approved_on', 'statement'}


def run_spec(run, manifest_sha256):
    """The runner's `spec` for planned run `run`; refuses any run outside the plan."""
    if run not in RUNS:
        raise Amazon4UError(f'run must be one of {sorted(RUNS)}')
    row = RUNS[run]
    if row.design not in DESIGNS_OF_BATCH[row.batch]:
        raise Amazon4UError(f'run {run} design {row.design!r} is not a batch {row.batch} hill-climb design')
    # Read at call time, as `check_graph` reads it, so both see the same pinned graph.
    method = LIGHTGCN if row.design == LIGHTGCN_DESIGN else HETERO
    return {'graph': row.graph, 'condition': CONDITION, 'learning_rate': LEARNING_RATES[method], 'seed': row.seed,
            'batch_size': BATCH_SIZE[method], 'dataset_manifest_sha256': manifest_sha256,
            'graph_facts_manifest_sha256': v3.GRAPH_MANIFEST_SHA256 if row.graph == 'kg_v3' else None,
            'design': row.design} | ({} if row.loss == 'bpr' else {'loss': row.loss})


def batch_runs(batch):
    if batch not in BATCHES:
        raise Amazon4UError(f'batch must be one of {sorted(BATCHES)}')
    return {r: row for r, row in RUNS.items() if row.batch == batch}


def plan(manifest_sha256, batch):
    runs = batch_runs(batch)
    return {'schema_version': SCHEMA_PLAN, 'documentation': DOCUMENTATION, 'category': 'Musical_Instruments',
            'split': 'validation',
            'runs': {str(r): run_spec(r, manifest_sha256) for r in runs},
            'spares': {str(r): row.repeats for r, row in runs.items() if row.repeats is not None},
            'batches': {str(batch): {'runs': sorted(runs), 'cap_gpu_seconds': BATCHES[batch]}},
            'dropped_v3_link_types': ['series', 'accessory'], 'saves_model': gc.MODEL_NAME,
            'graph_dataset_ref': GRAPH_DATASET, 'booking_seconds': BOOKINGS,
            'queue_limit_seconds': QUEUE_LIMIT_SECONDS}


def plan_sha256(manifest_sha256, batch):
    return _sha256(_canonical(plan(manifest_sha256, batch)))


def build_bundle(run, dataset_ref, manifest_sha256, graph_dir, out_dir, *, root=ROOT):
    gc._check_refs(dataset_ref, manifest_sha256)
    spec = run_spec(run, manifest_sha256)
    batch = RUNS[run].batch
    return gc.write_bundle(run, spec, dataset_ref, graph_dir, spec['graph_facts_manifest_sha256'], out_dir,
                           purpose=PURPOSE, slug_prefix=SLUG_PREFIX, kernel_template=KERNEL,
                           plan_sha256=plan_sha256(manifest_sha256, batch), max_runs=max(batch_runs(batch)),
                           cap_gpu_seconds=BATCHES[batch], saves_model=True,
                           booking=BOOKINGS[spec['graph']], root=root, facts_dataset=GRAPH_DATASET,
                           check_facts=lambda d, _sha: check_graph(d, manifest_sha256))


def approve(approval, manifest, manifest_sha):
    """The user's approval of the run's batch, bound to the plan, sources, data, graph and cap."""
    if manifest.get('purpose') != PURPOSE or not manifest.get('saves_model'):
        raise Amazon4UError('not a KG + GNN v3 hill-climb bundle')
    spec = manifest['spec']
    if spec != run_spec(manifest['run'], manifest['dataset_manifest_sha256']):
        raise Amazon4UError('bundle spec is not the planned run')
    batch = RUNS[manifest['run']].batch
    if manifest['timeout_seconds'] != BOOKINGS[spec['graph']] \
            or manifest['max_total_gpu_seconds'] != BATCHES[batch]:
        raise Amazon4UError('bundle booking or cap is not the planned one')
    if manifest['extra_dataset_refs'] != ([GRAPH_DATASET] if spec['graph'] == 'kg_v3' else []):
        raise Amazon4UError('bundle graph dataset is not the planned one')
    if type(approval) is not dict or set(approval) != APPROVAL_KEYS \
            or approval['schema_version'] != SCHEMA_APPROVAL or approval['approved_by'] != 'user':
        raise Amazon4UError('approval must be a user KG + GNN v3 hill-climb approval')
    if approval['batch'] != batch:
        raise Amazon4UError(f'run {manifest["run"]} is not in approved batch {approval["batch"]}')
    for key, want in (('plan_sha256', manifest['plan_sha256']),
                      ('source_bundle_sha256', manifest['source_bundle_sha256']),
                      ('dataset_ref', manifest['dataset_ref']),
                      ('dataset_manifest_sha256', manifest['dataset_manifest_sha256']),
                      ('graph_dataset_ref', GRAPH_DATASET),
                      ('graph_manifest_sha256', v3.GRAPH_MANIFEST_SHA256),
                      ('cap_gpu_seconds', BATCHES[batch])):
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
    parser = argparse.ArgumentParser(prog='amazon4u_kg_gnn_v3_hillclimb')
    sub = parser.add_subparsers(dest='command', required=True)
    pp = sub.add_parser('plan')
    pp.add_argument('--manifest-sha256', required=True)
    pp.add_argument('--batch', type=int, required=True, choices=sorted(BATCHES))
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
        print(json.dumps({'plan': plan(args.manifest_sha256, args.batch),
                          'plan_sha256': plan_sha256(args.manifest_sha256, args.batch)}, indent=2))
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
