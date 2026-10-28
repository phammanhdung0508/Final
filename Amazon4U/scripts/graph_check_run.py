"""One KG + GNN validation run on a graph variant (docs/kg-gnn-graph-check-plan.md).

Same recipe as the training-mi-v1 KG + GNN runs, except the graph: `SchemaHeteroGNN` on
`kg_v2_c` or `no_metadata`, trained by the accepted `VectorTrainer` with batch size 1024,
validation every epoch, patience 10 and at most 100 epochs. The shuffle and negative
streams are the campaign's (`checkpoint_real_data` fixture runtime, seeded with `seed`),
so with the same seed they draw what the KG-v1 run drew.

There is no checkpoint or resume. A run either completes inside `runner_seconds` or is
recorded as `runner_timeout`. The result keeps per-user validation NDCG@10 of the
selected epoch for the paired bootstrap. The test split is never read.

Usage: python -m scripts.graph_check_run --device cuda --accelerator NvidiaTeslaT4 \\
    --data <dataset dir> --manifest-sha256 <sha> --graph kg_v2_c --condition all_ratings \\
    --learning-rate 0.001 --seed 42 --out <new result file> \\
    [--facts <graph facts dir> --facts-sha256 <sha>]
"""

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from scripts import graph_facts
from scripts.checkpoint_real_data import HETERO, _fixture, _settings
from scripts.graph_variants import KG_V1, KG_V2_C, NO_METADATA, SCHEMAS, SchemaHeteroGNN, build_variant_graph
from scripts.kg_v2_validation import per_user_ndcg
from scripts.profiling_data import ProfilingData
from scripts.training_harness import PrivateRNG
from scripts.training_run import BATCH_SIZE
from scripts.vector_trainer import VectorTrainer

SCHEMA = 'amazon4u-graph-check-run-v1'
GRAPHS = ('kg_v2_c', 'no_metadata')


def campaign_rng(seed, device, learning_rate):
    """The KG + GNN campaign's private shuffle and negative streams for `seed`."""
    expectations = _fixture(HETERO)
    settings = _settings(expectations, seed=seed, batch_size=BATCH_SIZE[HETERO], device=device,
                         learning_rate=learning_rate)
    return PrivateRNG(SimpleNamespace(resolved_settings=settings), expectations['expected_runtime'])


def variant_graph(data, graph, condition, facts_dir=None, facts_sha256=None):
    context = data.context(condition)
    schema = SCHEMAS[graph]
    if schema is KG_V2_C:
        brands, attributes, roles = graph_facts.load(facts_dir, facts_sha256)
        return build_variant_graph(KG_V2_C, context, data.product_categories, kg_v2_brands=brands,
                                   attributes=attributes, roles=roles)
    if facts_dir is not None:
        raise ValueError(f'{graph} takes no graph facts')
    if schema is NO_METADATA:
        return build_variant_graph(NO_METADATA, context)
    return build_variant_graph(KG_V1, context, data.product_categories, data.product_brands)


def run(data_dir, manifest_sha256, device, *, graph, condition, learning_rate, seed, facts_dir=None,
        facts_sha256=None, determinism=None, fingerprint=None, runner_seconds=6600.0,
        clock=time.monotonic, stream=sys.stdout, allow_kg_v1=False):
    if graph not in GRAPHS and not (allow_kg_v1 and graph == 'kg_v1'):
        raise ValueError(f'graph must be one of {GRAPHS}')
    start = clock()
    data = ProfilingData(data_dir, manifest_sha256)
    vg = variant_graph(data, graph, condition, facts_dir, facts_sha256)
    trainer = VectorTrainer(SchemaHeteroGNN(vg, seed, device), data.validation_targets(),
                            rng=campaign_rng(seed, device, learning_rate), batch_size=BATCH_SIZE[HETERO],
                            validation_frequency=1, fingerprint=fingerprint, determinism=determinism,
                            learning_rate=learning_rate)
    spec = {'graph': graph, 'condition': condition, 'learning_rate': learning_rate, 'seed': seed,
            'batch_size': BATCH_SIZE[HETERO], 'dataset_manifest_sha256': manifest_sha256,
            'graph_facts_manifest_sha256': facts_sha256}
    graph_counts = {'nodes': {t: len(v) for t, v in vg.node_ids.items()},
                    'edges': {r: len(e) for r, e in vg.edges.items()}}
    del data, vg
    epochs, selected = [], None
    status = 'run_complete'
    while trainer.selection.state['status'] != 'stopped':
        if clock() - start > runner_seconds:
            status = 'runner_timeout'
            break
        t0 = clock()
        log = trainer.train_epoch()
        report = trainer.validation_report
        record = {'epoch': log['epoch'], 'seconds': clock() - t0, 'empty_pool_skips': log['empty_pool_skips'],
                  'mean_total_loss': sum(s['total_loss'] for s in log['losses']) / len(log['losses']),
                  'overall_metrics': report['overall_metrics']}
        epochs.append(record)
        if trainer.best_model is not None and trainer.best_model['epoch'] == log['epoch']:
            selected = {'epoch': log['epoch'], 'overall_metrics': report['overall_metrics'],
                        'ndcg': per_user_ndcg(report)}
        print(json.dumps({k: record[k] for k in ('epoch', 'seconds', 'mean_total_loss')}
                         | {'NDCG@10': record['overall_metrics']['NDCG@10']}), file=stream, flush=True)
    return {'schema_version': SCHEMA, 'plan': 'docs/kg-gnn-graph-check-plan.md', 'status': status,
            'spec': spec, 'environment': fingerprint, 'determinism': determinism, 'graph_counts': graph_counts,
            'split': 'validation', 'test_execution': 'not_run_test_split_not_loaded',
            'stop_reason': trainer.selection.state.get('stop_reason'), 'epochs_run': len(epochs),
            'epochs': epochs, 'elapsed_seconds': clock() - start,
            'selected_epoch': selected and selected['epoch'],
            'selected_validation': selected and selected['overall_metrics'],
            'ndcg': selected and selected['ndcg']}


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ('--device', '--accelerator', '--data', '--manifest-sha256', '--graph', '--condition', '--out'):
        ap.add_argument(name, required=True)
    ap.add_argument('--learning-rate', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--facts')
    ap.add_argument('--facts-sha256')
    ap.add_argument('--runner-seconds', type=float, default=6600.0)
    args = ap.parse_args(argv)
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f'{out} exists; overwrite refused')
    from scripts.gpu_runtime import configure_determinism, environment_fingerprint, pin_global_generators, \
        require_device
    device = require_device(args.device, args.accelerator)
    determinism = configure_determinism() if device.type == 'cuda' else None
    pin_global_generators()
    result = run(args.data, args.manifest_sha256, device, graph=args.graph, condition=args.condition,
                 learning_rate=args.learning_rate, seed=args.seed, facts_dir=args.facts,
                 facts_sha256=args.facts_sha256, determinism=determinism,
                 fingerprint=environment_fingerprint(device), runner_seconds=args.runner_seconds)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x') as f:
        json.dump(result, f)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'selected_epoch': result['selected_epoch'],
                      'NDCG@10': result['selected_validation'] and result['selected_validation']['NDCG@10']}))
    return 0 if result['status'] == 'run_complete' else 1


if __name__ == '__main__':
    sys.exit(main())
