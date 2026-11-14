"""One KG + GNN validation run on a graph variant (docs/kg-gnn-graph-check-plan.md).

Same recipe as the training-mi-v1 KG + GNN runs, except the graph: `SchemaHeteroGNN` on
`kg_v2_c` or `no_metadata`, trained by the accepted `VectorTrainer` with batch size 1024,
validation every epoch, patience 10 and at most 100 epochs. The shuffle and negative
streams are the campaign's (`checkpoint_real_data` fixture runtime, seeded with `seed`),
so with the same seed they draw what the KG-v1 run drew.

There is no checkpoint or resume. A run either completes inside `runner_seconds` or is
recorded as `runner_timeout`. The result keeps per-user validation NDCG@10 of the
selected epoch for the paired bootstrap. The test split is never read.

Research training runs (docs/research-training-plan.md) add `--stage` to the spec and
`--model-out`, which saves the selected epoch's parameters; the result records the file's
SHA-256 so collection and re-scoring can tie the model to the run.

Usage: python -m scripts.graph_check_run --device cuda --accelerator NvidiaTeslaT4 \\
    --data <dataset dir> --manifest-sha256 <sha> --graph kg_v2_c --condition all_ratings \\
    --learning-rate 0.001 --seed 42 --out <new result file> \\
    [--facts <graph facts dir> --facts-sha256 <sha>] [--stage tuning --model-out <new model file>]
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts import graph_facts
from scripts.checkpoint_real_data import HETERO, _fixture, _settings
from scripts.graph_variants import ALL_DESIGNS, KG_V1, KG_V2_C, NO_METADATA, SCHEMAS, SchemaHeteroGNN, \
    build_variant_graph
from scripts.kg_v2_validation import per_user_ndcg
from scripts.profiling_data import ProfilingData
from scripts.training_harness import PrivateRNG
from scripts.training_run import BATCH_SIZE
from scripts.vector_trainer import VectorTrainer
from scripts.vectorized_evaluation import evaluate_model

SCHEMA = 'amazon4u-graph-check-run-v1'
MODEL_NAME = 'best_model.pt'
GRAPHS = ('kg_v2_c', 'no_metadata')


def campaign_rng(seed, device, learning_rate):
    """The KG + GNN campaign's private shuffle and negative streams for `seed`."""
    expectations = _fixture(HETERO)
    settings = _settings(expectations, seed=seed, batch_size=BATCH_SIZE[HETERO], device=device,
                         learning_rate=learning_rate)
    return PrivateRNG(SimpleNamespace(resolved_settings=settings), expectations['expected_runtime'])


def variant_graph(data, graph, condition, facts_dir=None, facts_sha256=None, *, with_times=False):
    """`with_times` adds each training pair's timestamp, which only the time design reads."""
    context = data.context(condition)
    schema = SCHEMAS[graph]
    times = {(u, p): t for u, p, _, t in data.train} if with_times else None
    if schema is KG_V2_C:
        brands, attributes, roles = graph_facts.load(facts_dir, facts_sha256)
        return build_variant_graph(KG_V2_C, context, data.product_categories, kg_v2_brands=brands,
                                   attributes=attributes, roles=roles, purchase_times=times)
    if facts_dir is not None:
        raise ValueError(f'{graph} takes no graph facts')
    if schema is NO_METADATA:
        return build_variant_graph(NO_METADATA, context, purchase_times=times)
    return build_variant_graph(KG_V1, context, data.product_categories, data.product_brands, purchase_times=times)


def _plan_of(design):
    if design.attention:
        return 'docs/attention-variant-plan.md'
    if design.time_rate is not None:
        return 'docs/time-gnn-plan.md'
    return 'docs/kg-gnn-graph-check-plan.md'


def run(data_dir, manifest_sha256, device, *, graph, condition, learning_rate, seed, facts_dir=None,
        facts_sha256=None, determinism=None, fingerprint=None, runner_seconds=6600.0,
        clock=time.monotonic, stream=sys.stdout, allow_kg_v1=False, stage=None, model_out=None,
        design='frozen'):
    if graph not in GRAPHS and not (allow_kg_v1 and graph == 'kg_v1'):
        raise ValueError(f'graph must be one of {GRAPHS}')
    start = clock()
    data = ProfilingData(data_dir, manifest_sha256)
    vg = variant_graph(data, graph, condition, facts_dir, facts_sha256,
                       with_times=ALL_DESIGNS[design].time_rate is not None)
    trainer = VectorTrainer(SchemaHeteroGNN(vg, seed, device, ALL_DESIGNS[design]), data.validation_targets(),
                            rng=campaign_rng(seed, device, learning_rate), batch_size=BATCH_SIZE[HETERO],
                            validation_frequency=1, fingerprint=fingerprint, determinism=determinism,
                            learning_rate=learning_rate)
    spec = {'graph': graph, 'condition': condition, 'learning_rate': learning_rate, 'seed': seed,
            'batch_size': BATCH_SIZE[HETERO], 'dataset_manifest_sha256': manifest_sha256,
            'graph_facts_manifest_sha256': facts_sha256} | ({} if stage is None else {'stage': stage}) \
        | ({} if design == 'frozen' else {'design': design})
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
    model = None
    if model_out is not None and status == 'run_complete' and trainer.best_model is not None:
        model = save_model(trainer.best_model, model_out)
    attention = {}
    if ALL_DESIGNS[design].attention and trainer.best_model is not None:
        with torch.no_grad():
            for name, p in trainer.model.named_parameters():
                p.copy_(trainer.best_model['parameters'][name])
        attention = {'attention': {'epoch': trainer.best_model['epoch'],
                                   'weights': trainer.model.attention_summary()}}
    plan = _plan_of(ALL_DESIGNS[design])
    return {'schema_version': SCHEMA, 'plan': plan, 'status': status,
            'spec': spec, 'environment': fingerprint, 'determinism': determinism, 'graph_counts': graph_counts,
            'split': 'validation', 'test_execution': 'not_run_test_split_not_loaded',
            'stop_reason': trainer.selection.state.get('stop_reason'), 'epochs_run': len(epochs),
            'epochs': epochs, 'elapsed_seconds': clock() - start,
            'selected_epoch': selected and selected['epoch'],
            'selected_validation': selected and selected['overall_metrics'],
            'ndcg': selected and selected['ndcg']} | ({} if model_out is None else {'model': model}) | attention


def save_model(best, path):
    with open(path, 'xb') as f:
        torch.save({'epoch': best['epoch'], 'parameters': best['parameters']}, f)
    data = Path(path).read_bytes()
    return {'name': Path(path).name, 'epoch': best['epoch'], 'sha256': hashlib.sha256(data).hexdigest(),
            'size_bytes': len(data)}


def load_model(path, sha256):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f'{path} does not match its recorded SHA-256')
    with open(path, 'rb') as f:
        return torch.load(f, map_location='cpu', weights_only=True)


def rescore(data_dir, manifest_sha256, result, model_path, facts_dir=None):
    """Load a saved model on CPU and require it to reproduce the run's selected validation metrics."""
    spec = result['spec']
    if spec['dataset_manifest_sha256'] != manifest_sha256:
        raise ValueError('run was trained on a different dataset manifest')
    saved = load_model(model_path, result['model']['sha256'])
    if saved['epoch'] != result['selected_epoch']:
        raise ValueError(f'saved model epoch {saved["epoch"]} != selected epoch {result["selected_epoch"]}')
    data = ProfilingData(data_dir, manifest_sha256)
    design = ALL_DESIGNS[spec.get('design', 'frozen')]
    vg = variant_graph(data, spec['graph'], spec['condition'], facts_dir, spec['graph_facts_manifest_sha256'],
                       with_times=design.time_rate is not None)
    model = SchemaHeteroGNN(vg, spec['seed'], torch.device('cpu'), design)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(saved['parameters'][name])
    report = evaluate_model(model, data.validation_targets(), chunk_users=1024)
    if report['overall_metrics'] != result['selected_validation']:
        raise ValueError('re-scored metrics do not reproduce the recorded validation result')
    return report['overall_metrics']


def main(argv=None):
    ap = argparse.ArgumentParser()
    for name in ('--device', '--accelerator', '--data', '--manifest-sha256', '--graph', '--condition', '--out'):
        ap.add_argument(name, required=True)
    ap.add_argument('--learning-rate', type=float, required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--facts')
    ap.add_argument('--facts-sha256')
    ap.add_argument('--runner-seconds', type=float, default=6600.0)
    ap.add_argument('--stage', choices=('tuning', 'final', 'diagnostic'))
    ap.add_argument('--model-out')
    ap.add_argument('--design', choices=sorted(ALL_DESIGNS), default='frozen')
    args = ap.parse_args(argv)
    out = Path(args.out)
    for path in (out, args.model_out and Path(args.model_out)):
        if path and path.exists():
            raise SystemExit(f'{path} exists; overwrite refused')
    from scripts.gpu_runtime import configure_determinism, environment_fingerprint, pin_global_generators, \
        require_device
    device = require_device(args.device, args.accelerator)
    determinism = configure_determinism() if device.type == 'cuda' else None
    pin_global_generators()
    result = run(args.data, args.manifest_sha256, device, graph=args.graph, condition=args.condition,
                 learning_rate=args.learning_rate, seed=args.seed, facts_dir=args.facts,
                 facts_sha256=args.facts_sha256, determinism=determinism,
                 fingerprint=environment_fingerprint(device), runner_seconds=args.runner_seconds,
                 stage=args.stage, model_out=args.model_out, design=args.design)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x') as f:
        json.dump(result, f)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'selected_epoch': result['selected_epoch'],
                      'NDCG@10': result['selected_validation'] and result['selected_validation']['NDCG@10']}))
    return 0 if result['status'] == 'run_complete' else 1


if __name__ == '__main__':
    sys.exit(main())
