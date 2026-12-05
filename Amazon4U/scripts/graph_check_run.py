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

`--negatives popularity_0.75` (docs/kg-gnn-v3-negatives-plan.md) draws each negative in
proportion to `round(1000 * buyers ** 0.75)` and records it in the spec; the default,
`uniform`, is not recorded. `--fact-penalty` instead adds `FACT_PENALTY` times the mean
squared fact-row norm to each batch loss and records `fact_penalty` in the spec. Each fix
is tested on its own, so the two cannot be combined.

Usage: python -m scripts.graph_check_run --device cuda --accelerator NvidiaTeslaT4 \\
    --data <dataset dir> --manifest-sha256 <sha> --graph kg_v2_c --condition all_ratings \\
    --learning-rate 0.001 --seed 42 --out <new result file> \\
    [--facts <graph facts dir> --facts-sha256 <sha>] [--stage tuning --model-out <new model file>] \\
    [--negatives popularity_0.75 | --fact-penalty]
"""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from scripts import kg_v3_graph
from scripts.end_of_run_checks import end_of_run_checks
from scripts.epoch_diagnostics import EpochDiagnostics
from scripts.checkpoint_real_data import HETERO, LIGHTGCN, _fixture, _settings
from scripts.graph_variants import ALL_DESIGNS, HILLCLIMB_DESIGNS, KG_V1, KG_V2_C, KG_V3, NO_METADATA, ROUND2_DESIGNS, ROUND3_DESIGNS, \
    ROUND5_DESIGNS, ROUND6_DESIGNS, ROUND7_DESIGNS, ROUND8_DESIGNS, ROUND9_DESIGNS, ROUND10_DESIGNS, ROUND11_DESIGNS, \
    PARAMETER_NAMES, SCHEMAS, SchemaHeteroGNN, build_variant_graph
from scripts.profiling_data import ProfilingData
from scripts.training_harness import PrivateRNG
from scripts.training_run import BATCH_SIZE
from scripts.vector_trainer import VectorTrainer
from scripts.vectorized_evaluation import evaluate_model
from scripts.learned_models import LightGCNGraph
from scripts.vectorized_models import LOSSES, VectorLightGCN

SCHEMA = 'amazon4u-graph-check-run-v1'
MODEL_NAME = 'best_model.pt'
GRAPHS = ('kg_v2_c', 'no_metadata', 'kg_v3')
# Draft 5 dropped these v3 link types for KG-only and KG + GNN alike (docs/kg-only-ppr.md).
V3_DROPPED_INPUTS = ('series', 'accessory_for', 'has_accessory')
NEGATIVES = ('uniform', 'popularity_0.75')
# docs/kg-gnn-v3-negatives-plan.md: step 4 run 1's saved model has mean squared fact-row norm
# 2.54 and loss 0.0526 at its selected epoch, so this penalty starts near 7% of the loss.
FACT_PENALTY = 0.0015


def negative_weights(negatives, context, items):
    """The trainer's `negative_weights` over `items`: None for uniform draws."""
    if negatives not in NEGATIVES:
        raise ValueError(f'negatives must be one of {NEGATIVES}')
    if negatives == 'uniform':
        return None
    weights = [round(1000 * context.popularity[item] ** 0.75) for item in items]
    if min(weights) < 1:
        raise ValueError('a popularity weight is below 1')
    return weights


def campaign_rng(seed, device, learning_rate, method=HETERO):
    """The campaign's private shuffle and negative streams for `seed`."""
    expectations = _fixture(method)
    settings = _settings(expectations, seed=seed, batch_size=BATCH_SIZE[method], device=device,
                         learning_rate=learning_rate)
    return PrivateRNG(SimpleNamespace(resolved_settings=settings), expectations['expected_runtime'])


CUTOFFS = (5, 10, 20)
PER_USER_METRICS = tuple(f'{m}@{k}' for m in ('NDCG', 'HitRate') for k in CUTOFFS)


def selected_record(report):
    """Everything kept from the selected epoch: per-user metrics, top-20 lists and coverage at every cutoff."""
    rows = report['per_user_results']
    top_20 = {r['user_id']: r['top_20'] for r in rows}
    warm = report['audit']['warm_pool_size']
    coverage = {f'CatalogCoverage@{k}': len({p for top in top_20.values() for p in top[:k]}) / warm for k in CUTOFFS}
    if coverage['CatalogCoverage@10'] != report['overall_metrics']['CatalogCoverage@10']:
        raise RuntimeError('coverage at 10 from the top-20 lists differs from the evaluator')
    return {'overall_metrics': report['overall_metrics'], 'audit': report['audit'],
            'per_user': {m: {r['user_id']: r['metrics'][m] for r in rows} for m in PER_USER_METRICS},
            'top_20': top_20, 'selected_coverage': coverage}


def v3_graph_inputs(graph_dir, graph_manifest_sha256, dataset_manifest_sha256):
    """The v3 graph table's `build_variant_graph` inputs, without the link types Draft 5 dropped."""
    if hashlib.sha256((Path(graph_dir) / kg_v3_graph.MANIFEST).read_bytes()).hexdigest() != graph_manifest_sha256:
        raise ValueError('v3 graph manifest does not match its pinned SHA-256')
    inputs, manifest = kg_v3_graph.load_graph_inputs(graph_dir)
    if manifest['dataset_manifest_sha256'] != dataset_manifest_sha256:
        raise ValueError('v3 graph was built from another dataset')
    return {k: v for k, v in inputs.items() if k not in V3_DROPPED_INPUTS}


def variant_graph(data, graph, condition, facts_dir=None, facts_sha256=None, *, with_times=False,
                  manifest_sha256=None):
    """`with_times` adds each training pair's timestamp, which only the time design reads."""
    if graph not in SCHEMAS:
        raise ValueError(f'unknown graph {graph!r}')
    context = data.context(condition)
    schema = SCHEMAS[graph]
    times = {(u, p): t for u, p, _, t in data.train} if with_times else None
    if schema is KG_V3:
        inputs = v3_graph_inputs(facts_dir, facts_sha256, manifest_sha256)
        return build_variant_graph(KG_V3, context, inputs.pop('product_categories'), purchase_times=times, **inputs)
    if schema is KG_V2_C:
        from scripts import graph_facts
        brands, attributes, roles = graph_facts.load(facts_dir, facts_sha256)
        return build_variant_graph(KG_V2_C, context, data.product_categories, kg_v2_brands=brands,
                                   attributes=attributes, roles=roles, purchase_times=times)
    if facts_dir is not None:
        raise ValueError(f'{graph} takes no graph facts')
    if schema is NO_METADATA:
        return build_variant_graph(NO_METADATA, context, purchase_times=times)
    if schema is KG_V1:
        return build_variant_graph(KG_V1, context, data.product_categories, data.product_brands, purchase_times=times)
    raise ValueError(f'no builder for graph {graph!r}')


# LightGCN trained by this runner, for the round 4 loss change only (docs/kg-gnn-v3-hillclimb.md).
LIGHTGCN_DESIGN = 'lightgcn'


def lightgcn_model(data, condition, seed, device, loss):
    """LightGCN as `checkpoint_real_data.build` makes it: the same graph and initial draws."""
    graph = LightGCNGraph(data.context(condition))
    gen = torch.Generator().manual_seed(seed)
    return VectorLightGCN(graph, torch.normal(0.0, 0.1, (len(graph.users), 64), generator=gen),
                          torch.normal(0.0, 0.1, (len(graph.warm_items), 64), generator=gen), device, loss=loss)


def _plan_of(design):
    if design == LIGHTGCN_DESIGN:
        return 'docs/kg-gnn-v3-hillclimb.md'
    if any(design in d.values()
           for d in (HILLCLIMB_DESIGNS, ROUND2_DESIGNS, ROUND3_DESIGNS, ROUND5_DESIGNS, ROUND6_DESIGNS)):
        return 'docs/kg-gnn-v3-hillclimb.md'
    if design in ROUND7_DESIGNS.values() or design in ROUND8_DESIGNS.values() \
            or design in ROUND9_DESIGNS.values() or design in ROUND10_DESIGNS.values() \
            or design in ROUND11_DESIGNS.values():
        return 'docs/kg-gnn-v3-redesign.md'
    if design.attention:
        return 'docs/attention-variant-plan.md'
    if design.time_rate is not None:
        return 'docs/time-gnn-plan.md'
    return 'docs/kg-gnn-graph-check-plan.md'


def run(data_dir, manifest_sha256, device, *, graph, condition, learning_rate, seed, facts_dir=None,
        facts_sha256=None, determinism=None, fingerprint=None, runner_seconds=6600.0,
        clock=time.monotonic, stream=sys.stdout, allow_kg_v1=False, stage=None, model_out=None,
        design='frozen', negatives='uniform', fact_penalty=False, loss='bpr'):
    if graph not in GRAPHS and not (allow_kg_v1 and graph == 'kg_v1'):
        raise ValueError(f'graph must be one of {GRAPHS}')
    if fact_penalty and negatives != 'uniform':
        raise ValueError('the fact penalty and weighted negatives are tested apart; combining them is refused')
    if loss not in LOSSES or (loss != 'bpr' and negatives != 'uniform'):
        raise ValueError(f'loss must be one of {sorted(LOSSES)}, and a non-BPR loss takes uniform negatives')
    lightgcn = design == LIGHTGCN_DESIGN
    if lightgcn and (graph != 'no_metadata' or facts_dir or negatives != 'uniform' or fact_penalty):
        raise ValueError('LightGCN runs on purchases only (no_metadata), uniform negatives, no fact penalty')
    method = LIGHTGCN if lightgcn else HETERO
    start = clock()
    data = ProfilingData(data_dir, manifest_sha256)
    if lightgcn:
        model = lightgcn_model(data, condition, seed, device, LOSSES[loss])
        weights = None
        graph_counts = {'nodes': {'User': len(model.graph.users), 'Product': len(model.graph.warm_items)},
                        'edges': {'rated': int(model.edge_users.numel())}}
    else:
        vg = variant_graph(data, graph, condition, facts_dir, facts_sha256, manifest_sha256=manifest_sha256,
                           with_times=ALL_DESIGNS[design].time_rate is not None)
        model = SchemaHeteroGNN(vg, seed, device, ALL_DESIGNS[design],
                                fact_penalty=FACT_PENALTY if fact_penalty else None, loss=LOSSES[loss])
        weights = negative_weights(negatives, vg.context, vg.products)
        graph_counts = {'nodes': {t: len(v) for t, v in vg.node_ids.items()},
                        'edges': {r: len(e) for r, e in vg.edges.items()}}
        del vg
    trainer = VectorTrainer(model, data.validation_targets(),
                            rng=campaign_rng(seed, device, learning_rate, method), batch_size=BATCH_SIZE[method],
                            validation_frequency=1, fingerprint=fingerprint, determinism=determinism,
                            learning_rate=learning_rate, negative_weights=weights)
    spec = {'graph': graph, 'condition': condition, 'learning_rate': learning_rate, 'seed': seed,
            'batch_size': BATCH_SIZE[method], 'dataset_manifest_sha256': manifest_sha256,
            'graph_facts_manifest_sha256': facts_sha256} | ({} if stage is None else {'stage': stage}) \
        | ({} if design == 'frozen' else {'design': design}) \
        | ({} if negatives == 'uniform' else {'negatives': negatives}) \
        | ({'fact_penalty': FACT_PENALTY} if fact_penalty else {}) \
        | ({} if loss == 'bpr' else {'loss': loss})
    graph_of = model.graph
    diagnostics = None if getattr(model, 'scores_by_history', False) else EpochDiagnostics(
        graph_of.context, data.validation_targets(), graph_of.users,
        graph_of.products if hasattr(graph_of, 'products') else graph_of.warm_items,
        getattr(data, 'product_brands', None), getattr(data, 'product_categories', None),
        *(_first_labels(getattr(graph_of, 'edges', {}), rel) for rel in ('has_attribute', 'is_family')))
    fact_types = getattr(model, 'fact_types', ())
    targets = data.validation_targets()
    del data, graph_of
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
        for part in ('ranking_loss', 'reg_loss', 'fact_penalty_loss'):
            if part in log['losses'][0]:
                record[f'mean_{part}'] = sum(s[part] for s in log['losses']) / len(log['losses'])
        if diagnostics is not None:
            facts = {t: getattr(trainer.model, PARAMETER_NAMES[t]) for t in fact_types}
            with torch.no_grad():
                record['diagnostics'] = diagnostics.measure(*trainer.model.representations(), facts) \
                    | diagnostics.ranking(report)
        if 'empty_history_pairs' in log['losses'][0]:
            record['empty_history_pairs'] = int(sum(s['empty_history_pairs'] for s in log['losses']))
        epochs.append(record)
        if trainer.best_model is not None and trainer.best_model['epoch'] == log['epoch']:
            selected = {'epoch': log['epoch'], **selected_record(report)}
        print(json.dumps({k: record[k] for k in ('epoch', 'seconds', 'mean_total_loss')}
                         | {'NDCG@10': record['overall_metrics']['NDCG@10']}
                         | ({} if diagnostics is None else {k: record['diagnostics'][k]
                                                            for k in ('auc_train', 'auc_validation')})),
              file=stream, flush=True)
    model = None
    if model_out is not None and status == 'run_complete' and trainer.best_model is not None:
        model = save_model(trainer.best_model, model_out)
    checks = {}
    if diagnostics is not None and status == 'run_complete' and trainer.best_model is not None:
        with torch.no_grad():
            for name, p in trainer.model.named_parameters():
                p.copy_(trainer.best_model['parameters'][name])
            selected_report = evaluate_model(trainer.model, targets, chunk_users=1024)
        if selected_report['overall_metrics'] != selected['overall_metrics']:
            raise RuntimeError('the restored selected model does not reproduce its validation metrics')
        checks = {'end_of_run_checks': {'epoch': trainer.best_model['epoch'],
                                        **end_of_run_checks(trainer.model, targets, selected_report, diagnostics)}}
    attention = {}
    if not lightgcn and (ALL_DESIGNS[design].attention or ALL_DESIGNS[design].link_attention) and trainer.best_model is not None:
        with torch.no_grad():
            for name, p in trainer.model.named_parameters():
                p.copy_(trainer.best_model['parameters'][name])
        attention = {'attention': {'epoch': trainer.best_model['epoch'],
                                   'weights': trainer.model.attention_summary()}}
    plan = _plan_of(design if lightgcn else ALL_DESIGNS[design])
    return {'schema_version': SCHEMA, 'plan': plan, 'status': status,
            'spec': spec, 'environment': fingerprint, 'determinism': determinism, 'graph_counts': graph_counts,
            'split': 'validation', 'test_execution': 'not_run_test_split_not_loaded',
            'stop_reason': trainer.selection.state.get('stop_reason'), 'epochs_run': len(epochs),
            'epochs': epochs, 'elapsed_seconds': clock() - start,
            'selected_epoch': selected and selected['epoch'],
            'selected_validation': selected and selected['overall_metrics'],
            'ndcg': selected and selected['per_user']['NDCG@10'],
            **{k: selected and selected[k] for k in ('per_user', 'top_20', 'selected_coverage', 'audit')}} \
        | ({} if model_out is None else {'model': model}) | attention | checks


def _first_labels(edges, relation):
    """Each product's first (sorted) target over `relation`, or None when the graph has none."""
    pairs = edges.get(relation)
    if not pairs:
        return None
    labels = {}
    for product, label in sorted(pairs):
        labels.setdefault(product, label)
    return labels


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
    loss = LOSSES[spec.get('loss', 'bpr')]
    if spec.get('design') == LIGHTGCN_DESIGN:
        model = lightgcn_model(data, spec['condition'], spec['seed'], torch.device('cpu'), loss)
    else:
        design = ALL_DESIGNS[spec.get('design', 'frozen')]
        vg = variant_graph(data, spec['graph'], spec['condition'], facts_dir, spec['graph_facts_manifest_sha256'],
                           manifest_sha256=manifest_sha256,
                           with_times=design.time_rate is not None)
        model = SchemaHeteroGNN(vg, spec['seed'], torch.device('cpu'), design, loss=loss)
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
    ap.add_argument('--design', choices=sorted([*ALL_DESIGNS, LIGHTGCN_DESIGN]), default='frozen')
    ap.add_argument('--loss', choices=sorted(LOSSES), default='bpr')
    ap.add_argument('--negatives', choices=NEGATIVES, default='uniform')
    ap.add_argument('--fact-penalty', action='store_true')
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
                 stage=args.stage, model_out=args.model_out, design=args.design, negatives=args.negatives,
                 fact_penalty=args.fact_penalty, loss=args.loss)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'x') as f:
        json.dump(result, f)
        f.write('\n')
    print(json.dumps({'status': result['status'], 'selected_epoch': result['selected_epoch'],
                      'NDCG@10': result['selected_validation'] and result['selected_validation']['NDCG@10']}))
    return 0 if result['status'] == 'run_complete' else 1


if __name__ == '__main__':
    sys.exit(main())
