"""Step 1 of docs/time-signal-plan.md: 18 no-training time settings on validation.

Part A scores 10 untrained counters. Part B rescores the saved LightGCN and New KG + GNN
models with time-weighted profiles (1g) and counter blends (1h). Nothing is trained and no
saved model changes. Every saved model must reproduce its recorded validation metrics before
it is used. All settings use the all-ratings condition and the project evaluator. The test
split is never read.

Usage: python -m scripts.time_signal_check --reports <data/reports> --out <new json file> --parts <folder>
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from scripts import time_signal as ts
from scripts.checkpoint_real_data import build
from scripts.checkpoint_storage import _decode, _policy
from scripts.graph_check_run import load_model, variant_graph
from scripts.graph_variants import ALL_DESIGNS, SchemaHeteroGNN
from scripts.kg_v2_validation import paired_bootstrap, per_user_ndcg
from scripts.profiling_data import ProfilingData
from scripts.training_run import BATCH_SIZE
from scripts.vectorized_evaluation import evaluate_scores

CONDITION = 'all_ratings'
SHA = '1066146b398cad130f1f27c420f705495cb3a6f3213a4ad708b447e92163a7bc'
FACTS_SHA = '5780def3dae30560a28a8c551fd5b948885edb5943785e50a101649c2bf26961'
RESAMPLES, BOOTSTRAP_SEED = 10_000, 12345
BLEND_WEIGHTS = (0.1, 0.3, 0.5)
CHUNK = 256
REFERENCE = '1a recent by position, rate 0.5'


def log(msg):
    print(time.strftime('%H:%M:%S'), msg, flush=True)


def halving(h):
    return ts.position_weights(h, 0.5)


def part_a(data, p):
    """The 10 fixed counter settings, in plan order."""
    c = ts.cooccurrence(p)
    recent = ts.counter_scorer(p, c, halving)
    settings = {
        REFERENCE: recent,
        '1b recent by position, rate 0.7': ts.counter_scorer(p, c, lambda h: ts.position_weights(h, 0.7)),
        '1b recent by position, rate 0.3': ts.counter_scorer(p, c, lambda h: ts.position_weights(h, 0.3)),
    }
    for days in (30, 180, 365):
        settings[f'1c recent by days, half-life {days}'] = ts.counter_scorer(
            p, c, lambda h, d=days: ts.day_weights(h, d))
    for bonus in (2.0, 5.0):
        settings[f'1d same-day link x{bonus:g}'] = ts.counter_scorer(p, ts.cooccurrence(p, bonus), halving)
    categories = ts.level2_categories(data.product_categories, p.items)
    settings['1e category boost 0.1'] = ts.category_boost_scorer(p, recent, categories, 0.1)
    settings['1f popularity, last 12 months'] = ts.recent_popularity_scorer(p)
    return settings, recent


def run_number(name):
    return int(name.rsplit('-', 1)[1])


def picked_runs(results, ndcg_of):
    """The best tuning run by validation NDCG@10, then the 2 final runs at its learning rate.

    `results` maps run names to result dicts of one model and condition.
    """
    if {r['spec']['dataset_manifest_sha256'] for r in results.values()} != {SHA}:
        raise ValueError('a run used another dataset manifest')
    tuning = sorted((n for n, r in results.items() if r['spec']['stage'] == 'tuning'), key=run_number)
    best = max(tuning, key=lambda n: ndcg_of(results[n]))
    rate = results[best]['spec']['learning_rate']
    finals = sorted((n for n, r in results.items() if r['spec']['stage'] == 'final'), key=run_number)
    if len(finals) != 2 or {results[n]['spec']['learning_rate'] for n in finals} != {rate}:
        raise ValueError('the final runs are not at the best tuning learning rate')
    picked = [best] + finals
    if len({results[n]['spec']['seed'] for n in picked}) != 3:
        raise ValueError('the picked runs need 3 different seeds')
    return picked


def batch_results(reports, batch, keep):
    found = {d.parent.name: json.loads(d.read_text()) for d in (reports / batch / 'runs').glob('run-*/result.json')}
    return {n: r for n, r in found.items() if keep(r['spec'])}


def lightgcn_runs(data, reports):
    results = batch_results(reports, 'training-mi-v1',
                            lambda s: s['method'] == 'LightGCN' and s['condition'] == CONDITION)
    for name in picked_runs(results, lambda r: r['selected_validation']['overall_metrics']['NDCG@10']):
        run_dir, result = reports / 'training-mi-v1/runs' / name, results[name]
        spec = result['spec']
        trainer, expectations, _ = build(data, spec['method'], CONDITION, seed=spec['seed'],
                                         batch_size=BATCH_SIZE[spec['method']], fingerprint=None, version=2,
                                         learning_rate=spec['learning_rate'])
        best = _decode((run_dir / 'final.a4ucp').read_bytes(), _policy(expectations['io_policy']))['best_model']
        if best['epoch'] != result['selected_epoch']:
            raise RuntimeError(f'{name}: saved epoch differs from the recorded selected epoch')
        model = trainer.model
        del trainer
        with torch.no_grad():
            for key, prm in model.named_parameters():
                prm.copy_(best['state_dict'][key])
        yield f'training-mi-v1/{name}', model, result['selected_validation']['overall_metrics']


def gnn_runs(data, reports):
    results = batch_results(reports, 'nomatrix-training-v1',
                            lambda s: s['graph'] == 'kg_v2_c' and s['condition'] == CONDITION)
    for name in picked_runs(results, lambda r: r['selected_validation']['NDCG@10']):
        run_dir, result = reports / 'nomatrix-training-v1/runs' / name, results[name]
        spec = result['spec']
        if spec['graph_facts_manifest_sha256'] != FACTS_SHA:
            raise ValueError(f'{name} used another graph-facts manifest')
        saved = load_model(run_dir / 'best_model.pt', result['model']['sha256'])
        if saved['epoch'] != result['selected_epoch']:
            raise RuntimeError(f'{name}: saved epoch differs from the recorded selected epoch')
        graph = variant_graph(data, spec['graph'], CONDITION, reports.parent / 'processed/graph-facts-mi-v1', FACTS_SHA)
        model = SchemaHeteroGNN(graph, spec['seed'], torch.device('cpu'), ALL_DESIGNS[spec['design']])
        with torch.no_grad():
            for key, prm in model.named_parameters():
                prm.copy_(saved['parameters'][key])
        yield f'nomatrix-training-v1/{name}', model, result['selected_validation']


def part_b(model, p, ctx, targets, recent, recorded):
    """Unchanged, 1g and the three 1h blends for one saved model, all on one scoring path.

    The unchanged model is scored exactly as the project evaluator scores it and must equal
    `recorded`, so every setting is compared with a control that is known to be right.
    """
    with torch.no_grad():
        user_table, item_table = model.representations()
    graph = model.graph
    items = graph.products if hasattr(graph, 'products') else graph.warm_items
    if list(items) != list(p.items):
        raise RuntimeError('model item order differs from the evaluator item order')
    plain = ts.model_scorer(graph.users, user_table, item_table)
    settings = {'unchanged': plain, '1g recency-weighted profile': ts.profile_scorer(p, item_table, halving)}
    for w in BLEND_WEIGHTS:
        settings[f'1h model + {w:g} x 1a counter'] = ts.blend_scorer(p, plain, recent, w)
    out = {}
    for name, scorer in settings.items():
        out[name] = per_user_ndcg_and_metrics(ctx, p.items, scorer, targets)
        if name == 'unchanged' and out[name][0] != recorded:
            raise RuntimeError('the unchanged model does not reproduce its recorded validation metrics')
    return out


def saved_part(parts, key, compute):
    """Return the result saved for `key` in `parts`, or compute and save it first.

    A run stopped partway keeps every finished part, so a restart repeats only the rest.
    """
    path = parts / (key.replace(': ', '__').replace('/', '__').replace(' ', '_') + '.json')
    if path.exists():
        return json.loads(path.read_text())
    value = compute()
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value))
    tmp.replace(path)
    return value


def per_user_ndcg_and_metrics(ctx, items, scorer, targets):
    report = evaluate_scores(ctx, items, scorer, targets, chunk_users=CHUNK)
    return report['overall_metrics'], per_user_ndcg(report)


def seed_mean(per_seed):
    users = per_seed[0].keys()
    assert all(s.keys() == users for s in per_seed)
    return {u: sum(s[u] for s in per_seed) / len(per_seed) for u in users}


def bootstrap(a, c):
    return paired_bootstrap(a, c, resamples=RESAMPLES, seed=BOOTSTRAP_SEED)


def contrasts(ndcg, part_a, part_b):
    """Paired bootstraps fixed by the plan; `clear` means the 95% interval is above zero.

    The best counter other than 1a is compared with 1a, and the best counter overall with
    LightGCN. Each part B setting is compared with the same model unchanged.
    """
    others = [n for n in part_a if n != REFERENCE]
    challenger = max(others, key=lambda n: part_a[n]['NDCG@10'])
    best = max(part_a, key=lambda n: part_a[n]['NDCG@10'])
    out = {f'{challenger} - {REFERENCE}': bootstrap(ndcg[challenger], ndcg[REFERENCE]),
           f'{best} - LightGCN': bootstrap(ndcg[best], ndcg['LightGCN: unchanged'])}
    for label, model in part_b.items():
        for name in model['settings']:
            if name != 'unchanged':
                out[f'{label}: {name} - unchanged'] = bootstrap(ndcg[f'{label}: {name}'], ndcg[f'{label}: unchanged'])
    for c in out.values():
        c['clear'] = c['ci95'][0] > 0
    return out


def main(reports, out, parts):
    data = ProfilingData(reports / 'profiling-mi-v1/dataset-flat', SHA)
    ctx = data.context(CONDITION)
    targets = data.validation_targets()
    p = ts.purchases(data.train, ctx.sorted_warm_items)
    settings, recent = part_a(data, p)
    results, ndcg = {'part_a': {}, 'part_b': {}}, {}
    for label, loader in (('LightGCN', lightgcn_runs), ('New KG + GNN', gnn_runs)):
        per_seed, runs = {}, []
        for run, model, recorded in loader(data, reports):
            scores = saved_part(parts, f'{label}: {run}',
                                lambda: part_b(model, p, ctx, targets, recent, recorded))
            for name, value in scores.items():
                per_seed.setdefault(name, []).append(value)
            runs.append(run)
            log(f'{label} {run} reproduced; ' + ', '.join(f'{n} {v[0]["NDCG@10"]:.5f}' for n, v in scores.items()))
            del model
            gc.collect()
        results['part_b'][label] = {'runs': runs, 'settings': {}}
        for name, values in per_seed.items():
            ndcg[f'{label}: {name}'] = seed_mean([v[1] for v in values])
            results['part_b'][label]['settings'][name] = {
                'per_seed': [v[0] for v in values],
                'mean': {k: sum(v[0][k] for v in values) / len(values) for k in ('NDCG@10', 'HitRate@10')}}
    for name, scorer in settings.items():
        metrics, ndcg[name] = saved_part(parts, name,
                                         lambda: per_user_ndcg_and_metrics(ctx, p.items, scorer, targets))
        results['part_a'][name] = metrics
        log(f'{name}: NDCG@10 {metrics["NDCG@10"]:.5f}')
    contrasts_out = contrasts(ndcg, results['part_a'], results['part_b'])
    log('bootstrapped')
    report = {'plan': 'docs/time-signal-plan.md, step 1', 'split': 'validation', 'condition': CONDITION,
              'test_execution': 'not_run_test_split_not_loaded', 'dataset_manifest_sha256': SHA,
              'metric': 'NDCG@10; part B per-user scores averaged over 3 seeds before bootstrapping',
              'bootstrap': {'resamples': RESAMPLES, 'seed': BOOTSTRAP_SEED, 'interval': '95% percentile'},
              'clear': 'interval above zero',
              'settings_count': len(results['part_a']) + sum(len(m['settings']) - 1 for m in results['part_b'].values()),
              'results': results, 'contrasts': contrasts_out}
    with open(out, 'x') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    log(f'wrote {out}')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--reports', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--parts', type=Path, required=True, help='folder of finished parts; reused on restart')
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f'{args.out} exists; overwrite refused')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.parts.mkdir(parents=True, exist_ok=True)
    main(args.reports, args.out, args.parts)
