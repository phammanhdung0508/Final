"""New KG-only (personalized PageRank) on Musical_Instruments validation, protocol v3.0.0.

Per feedback condition, on the v3.0.0 graph (`kg_v3_graph` table, `graph_variants.KG_V3`):

1. The grid: restart rate 0.15, 0.3, 0.5 by fact weight 0.5, 1, 2, then the no-facts
   control (w = 0) at each restart rate. Best with facts and best without are chosen by
   validation NDCG@10; an exact tie keeps the first in that order.
2. The link-type check (Draft 5): the chosen setting with one fact link type at weight 0,
   for each type in `kg_ppr.LINK_TYPES`. A type is kept if removing it lowers NDCG@10 with
   a paired interval below zero in at least one condition.
3. The hub check, report only: the chosen setting without the root category node, the
   top-level category most products sit under (`root_category`).

`--final-from <step 3 report dir>` then measures the KG-only of record: the chosen setting on
the graph without the dropped link types. It reuses that report's per-setting parts, first
re-running the chosen setting to show this code reproduces them, and adds a float32 against
float64 check on one batch.

Paired bootstrap: 10,000 resamples, seed 12345, 95% percentile, on per-user NDCG@10 and
HitRate@10, the same resamples for every contrast in a condition. Popularity must reproduce
the recorded v2.2.0 validation numbers. Every evaluation is saved under `parts/` as it
finishes, and a rerun with the same inputs and code reuses it. The test split is never read.

Usage: python -m scripts.kg_ppr_validation --data <dataset dir> --manifest-sha256 <sha> \\
    --graph <kg-v3 graph dir> --recorded <kg-v2 validation.json> --out <new report dir>
    [--time-only | --final-from <step 3 report dir>]
"""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from pathlib import Path

import torch

from scripts.bootstrap import paired_bootstrap
from scripts.graph_variants import KG_V3, build_variant_graph
from scripts.kg_ppr import LINK_TYPES, step_count, variant_walk
from scripts.kg_v3_graph import MANIFEST, load_graph_inputs
from scripts.kg_only_fast import evaluate_popularity
from scripts.profiling_data import CONDITIONS, ProfilingData
from scripts.recommendation_evaluation import Evaluator
from scripts.vectorized_evaluation import evaluate_scores

SCHEMA = 'amazon4u-kg-ppr-validation-v1'
ALPHAS = (0.15, 0.3, 0.5)
FACT_WEIGHTS = (0.5, 1, 2)
RESAMPLES, BOOTSTRAP_SEED = 10_000, 12345
METRICS = ('NDCG@10', 'HitRate@10')
CHUNK = 256
TOP_LISTS = 20


def grid():
    with_facts = [(a, w) for a in ALPHAS for w in FACT_WEIGHTS]
    return with_facts, [(a, 0) for a in ALPHAS]


def choose(settings, ndcg):
    """The setting with the highest NDCG@10; an exact tie keeps the first in `settings`."""
    best = settings[0]
    for s in settings[1:]:
        if ndcg[s] > ndcg[best]:
            best = s
    return best


def keep_link_types(removal_ci_upper):
    """Draft 5: `(kept, dropped)` from `{condition: {link type: upper 95% bound of removal minus KG-only}}`.

    A type is kept if removing it lowers NDCG@10 with the whole interval below zero in at
    least one condition.
    """
    types = sorted({t for by_type in removal_ci_upper.values() for t in by_type})
    kept = [t for t in types if any(by_type[t] < 0 for by_type in removal_ci_upper.values())]
    return kept, [t for t in types if t not in kept]


def code_sha256():
    """Hash of every loaded `scripts` module, so a saved part is reused only with the code that made it."""
    modules = sorted((name, m.__file__) for name, m in sys.modules.items()
                     if name.startswith('scripts.') and getattr(m, '__file__', None))
    digest = hashlib.sha256()
    for name, path in modules:
        digest.update(name.encode() + b'\0' + Path(path).read_bytes() + b'\0')
    return digest.hexdigest(), [name for name, _ in modules]


def root_category(product_categories):
    """The top-level category node that the most products sit under, e.g. `c:["Musical Instruments"]`."""
    counts = {}
    for cats in product_categories.values():
        for top in {json.loads(c[2:])[0] for c in cats}:
            counts[top] = counts.get(top, 0) + 1
    if not counts:
        raise SystemExit('the graph has no categories, so it has no root category for the hub check')
    top = min(counts, key=lambda t: (-counts[t], t))
    return 'c:' + json.dumps([top], ensure_ascii=False)


def setting_name(alpha, weight, without=(), hub=False):
    return f'a{alpha}-w{weight}' + (f'-without-{"+".join(without)}' if without else '') + ('-no-root' if hub else '')


def per_user(report, lists=False):
    out = {m: {r['user_id']: r['metrics'][m] for r in report['per_user_results']} for m in METRICS}
    if lists:
        out[f'top_{TOP_LISTS}'] = {r['user_id']: r[f'top_{TOP_LISTS}'] for r in report['per_user_results']}
    return out


def _summary(report, seconds):
    return {'overall_metrics': report['overall_metrics'], 'audit': report['audit'],
            'candidate_shortages': report['candidate_shortages'],
            'subgroups': {k: {'count': g['count'], 'metrics': g['metrics']} for k, g in report['subgroups'].items()},
            'seconds': round(seconds, 1)}


def evaluate_walk(context, walk, alpha, targets):
    steps = step_count(alpha)
    return evaluate_scores(context, context.sorted_warm_items, lambda users: walk.product_scores(users, alpha, steps),
                           targets, chunk_users=CHUNK)


def spot_check(context, walk, alpha, targets, report, every):
    """Re-rank every `every`-th eligible user through the reference evaluator, one user at a time."""
    chosen = set(sorted(r['user_id'] for r in report['per_user_results'])[::every])
    items = context.sorted_warm_items
    steps = step_count(alpha)

    def scorer(u, candidates):
        row = dict(zip(items, walk.product_scores([u], alpha, steps)[0].tolist()))
        return {p: row[p] for p in candidates}
    reference = Evaluator(context).evaluate([t for t in targets if t[0] in chosen], scorer)
    fast = {r['user_id']: r for r in report['per_user_results'] if r['user_id'] in chosen}
    for r in reference['per_user_results']:
        if {k: fast[r['user_id']][k] for k in r} != r:
            raise RuntimeError(f'batched and reference results differ for user {r["user_id"]}')
    return len(chosen)


class Parts:
    """One JSON per finished evaluation, keyed by the run's inputs."""

    def __init__(self, root, key):
        self.root, self.key = Path(root) / 'parts', key

    def get(self, condition, name):
        path = self.root / condition / f'{name}.json'
        if not path.exists():
            return None
        part = json.loads(path.read_text())
        if part['key'] != self.key:
            raise SystemExit(f'{path} was made from other inputs')
        return part

    def put(self, condition, name, part):
        write_new(self.root / condition / f'{name}.json', {'key': self.key, **part})


def write_new(path, obj, indent=None):
    """Write JSON to a temporary file, then link it into place: never a partial or overwritten file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.tmp{os.getpid()}')
    try:
        with open(tmp, 'w') as f:
            json.dump(obj, f, indent=indent)
            f.write('\n')
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def evaluate_setting(parts, condition, context, graph, targets, name, alpha, weight, without=(), hub=None,
                     spot_every=None, lists=False, log=print):
    """One setting's validation part, from `parts` if saved, else evaluated and saved."""
    part = parts.get(condition, name)
    if part is None:
        t0 = time.monotonic()
        walk = variant_walk(graph, weight, without, drop={('CategoryPath', hub)} if hub else ())
        result = evaluate_walk(context, walk, alpha, targets)
        checked = spot_check(context, walk, alpha, targets, result, spot_every) if spot_every else 0
        part = {**_summary(result, time.monotonic() - t0), 'alpha': alpha, 'fact_weight': weight,
                'without': list(without), 'without_root_category': bool(hub), 'steps': step_count(alpha),
                'walk_links': walk.links, 'spot_checked_users': checked, 'per_user': per_user(result, lists)}
        parts.put(condition, name, part)
    log(f'{condition} {name} NDCG@10={part["overall_metrics"]["NDCG@10"]:.5f} ({part["seconds"]} s, '
        f'peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB)')
    return part


def precision_check(context, graph, targets, alpha, weight, without):
    """Top-10 lists and NDCG@10 of one batch of personalized users, float32 against float64."""
    users = sorted({t[0] for t in targets if context.positive_history.get(t[0])})[:CHUNK]
    batch = [t for t in targets if t[0] in set(users)]
    results = {}
    for dtype in (torch.float32, torch.float64):
        report = evaluate_walk(context, variant_walk(graph, weight, without, dtype=dtype), alpha, batch)
        results[dtype] = {r['user_id']: r for r in report['per_user_results']}
    single, double = results[torch.float32], results[torch.float64]
    overlap = [len(set(single[u]['top_10']) & set(double[u]['top_10'])) / 10 for u in single]
    ndcg_gap = [abs(single[u]['metrics']['NDCG@10'] - double[u]['metrics']['NDCG@10']) for u in single]
    return {'users': len(single), 'same_top_10_in_order': sum(single[u]['top_10'] == double[u]['top_10'] for u in single),
            'mean_top_10_overlap': sum(overlap) / len(overlap), 'same_ndcg_at_10': sum(g == 0 for g in ndcg_gap),
            'max_ndcg_at_10_gap': max(ndcg_gap)}


def contrasts(pairs, resamples=RESAMPLES):
    """`{label: {metric: bootstrap}}` for `(label, a, c)` per-user metric dicts, a minus c."""
    return {label: {m: paired_bootstrap(a[m], c[m], resamples=resamples, seed=BOOTSTRAP_SEED) for m in METRICS}
            for label, a, c in pairs}


def _inputs(args):
    data = ProfilingData(args.data, args.manifest_sha256)
    inputs, graph_manifest = load_graph_inputs(args.graph)
    graph_sha = hashlib.sha256((Path(args.graph) / MANIFEST).read_bytes()).hexdigest()
    code_sha, modules = code_sha256()
    parts = Parts(args.out, {'dataset_manifest_sha256': args.manifest_sha256, 'graph_manifest_sha256': graph_sha,
                             'code_sha256': code_sha})
    report = {'schema_version': SCHEMA, 'plan': 'docs/protocol-v3-amendment-proposal.md (KG-only, Draft 5)',
              'category': data.manifest['category'], 'split': 'validation',
              'test_execution': 'not_run_test_split_not_loaded', 'dataset_manifest_sha256': args.manifest_sha256,
              'graph': str(args.graph), 'graph_manifest_sha256': graph_sha, 'graph_counts': graph_manifest['counts'],
              'code_sha256': code_sha, 'code_modules': modules,
              'bootstrap': {'resamples': RESAMPLES, 'seed': BOOTSTRAP_SEED}, 'conditions': {}}
    return data, inputs, parts, report


def _condition_graph(data, inputs, condition):
    context = data.context(condition)
    return context, build_variant_graph(KG_V3, context, inputs['product_categories'], **{
        k: v for k, v in inputs.items() if k != 'product_categories'})


def check_popularity(data, targets, recorded):
    """Popularity per condition, stopping at once unless it reproduces the recorded v2.2.0 result."""
    out = {}
    for condition in CONDITIONS:
        popularity = evaluate_popularity(data.context(condition), targets)
        if popularity['overall_metrics'] != recorded['conditions'][condition]['Popularity']['overall_metrics']:
            raise RuntimeError(f'{condition}: Popularity does not reproduce the recorded v2.2.0 result')
        out[condition] = popularity
    return out


def _without_lists(part):
    return {x: part[x] for x in part if x != 'per_user'}


def run(args, log=print):
    data, inputs, parts, report = _inputs(args)
    targets = data.validation_targets()
    popularity_by_condition = {} if args.time_only else check_popularity(
        data, targets, json.loads(Path(args.recorded).read_text()))
    hub_node = root_category(inputs['product_categories'])
    report['root_category'] = hub_node
    with_facts, no_facts = grid()
    for condition in CONDITIONS:
        context, graph = _condition_graph(data, inputs, condition)

        def evaluate(name, alpha, weight, **kw):
            return evaluate_setting(parts, condition, context, graph, targets, name, alpha, weight, log=log, **kw)

        if args.time_only:
            users = sorted(u for u in context.users if context.positive_history.get(u))[:CHUNK]
            timing = {}
            for alpha in ALPHAS:
                walk = variant_walk(graph, 1)
                t0 = time.monotonic()
                walk.product_scores(users, alpha, step_count(alpha))
                timing[str(alpha)] = round(time.monotonic() - t0, 2)
            batches = -(-len(targets) // CHUNK)
            per_setting = {a: s * batches for a, s in timing.items()}
            report['conditions'][condition] = {
                'batch_users': CHUNK, 'batch_seconds_by_alpha': timing, 'batches': batches,
                'walk_links': walk.links, 'nodes': len(walk.index),
                'estimated_hours_grid_and_link_check': round(
                    (sum(per_setting.values()) * 4 + per_setting[max(per_setting, key=per_setting.get)] * 7) / 3600, 2),
                'peak_rss_mb': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}
            log(json.dumps(report['conditions'][condition]))
            continue

        popularity = popularity_by_condition[condition]
        runs = {}
        for i, (alpha, weight) in enumerate(with_facts + no_facts):
            runs[setting_name(alpha, weight)] = evaluate(setting_name(alpha, weight), alpha, weight,
                                                         spot_every=500 if i == 0 else None)
        ndcg = {s: runs[setting_name(*s)]['overall_metrics']['NDCG@10'] for s in with_facts + no_facts}
        chosen, control = choose(with_facts, ndcg), choose(no_facts, ndcg)
        alpha, weight = chosen
        removed = {t: evaluate(setting_name(alpha, weight, (t,)), alpha, weight, without=(t,)) for t in LINK_TYPES}
        hub = evaluate(setting_name(alpha, weight, hub=True), alpha, weight, hub=hub_node)

        main = runs[setting_name(*chosen)]['per_user']
        intervals = contrasts([('KG-only - KG-only no facts', main, runs[setting_name(*control)]['per_user']),
                               ('KG-only - Popularity', main, per_user(popularity))]
                              + [(f'without {t} - KG-only', removed[t]['per_user'], main) for t in LINK_TYPES])
        report['conditions'][condition] = {
            'Popularity': _summary(popularity, 0),
            'settings': {k: _without_lists(v) for k, v in runs.items()},
            'chosen_with_facts': {'alpha': alpha, 'fact_weight': weight},
            'chosen_no_facts': {'alpha': control[0], 'fact_weight': 0},
            'link_type_check': {t: _without_lists(v) for t, v in removed.items()},
            'hub_check_without_root_category': _without_lists(hub),
            'intervals': intervals,
            'removal_hurts': {t: intervals[f'without {t} - KG-only']['NDCG@10']['ci95'][1] < 0 for t in LINK_TYPES}}
    if not args.time_only:
        report['link_types_kept'], report['link_types_dropped'] = keep_link_types(
            {c: {t: report['conditions'][c]['intervals'][f'without {t} - KG-only']['NDCG@10']['ci95'][1]
                 for t in LINK_TYPES} for c in CONDITIONS})
    return report


def final(args, log=print):
    """The KG-only of record: each condition's chosen setting on the graph without the dropped link types."""
    data, inputs, parts, report = _inputs(args)
    step3_path = Path(args.final_from) / 'validation.json'
    step3 = json.loads(step3_path.read_text())
    for k in ('dataset_manifest_sha256', 'graph_manifest_sha256'):
        if step3[k] != report[k]:
            raise SystemExit(f'{step3_path}: {k} differs from this run')
    step3_parts = Parts(args.final_from, {k: step3[k] for k in ('dataset_manifest_sha256', 'graph_manifest_sha256',
                                                                'code_sha256')})
    kept, dropped = keep_link_types(
        {c: {t: step3['conditions'][c]['intervals'][f'without {t} - KG-only']['NDCG@10']['ci95'][1]
             for t in LINK_TYPES} for c in CONDITIONS})
    if (kept, dropped) != (step3['link_types_kept'], step3['link_types_dropped']):
        raise RuntimeError('the link-type rule no longer gives the recorded step 3 decision')
    dropped = tuple(dropped)
    targets = data.validation_targets()
    popularity_by_condition = check_popularity(data, targets, json.loads(Path(args.recorded).read_text()))
    report.update({'step3_report': str(step3_path), 'step3_report_sha256': hashlib.sha256(step3_path.read_bytes()).hexdigest(),
                   'link_types_kept': kept, 'link_types_dropped': list(dropped)})
    for condition in CONDITIONS:
        context, graph = _condition_graph(data, inputs, condition)
        found = step3['conditions'][condition]
        alpha, weight = found['chosen_with_facts']['alpha'], found['chosen_with_facts']['fact_weight']
        six_type = step3_parts.get(condition, setting_name(alpha, weight))
        control = step3_parts.get(condition, setting_name(found['chosen_no_facts']['alpha'], 0))

        rerun = evaluate_setting(parts, condition, context, graph, targets, setting_name(alpha, weight), alpha, weight,
                                 log=log)
        if rerun['per_user'] != six_type['per_user'] or rerun['overall_metrics'] != six_type['overall_metrics']:
            raise RuntimeError(f'{condition}: this code does not reproduce the step 3 chosen setting')
        record = evaluate_setting(parts, condition, context, graph, targets, setting_name(alpha, weight, dropped),
                                  alpha, weight, without=dropped, spot_every=500, lists=True, log=log)
        popularity = popularity_by_condition[condition]
        main = {m: record['per_user'][m] for m in METRICS}
        report['conditions'][condition] = {
            'setting': {'alpha': alpha, 'fact_weight': weight, 'without': list(dropped),
                        'chosen_on': 'the graph with all six link types (step 3)'},
            'step3_chosen_setting_reproduced': True,
            'kg_only': _without_lists(record),
            'kg_only_no_facts': {'alpha': found['chosen_no_facts']['alpha'],
                                 'overall_metrics': control['overall_metrics']},
            'Popularity': _summary(popularity, 0),
            'intervals': contrasts([
                ('KG-only - KG-only no facts', main, control['per_user']),
                ('KG-only - Popularity', main, per_user(popularity)),
                ('KG-only - KG-only on all six link types', main, six_type['per_user'])]),
            'precision_check': precision_check(context, graph, targets, alpha, weight, dropped)}
        log(f'{condition} precision {json.dumps(report["conditions"][condition]["precision_check"])}')
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('--data', '--manifest-sha256', '--graph', '--recorded', '--out'):
        ap.add_argument(name, required=True)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument('--time-only', action='store_true', help='time one batch per restart rate and stop')
    mode.add_argument('--final-from', help='step 3 report dir: measure the chosen setting without the dropped types')
    args = ap.parse_args(argv)
    name = 'timing.json' if args.time_only else 'final.json' if args.final_from else 'validation.json'
    target = Path(args.out) / name
    if target.exists():
        raise SystemExit(f'{target} exists; overwrite refused')
    torch.set_num_threads(min(torch.get_num_threads(), 6))
    write_new(target, final(args) if args.final_from else run(args), indent=2)


if __name__ == '__main__':
    main()
