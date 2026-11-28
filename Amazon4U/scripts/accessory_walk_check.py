"""Measure how accessory links steer the KG-only walk (Musical_Instruments validation).

An accessory link joins two products directly, so a shopper reaches an accessory of a
product they bought in two steps, while brand or category routes take three. This check
reruns the step 3 walk with all link types and without accessory links, at the setting the
link-type check used, and for each shopper compares the products one accessory link from
their history ("near" products):

- the share of the walk's product score that lands on them,
- how many top-10 slots they fill, and how often such a slot is the shopper's next purchase,
- NDCG@10 of shoppers who have near products and of those who do not.

Each walk must reproduce the step 3 NDCG@10 exactly, or the check stops. CPU only,
validation only; the test split is never read.

Usage: python -m scripts.accessory_walk_check --data <dataset dir> --manifest-sha256 <sha> \\
    --graph <v3 graph dir> --recorded <kg-only-ppr-v1 dir> --out <new json file>
"""

import argparse
import json
from pathlib import Path

import torch

from scripts.kg_ppr import step_count, variant_walk
from scripts.kg_ppr_validation import CHUNK, _condition_graph, setting_name, write_new
from scripts.kg_v3_graph import load_graph_inputs
from scripts.profiling_data import ProfilingData
from scripts.vectorized_evaluation import evaluate_scores

SCHEMA = 'amazon4u-accessory-walk-check-v1'
SETTINGS = {'all_ratings': (0.3, 2), 'rating_ge_4': (0.15, 2)}
WALKS = {'with_accessory': (), 'without_accessory': ('accessory',)}


def near_products(positive_history, rated_history, pairs, warm):
    """`{user: warm products one accessory link from their positive history}`, rated ones left out."""
    linked = {}
    for a, b in pairs:
        linked.setdefault(a, set()).add(b)
        linked.setdefault(b, set()).add(a)
    out = {}
    for u, history in positive_history.items():
        near = (set().union(*(linked.get(p, set()) for p in history)) & warm) - rated_history.get(u, set())
        if near:
            out[u] = near
    return out


def slot_stats(rows, near):
    """Top-10 slots on near products and how often they hold the shopper's next purchase."""
    s = {'near_slots': 0, 'near_hits': 0, 'other_slots': 0, 'other_hits': 0,
         'users_with_near_in_top_10': 0, 'users_whose_target_is_near': 0}
    ndcg = {'with_near': [], 'without_near': []}
    for r in rows:
        mine = near.get(r['user_id'], set())
        ndcg['with_near' if mine else 'without_near'].append(r['metrics']['NDCG@10'])
        s['users_whose_target_is_near'] += r['target_item'] in mine
        in_near = [p in mine for p in r['top_10']]
        s['users_with_near_in_top_10'] += any(in_near)
        for p, is_near in zip(r['top_10'], in_near):
            hit = p == r['target_item']
            s['near_slots' if is_near else 'other_slots'] += 1
            s['near_hits' if is_near else 'other_hits'] += hit
    s['near_slot_hit_rate'] = s['near_hits'] / s['near_slots'] if s['near_slots'] else None
    s['other_slot_hit_rate'] = s['other_hits'] / s['other_slots'] if s['other_slots'] else None
    s['shoppers'] = {k: len(v) for k, v in ndcg.items()}
    s['NDCG@10'] = {k: sum(v) / len(v) if v else None for k, v in ndcg.items()}
    return s


def run_walk(context, graph, targets, near, alpha, weight, without):
    walk = variant_walk(graph, weight, without)
    column = {p: i for i, p in enumerate(context.sorted_warm_items)}
    steps = step_count(alpha)
    shares = []

    def score(users):
        scores = walk.product_scores(users, alpha, steps)
        totals = scores.sum(1)
        for j, u in enumerate(users):
            if u in near:
                cols = torch.tensor([column[p] for p in near[u]])
                shares.append(float(scores[j, cols].sum() / totals[j]))
        return scores
    report = evaluate_scores(context, context.sorted_warm_items, score, targets, chunk_users=CHUNK)
    stats = slot_stats(report['per_user_results'], near)
    stats['mean_near_score_share'] = sum(shares) / len(shares) if shares else None
    return report['overall_metrics'], stats


def run(args, log=print):
    data = ProfilingData(args.data, args.manifest_sha256)
    inputs, _ = load_graph_inputs(args.graph)
    targets = data.validation_targets()
    out = {'schema_version': SCHEMA, 'split': 'validation', 'test_execution': 'not_run_test_split_not_loaded',
           'dataset_manifest_sha256': args.manifest_sha256, 'graph': str(args.graph),
           'accessory_pairs': len(inputs['accessory_for']), 'conditions': {}}
    for condition, (alpha, weight) in SETTINGS.items():
        context, graph = _condition_graph(data, inputs, condition)
        near = near_products(context.positive_history, context.all_rated_history, inputs['accessory_for'],
                             context.warm_items)
        result = {'alpha': alpha, 'fact_weight': weight, 'shoppers_with_near_products': len(near)}
        for name, without in WALKS.items():
            recorded = json.loads((Path(args.recorded) / 'parts' / condition /
                                   f'{setting_name(alpha, weight, without)}.json').read_text())['overall_metrics']
            metrics, stats = run_walk(context, graph, targets, near, alpha, weight, without)
            if metrics['NDCG@10'] != recorded['NDCG@10']:
                raise RuntimeError(f'{condition} {name}: NDCG@10 {metrics["NDCG@10"]} != recorded {recorded["NDCG@10"]}')
            result[name] = {'overall_metrics': metrics, **stats}
            log(condition, name, json.dumps(stats), flush=True)
        out['conditions'][condition] = result
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('--data', '--manifest-sha256', '--graph', '--recorded', '--out'):
        ap.add_argument(name, required=True)
    args = ap.parse_args(argv)
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; overwrite refused')
    write_new(args.out, run(args), indent=2)


if __name__ == '__main__':
    main()
