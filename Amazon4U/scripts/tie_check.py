"""Count shoppers whose top K is decided by the tie rule instead of by score.

The evaluator sorts by score, then by `parent_asin` for exact ties (frozen rule). That is
fair only while ties are rare. A method that gives many candidates the same score, such as
0, gets a top K filled in ID order, and its metrics still look like a working model's.
`count_ties` makes that visible: a shopper counts if two of their top K candidates tie, or
the K-th ties the (K+1)-th. History items are removed first, as in the evaluator.

Run on Musical_Instruments validation for the KG-only of record, the KG-only no-facts
control, Popularity and the six reused LightGCN runs. Validation only.

Usage: python -m scripts.tie_check --data <dataset dir> --manifest-sha256 <sha> \\
    --graph <v3 graph dir> --kg-only <kg-only-ppr-v2 dir> --runs <training-mi-v1 dir> --out <new json file>
"""

import argparse
import json
from pathlib import Path

import torch

K = 10
CHUNK = 256
WALK_SAMPLE_EVERY = 20


def tied_rows(scores, excluded, k=K):
    """Per row: True if the tie rule decides a top-`k` place. `excluded` marks non-candidates."""
    masked = scores.masked_fill(excluded, -torch.inf)
    top = masked.topk(min(k + 1, masked.shape[1]), dim=1).values
    real = torch.isfinite(top)
    same = (top[:, 1:] == top[:, :-1]) & real[:, 1:]
    return same.any(dim=1)


def count_ties(context, items, score_users, users, k=K):
    """`{users, tie_decided_users, zero_score_in_top_k_users}` over `users` (rows follow `items`)."""
    col = {p: i for i, p in enumerate(items)}
    out = {'users': 0, 'tie_decided_users': 0, 'zero_score_in_top_k_users': 0}
    for start in range(0, len(users), CHUNK):
        chunk = users[start:start + CHUNK]
        scores = score_users(chunk).to(torch.float64)
        excluded = torch.zeros_like(scores, dtype=torch.bool)
        for j, u in enumerate(chunk):
            hist = [col[p] for p in context.all_rated_history.get(u, ()) if p in col]
            excluded[j, hist] = True
        top = scores.masked_fill(excluded, -torch.inf).topk(k, dim=1).values
        out['users'] += len(chunk)
        out['tie_decided_users'] += int(tied_rows(scores, excluded, k).sum())
        out['zero_score_in_top_k_users'] += int((top == 0).any(dim=1).sum())
    out['share'] = out['tie_decided_users'] / out['users'] if out['users'] else None
    return out


def run(args, log=print):
    from scripts.kg_ppr import step_count, variant_walk
    from scripts.kg_ppr_validation import _condition_graph
    from scripts.kg_v3_graph import load_graph_inputs
    from scripts.lightgcn_reuse_check import PLAN, reload
    from scripts.profiling_data import CONDITIONS, ProfilingData

    data = ProfilingData(args.data, args.manifest_sha256)
    inputs, _ = load_graph_inputs(args.graph)
    record = json.loads((Path(args.kg_only) / 'final.json').read_text())
    plan = json.loads(PLAN.read_text())['models']['LightGCN']
    targets = data.validation_targets()
    out = {'schema_version': 'amazon4u-tie-check-v1', 'split': 'validation',
           'test_execution': 'not_run_test_split_not_loaded', 'k': K,
           'walk_users': f'every {WALK_SAMPLE_EVERY}th personalized shopper by user_id; all shoppers otherwise',
           'conditions': {}}
    for condition in CONDITIONS:
        context, graph = _condition_graph(data, inputs, condition)
        items = context.sorted_warm_items
        users = sorted({u for u, _, _ in targets if context.positive_history.get(u)})
        sample = users[::WALK_SAMPLE_EVERY]
        setting = record['conditions'][condition]['setting']
        control_alpha = record['conditions'][condition]['kg_only_no_facts']['alpha']
        res = {}

        def walk_scores(weight, without, alpha):
            walk = variant_walk(graph, weight, tuple(without))
            return lambda chunk: walk.product_scores(chunk, alpha, step_count(alpha))
        res['KG-only'] = count_ties(context, items, walk_scores(setting['fact_weight'], setting['without'],
                                                                setting['alpha']), sample)
        res['KG-only no facts'] = count_ties(context, items, walk_scores(0, (), control_alpha), sample)
        pop = torch.tensor([float(context.popularity.get(p, 0)) for p in items], dtype=torch.float64)
        res['Popularity'] = count_ties(context, items, lambda chunk: pop.expand(len(chunk), -1), users)
        for i in plan[condition]:
            model, result, _ = reload(data, Path(args.runs) / 'runs' / f'run-{i}')
            with torch.no_grad():
                user_table, item_table = model.representations()
            row = {u: j for j, u in enumerate(model.graph.users)}
            lg_items = model.graph.products if hasattr(model.graph, 'products') else model.graph.warm_items
            res[f'LightGCN seed {result["spec"]["seed"]}'] = count_ties(
                context, list(lg_items),
                lambda chunk: user_table[torch.tensor([row[u] for u in chunk])] @ item_table.T, users)
        for name, r in res.items():
            log(condition, name, json.dumps(r), flush=True)
        out['conditions'][condition] = res
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('--data', '--manifest-sha256', '--graph', '--kg-only', '--runs', '--out'):
        ap.add_argument(name, required=True)
    args = ap.parse_args(argv)
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; overwrite refused')
    from scripts.kg_ppr_validation import write_new
    write_new(args.out, run(args), indent=2)


if __name__ == '__main__':
    main()
