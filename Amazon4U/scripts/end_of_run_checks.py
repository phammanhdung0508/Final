"""Checks on the selected model at the end of a run (docs/kg-gnn-v3-redesign.md).

- Each fact type switched off at scoring time, then all facts: how much the trained model
  depends on each one (not what each is worth, which needs retraining without it).
- Product vector length switched off at scoring time (every product vector scaled to length 1):
  how much of the ranking comes from length, which tracks popularity.

Each check re-scores validation with the same evaluator, compares per-user NDCG@10 with the
selected model by paired bootstrap, and breaks NDCG@10 down by the target's buyers. Validation
only; the test split is never loaded. The model is left as it was found.
"""

import torch

from scripts.bootstrap import paired_bootstrap
from scripts.vectorized_evaluation import evaluate_model

FACT_TYPES = {
    'brand': ('has_brand', 'brand_of'),
    'category': ('belongs_to', 'contains_product', 'category_child_of', 'category_parent_of'),
    'attribute': ('has_attribute', 'attribute_of'),
    'family': ('is_family', 'family_of', 'serves_family', 'served_by'),
}
RESAMPLES = 10000
BOOTSTRAP_SEED = 12345


def _per_user(report):
    return {r['user_id']: r['metrics']['NDCG@10'] for r in report['per_user_results']}


def _summary(report, base, diagnostics):
    metrics = report['overall_metrics']
    return {'NDCG@10': metrics['NDCG@10'], 'HitRate@10': metrics['HitRate@10'],
            'CatalogCoverage@10': metrics['CatalogCoverage@10'],
            'NDCG@10_by_target_buyers': diagnostics.ranking(report)['NDCG@10_by_target_buyers'],
            'minus_selected': paired_bootstrap(_per_user(report), base, resamples=RESAMPLES, seed=BOOTSTRAP_SEED)}


def end_of_run_checks(model, targets, selected_report, diagnostics):
    """`model` holds the selected parameters; `selected_report` is its validation report."""
    base = _per_user(selected_report)
    out = {}
    edges = getattr(model, 'edges', None)
    if edges is not None:
        present = {name: tuple(r for r in rels if r in edges and len(edges[r][0]))
                   for name, rels in FACT_TYPES.items()}
        present = {name: rels for name, rels in present.items() if rels}
        if present:
            present['all_facts'] = tuple(r for rels in present.values() for r in rels)
            empty = torch.zeros(0, dtype=torch.long, device=next(iter(edges.values()))[0].device)
            try:
                for name, rels in present.items():
                    model.edges = {r: ((empty, empty) if r in rels else e) for r, e in edges.items()}
                    with torch.no_grad():
                        report = evaluate_model(model, targets, chunk_users=1024)
                    out[f'without_{name}'] = {'relations': list(rels), **_summary(report, base, diagnostics)}
            finally:
                model.edges = edges
    original = model.representations

    def unit_length():
        users, products = original()
        return users, torch.nn.functional.normalize(products, dim=1)
    model.representations = unit_length
    try:
        with torch.no_grad():
            report = evaluate_model(model, targets, chunk_users=1024)
    finally:
        del model.representations
    out['product_length_off'] = _summary(report, base, diagnostics)
    return out
