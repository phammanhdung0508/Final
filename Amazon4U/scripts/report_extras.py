"""CatalogCoverage@5, @10, @20 (amendment v3.1.0) and RQ1/RQ3 shares from recorded top-K lists.

For the KG-only of record (`kg_ppr_validation --final-from`), per condition: its saved top-20
lists, and Popularity recomputed. Coverage at 10 must equal the recorded value, which checks
that the lists are the ones the report was scored on. RQ shares use `rq_behaviour` with the
same definitions as the final test (KG-v1 categories and brands, every training purchase as
history). Validation only; the test split is never read.

Usage: python -m scripts.report_extras --data <dataset dir> --manifest-sha256 <sha> \\
    --report <dir with final.json> --out <new json file>
"""

import argparse
import json
from pathlib import Path

from scripts.kg_only_fast import evaluate_popularity
from scripts.kg_ppr_validation import setting_name, write_new
from scripts.profiling_data import CONDITIONS, ProfilingData
from scripts.rq_behaviour import behaviour, product_types, summarize

CUTOFFS = (5, 10, 20)


def catalog_coverage(top_lists, warm_pool_size, cutoffs=CUTOFFS):
    """`{f'CatalogCoverage@{k}': share}`: distinct products in any user's top k over the warm pool."""
    return {f'CatalogCoverage@{k}': len({p for top in top_lists for p in top[:k]}) / warm_pool_size
            for k in cutoffs}


def extras(top_20, targets, warm_pool_size, recorded_coverage_10, histories, types, brands):
    """Coverage at every cutoff and the RQ summary for one method's `{user: top_20}`."""
    coverage = catalog_coverage(top_20.values(), warm_pool_size)
    if coverage['CatalogCoverage@10'] != recorded_coverage_10:
        raise RuntimeError('coverage at 10 from the saved lists differs from the recorded value')
    rows = [{'user_id': u, 'top_10': top[:10], 'target_item': targets[u]} for u, top in top_20.items()]
    return {'coverage': coverage, 'rq': summarize(behaviour({'per_user_results': rows}, histories, types, brands))}


def run(args):
    data = ProfilingData(args.data, args.manifest_sha256)
    report_dir = Path(args.report)
    final = json.loads((report_dir / 'final.json').read_text())
    if final['dataset_manifest_sha256'] != args.manifest_sha256:
        raise SystemExit('the report was made from another dataset')
    targets = {u: p for u, p, _ in data.validation_targets()}
    histories = {}
    for u, p, *_ in data.train:
        histories.setdefault(u, []).append(p)
    types = product_types(data.product_categories)
    brands = {p: b[2:] for p, b in data.product_brands.items()}
    out = {'schema_version': 'amazon4u-report-extras-v1', 'amendment': 'docs/coverage-amendment.md',
           'report': str(report_dir / 'final.json'), 'split': 'validation',
           'test_execution': 'not_run_test_split_not_loaded', 'conditions': {}}
    for condition in CONDITIONS:
        context = data.context(condition)
        found = final['conditions'][condition]['setting']
        name = setting_name(found['alpha'], found['fact_weight'], tuple(found['without']))
        part = json.loads((report_dir / 'parts' / condition / f'{name}.json').read_text())
        if part['key']['code_sha256'] != final['code_sha256']:
            raise SystemExit(f'{name}: part and report come from different code')
        popularity = evaluate_popularity(context, list(data.validation_targets()))
        popularity_top = {r['user_id']: r['top_20'] for r in popularity['per_user_results']}
        common = dict(targets=targets, warm_pool_size=len(context.warm_items), histories=histories,
                      types=types, brands=brands)
        out['conditions'][condition] = {
            'KG-only': extras(part['per_user']['top_20'], recorded_coverage_10=part['overall_metrics']['CatalogCoverage@10'],
                              **common),
            'Popularity': extras(popularity_top, recorded_coverage_10=popularity['overall_metrics']['CatalogCoverage@10'],
                                 **common)}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('--data', '--manifest-sha256', '--report', '--out'):
        ap.add_argument(name, required=True)
    args = ap.parse_args(argv)
    if Path(args.out).exists():
        raise SystemExit(f'{args.out} exists; overwrite refused')
    write_new(args.out, run(args), indent=2)


if __name__ == '__main__':
    main()
