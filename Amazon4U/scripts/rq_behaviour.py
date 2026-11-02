"""RQ1 (similar products) and RQ3 (brand loyalty) counts over each user's top-10.

Definitions: docs/research-questions.md (agreed 2026-10-30).

- **Type.** A product's deepest Amazon category path (main check), and that path one level
  up but never above level 2 (second check). Products without a category have no type.
- **Brand.** The KG-v1 brand. Products without a brand have none.
- **Loyal.** The user bought one brand at least `loyal_at` times (2, with 3 as a check).

Per user, a share counts only top-10 items that have a type (or brand): the share whose
type (brand) the user already bought. It is None when the user has no typed (branded)
history or no typed (branded) top-10 item. The user's actual next purchase gets the same
test as a 0/1 value, the benchmark the models are compared with. History is every
training purchase, whatever the feedback condition.
"""

import json
from collections import Counter

LEVELS = ('main', 'second')
LOYAL_AT = (2, 3)


def product_types(product_categories):
    """`{product: (main, second)}` from `ProfilingData.product_categories`."""
    out = {}
    for p, cats in product_categories.items():
        path = max((tuple(json.loads(c[2:])) for c in cats), key=len)
        out[p] = (path, path[:max(2, len(path) - 1)])
    return out


def _share(items, values, past):
    known = [values[p] for p in items if p in values]
    if not past or not known:
        return None
    return sum(v in past for v in known) / len(known)


def _hit(item, values, past):
    if not past or item not in values:
        return None
    return float(values[item] in past)


def _row(history, top_10, target, level_types, brands):
    past_brands = Counter(brands[p] for p in history if p in brands)
    row = {'loyalty': max(past_brands.values(), default=0)}
    for level, types in zip(LEVELS, level_types):
        past = {types[p] for p in history if p in types}
        row[f'same_type_{level}'] = _share(top_10, types, past)
        row[f'actual_same_type_{level}'] = _hit(target, types, past)
    row['past_brand'] = _share(top_10, brands, past_brands)
    row['actual_past_brand'] = _hit(target, brands, past_brands)
    return row


def behaviour(report, histories, types, brands):
    """`{user: row}` for every eligible user in an evaluator report."""
    level_types = [{p: t[i] for p, t in types.items()} for i in range(len(LEVELS))]
    return {r['user_id']: _row(histories[r['user_id']], r['top_10'], r['target_item'], level_types, brands)
            for r in report['per_user_results']}


def seed_mean(per_seed):
    """Average each user's shares over seeds where the share is defined."""
    users = per_seed[0].keys()
    if any(s.keys() != users for s in per_seed):
        raise ValueError('seeds must cover the same users')
    out = {}
    for u in users:
        row = dict(per_seed[0][u])
        for key in ('same_type_main', 'same_type_second', 'past_brand'):
            values = [s[u][key] for s in per_seed if s[u][key] is not None]
            row[key] = sum(values) / len(values) if values else None
        out[u] = row
    return out


def _mean(rows, key):
    values = [r[key] for r in rows if r[key] is not None]
    return {'mean': sum(values) / len(values) if values else None, 'users': len(values)}


def summarize(per_user, loyal_at=LOYAL_AT):
    rows = list(per_user.values())
    out = {'RQ1': {level: {'model': _mean(rows, f'same_type_{level}'),
                           'actual': _mean(rows, f'actual_same_type_{level}')} for level in LEVELS},
           'RQ3': {}}
    for k in loyal_at:
        for group, members in ((f'loyal_{k}+', [r for r in rows if r['loyalty'] >= k]),
                               (f'other_{k}', [r for r in rows if r['loyalty'] < k])):
            out['RQ3'][group] = {'users': len(members),
                                 'model_past_brand': _mean(members, 'past_brand'),
                                 'actual_past_brand': _mean(members, 'actual_past_brand'),
                                 'model_same_type': _mean(members, 'same_type_main'),
                                 'actual_same_type': _mean(members, 'actual_same_type_main')}
    return out
