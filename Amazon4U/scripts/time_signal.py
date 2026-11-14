"""Time-weighted scorers for the step-1 checks in docs/time-signal-plan.md.

Every scorer returns a users-by-items score matrix for `vectorized_evaluation.evaluate_scores`,
so ranking, history filtering, tie order and metrics are the project evaluator's own.
Only training purchases are read. Items are `context.sorted_warm_items` (all-ratings
condition), so a column index is also the `parent_asin` tie order.
"""

import json
from dataclasses import dataclass

import torch

DAY_MS = 86_400_000
YEAR_MS = 365 * DAY_MS
CATEGORY_LEVEL = 2


@dataclass(frozen=True)
class Purchases:
    """Training purchases per user as `((timestamp_ms, item_index), ...)`, oldest first."""

    items: tuple
    history: dict

    @property
    def users(self):
        return tuple(sorted(self.history))


def purchases(train, items):
    """`train` rows are `(user, parent_asin, rating, timestamp_ms)`; every rating counts."""
    index = {p: i for i, p in enumerate(items)}
    history, seen = {}, set()
    for u, p, _, t in train:
        if (u, p) in seen:
            raise ValueError(f'duplicate training pair {(u, p)}')
        if p not in index:
            raise ValueError(f'training product {p} is not in the item order')
        seen.add((u, p))
        history.setdefault(u, []).append((int(t), index[p]))
    return Purchases(tuple(items), {u: tuple(sorted(h)) for u, h in history.items()})


def position_weights(history, rate):
    """`rate` to the power of the number of distinct later purchase times.

    Items bought at the same moment get the same weight, so no product is favoured by its
    `parent_asin` alone.
    """
    times = sorted({t for t, _ in history})
    rank = {t: len(times) - 1 - k for k, t in enumerate(times)}
    return [rate ** rank[t] for t, _ in history]


def day_weights(history, half_life_days):
    """Weight halves every `half_life_days` before the user's latest purchase."""
    last = max(t for t, _ in history)
    return [0.5 ** ((last - t) / (half_life_days * DAY_MS)) for t, _ in history]


def _sparse(rows, cols, values, shape):
    return torch.sparse_coo_tensor(torch.tensor([rows, cols], dtype=torch.long),
                                   torch.tensor(values, dtype=torch.float64), shape).coalesce()


def _without_diagonal(m):
    i, v = m.indices(), m.values()
    keep = i[0] != i[1]
    return torch.sparse_coo_tensor(i[:, keep], v[keep], m.shape).coalesce()


def cooccurrence(p, same_day_bonus=1.0):
    """Items-by-items count of users who bought both items.

    A pair one user bought on the same UTC day counts `same_day_bonus` instead of 1.
    """
    n = len(p.items)
    users = p.users
    rows, cols = [], []
    for r, u in enumerate(users):
        for _, i in p.history[u]:
            rows.append(r)
            cols.append(i)
    x = _sparse(rows, cols, [1.0] * len(rows), (len(users), n))
    c = torch.sparse.mm(x.t().coalesce(), x)
    if same_day_bonus != 1.0:
        days, rows, cols = {}, [], []
        for u in users:
            for t, i in p.history[u]:
                rows.append(days.setdefault((u, t // DAY_MS), len(days)))
                cols.append(i)
        d = _sparse(rows, cols, [1.0] * len(rows), (len(days), n))
        c = (c + (same_day_bonus - 1.0) * torch.sparse.mm(d.t().coalesce(), d)).coalesce()
    return _without_diagonal(c)


def weight_rows(p, users, weigh):
    """Sparse users-by-items matrix of each user's purchase weights."""
    rows, cols, values = [], [], []
    for r, u in enumerate(users):
        h = p.history[u]
        for (_, i), w in zip(h, weigh(h)):
            rows.append(r)
            cols.append(i)
            values.append(w)
    return _sparse(rows, cols, values, (len(users), len(p.items)))


def candidate_mask(p, users):
    """True where the item is not in the user's training history."""
    mask = torch.ones(len(users), len(p.items), dtype=torch.bool)
    for r, u in enumerate(users):
        mask[r, [i for _, i in p.history[u]]] = False
    return mask


def counter_scorer(p, matrix, weigh):
    def score(users):
        return torch.sparse.mm(weight_rows(p, users, weigh), matrix).to_dense()
    return score


def level2_categories(product_categories, items):
    """Item index to its level-2 category ids, e.g. `c:["Musical Instruments","Guitars"]`."""
    out = {}
    for i, p in enumerate(items):
        found = {c for c in product_categories.get(p, ())
                 if len(json.loads(c[2:])) == CATEGORY_LEVEL}
        if found:
            out[i] = frozenset(found)
    return out


def category_boost_scorer(p, base, categories, share):
    """`base` plus `share` of the user's top candidate score on items sharing a level-2
    category with the user's latest purchase (every item bought at the latest time)."""
    grouped = {}
    for i, cs in categories.items():
        for c in cs:
            grouped.setdefault(c, []).append(i)
    members = {c: torch.tensor(sorted(v), dtype=torch.long) for c, v in grouped.items()}

    def score(users):
        s = base(users)
        top = torch.where(candidate_mask(p, users), s, torch.full_like(s, -torch.inf)).max(dim=1).values
        top = torch.clamp(top, min=0.0)
        for r, u in enumerate(users):
            h = p.history[u]
            latest = h[-1][0]
            cats = set().union(*(categories.get(i, frozenset()) for t, i in h if t == latest))
            if cats:
                boosted = torch.unique(torch.cat([members[c] for c in sorted(cats)]))
                s[r, boosted] += share * top[r]
        return s
    return score


def recent_popularity_scorer(p, window_ms=YEAR_MS):
    """Training purchases per item within `window_ms` of the latest training purchase."""
    end = max(t for h in p.history.values() for t, _ in h)
    counts = torch.zeros(len(p.items), dtype=torch.float64)
    for h in p.history.values():
        for t, i in h:
            if t > end - window_ms:
                counts[i] += 1.0
    return lambda users: counts.unsqueeze(0).expand(len(users), -1).clone()


def profile_scorer(p, item_table, weigh):
    """1g: a user's vector is the weighted mean of their bought items' vectors."""
    items = item_table.double()

    def score(users):
        w = weight_rows(p, users, weigh).to_dense()
        profile = (w @ items) / w.sum(dim=1, keepdim=True)
        return profile @ items.T
    return score


def model_scorer(user_order, user_table, item_table):
    """The saved model's own score, computed as `evaluate_validation` computes it."""
    index = {u: i for i, u in enumerate(user_order)}

    def score(users):
        rows = torch.tensor([index[u] for u in users], dtype=torch.long)
        return user_table.index_select(0, rows) @ item_table.T
    return score


def scale_candidates(scores, mask):
    """Min-max scale each row to 0..1 over candidate items; rows with one value become 0."""
    inf = torch.full_like(scores, torch.inf)
    low = torch.where(mask, scores, inf).min(dim=1, keepdim=True).values
    high = torch.where(mask, scores, -inf).max(dim=1, keepdim=True).values
    span = high - low
    scaled = torch.where(span > 0, (scores - low) / torch.where(span > 0, span, torch.ones_like(span)),
                         torch.zeros_like(scores))
    return torch.where(mask, scaled, torch.zeros_like(scaled))


def blend_scorer(p, model, counter, weight):
    """1h: scaled model score plus `weight` times the scaled counter score."""
    def score(users):
        mask = candidate_mask(p, users)
        return (scale_candidates(model(users).double(), mask)
                + weight * scale_candidates(counter(users), mask))
    return score
