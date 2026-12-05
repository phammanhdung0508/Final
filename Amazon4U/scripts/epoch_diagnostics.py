"""What the model learned after each epoch, beyond the top-K validation scores.

Fixed samples, drawn once from their own generator, so the numbers are comparable across
epochs and runs and the training random stream is never touched. Reads training and
validation pairs only; the test split is never loaded.

- `auc_train`, `auc_validation`: how often a bought product outscores a random product the
  user never bought, for training purchases and for the validation purchase;
- `brand_probe`, `category_probe`: nearest-centroid accuracy and macro-F1 of guessing a
  product's brand or first category from its vector alone, on held-out products, and the
  majority-class rate;
- `product_effective_rank`, `user_norm`, `product_norm`: the shape of the learned vectors;
- `top10_mean_log_buyers`: how popular the recommended products are;
- `product_length_buyers_spearman`: how closely a product's vector length follows its buyer
  count (docs/kg-gnn-v3-redesign.md, issue 3a);
- `fact_lengths`: the mean vector length of each fact table, when given;
- `attribute_probe`, `family_probe`: as the brand probe, for a product's first attribute and
  first instrument family, when given.

`ranking(report)` reads the epoch's full validation report: CatalogCoverage@5 and @20,
MRR@20, and NDCG@10 by the target's training buyers and by the user's training purchases.
None of these numbers feeds training or epoch selection.
"""

from collections import Counter

import torch

USERS = 2000
NEGATIVES = 100
MIN_CLASS = 30
SEED = 20261201
BUYER_GROUPS = ((1, 4), (5, 19), (20, 99), (100, None))
PURCHASE_GROUPS = ((1, 2), (3, 5), (6, 10), (11, None))


def group_of(n, groups):
    for lo, hi in groups:
        if n >= lo and (hi is None or n <= hi):
            return f'{lo}+' if hi is None else f'{lo}-{hi}'
    return '0'


def _ranks(x):
    return torch.argsort(torch.argsort(x)).double()


def spearman(a, b):
    ra, rb = _ranks(a.double()), _ranks(b.double())
    ra, rb = ra - ra.mean(), rb - rb.mean()
    return float((ra * rb).sum() / (ra.norm() * rb.norm()).clamp(min=1e-12))


def _probe_split(labels, product_index, generator):
    counts = Counter(labels.values())
    keep = sorted(p for p, label in labels.items() if p in product_index and counts[label] >= MIN_CLASS)
    classes = sorted({labels[p] for p in keep})
    y = torch.tensor([classes.index(labels[p]) for p in keep])
    rows = torch.tensor([product_index[p] for p in keep])
    order = torch.randperm(len(keep), generator=generator)
    cut = int(0.8 * len(keep))
    return {'rows': rows, 'y': y, 'train': order[:cut], 'test': order[cut:], 'classes': len(classes)}


class EpochDiagnostics:
    """Built once before training from the data and the model's own user and product orders."""

    def __init__(self, context, validation_targets, users, products, brands=None, categories=None,
                 attributes=None, families=None):
        """`context` is the training context the model trains on; brands, categories, attributes
        and families map product IDs to labels (one each), and a probe is skipped when its labels
        are not given."""
        u_index = {u: i for i, u in enumerate(users)}
        p_index = {p: i for i, p in enumerate(products)}
        g = torch.Generator().manual_seed(SEED)
        history = {}
        buyers = torch.zeros(len(products))
        for u in sorted(context.all_rated_history):
            for p in sorted(context.all_rated_history[u]):
                if u in u_index and p in p_index:
                    history.setdefault(u_index[u], set()).add(p_index[p])
                    buyers[p_index[p]] += 1
        validation = {u_index[u]: p_index[p] for u, p, *_ in validation_targets if u in u_index and p in p_index}
        eligible = sorted(set(validation) & set(history))
        if not eligible:
            raise ValueError('no validation user has training history')
        pick = torch.randperm(len(eligible), generator=g)[:USERS].tolist()
        self.users = torch.tensor([eligible[i] for i in pick])
        self.validation = torch.tensor([validation[eligible[i]] for i in pick])
        train_rows, train_cols = [], []
        for row, i in enumerate(pick):
            for p in sorted(history[eligible[i]]):
                train_rows.append(row)
                train_cols.append(p)
        self.train_rows, self.train_cols = torch.tensor(train_rows), torch.tensor(train_cols)
        negatives = torch.randint(len(products), (len(pick), NEGATIVES), generator=g)
        seen = torch.zeros(len(pick), len(products), dtype=torch.bool)
        seen[self.train_rows, self.train_cols] = True
        seen[torch.arange(len(pick)), self.validation] = True
        self.negatives = negatives
        self.negative_ok = ~seen.gather(1, negatives)
        self.seen = seen
        self.log_buyers = torch.log1p(buyers)
        self.buyers = buyers
        product_buyers = dict(zip(products, buyers.tolist()))
        purchases = {u: len(ps) for u, ps in context.all_rated_history.items()}
        self.target_group = {u: group_of(int(product_buyers.get(p, 0)), BUYER_GROUPS)
                             for u, p, *_ in validation_targets}
        self.user_group = {u: group_of(purchases.get(u, 0), PURCHASE_GROUPS) for u, *_ in validation_targets}
        self.target = {u: p for u, p, *_ in validation_targets}
        labels = {'brand_probe': brands or {},
                  'category_probe': {p: c[0] for p, c in (categories or {}).items() if c},
                  'attribute_probe': attributes or {}, 'family_probe': families or {}}
        self.probes = {name: probe for name, probe in
                       ((name, _probe_split(l, p_index, g)) for name, l in labels.items()) if probe['classes'] > 1}

    @torch.no_grad()
    def measure(self, user_table, product_table, fact_tables=None):
        users = user_table.detach().float().cpu().index_select(0, self.users)
        products = product_table.detach().float().cpu()
        scores = users @ products.T
        neg = scores.gather(1, self.negatives)
        ok = self.negative_ok.float()
        val = scores.gather(1, self.validation.unsqueeze(1))
        auc_validation = float((((val > neg).float() * ok).sum(1) / ok.sum(1).clamp(min=1)).mean())
        pos = scores[self.train_rows, self.train_cols].unsqueeze(1)
        wins = ((pos > neg.index_select(0, self.train_rows)).float() * ok.index_select(0, self.train_rows)).sum(1)
        per_pair = wins / ok.index_select(0, self.train_rows).sum(1).clamp(min=1)
        per_user = torch.zeros(len(self.users)).index_add(0, self.train_rows, per_pair)
        per_user = per_user / torch.bincount(self.train_rows, minlength=len(self.users)).clamp(min=1)
        ranked = scores.masked_fill(self.seen & ~torch.nn.functional.one_hot(self.validation, scores.shape[1]).bool(),
                                    float("-inf")).topk(min(10, scores.shape[1]), dim=1).indices
        out = {'auc_train': float(per_user.mean()), 'auc_validation': auc_validation,
               'top10_mean_log_buyers': float(self.log_buyers[ranked].mean()),
               'user_norm': float(users.norm(dim=1).mean()), 'product_norm': float(products.norm(dim=1).mean()),
               'product_effective_rank': _effective_rank(products),
               'product_length_buyers_spearman': spearman(products.norm(dim=1), self.buyers)}
        if fact_tables:
            out['fact_lengths'] = {t: float(v.detach().float().norm(dim=1).mean())
                                   for t, v in sorted(fact_tables.items()) if len(v)}
        for name, probe in self.probes.items():
            out[name] = _centroid_accuracy(products, probe)
        return out

    def ranking(self, report):
        """Coverage at 5 and 20, MRR@20 and NDCG@10 by group, from one full validation report."""
        rows = report['per_user_results']
        warm = report['audit']['warm_pool_size']
        out = {f'CatalogCoverage@{k}': len({p for r in rows for p in r['top_20'][:k]}) / warm for k in (5, 20)}
        out['MRR@20'] = sum(1.0 / (r['top_20'].index(self.target[r['user_id']]) + 1)
                            if self.target[r['user_id']] in r['top_20'] else 0.0 for r in rows) / len(rows)
        for name, group in (('NDCG@10_by_target_buyers', self.target_group),
                            ('NDCG@10_by_user_purchases', self.user_group)):
            totals = {}
            for r in rows:
                cell = totals.setdefault(group[r['user_id']], [0.0, 0])
                cell[0] += r['metrics']['NDCG@10']
                cell[1] += 1
            out[name] = {g: {'users': n, 'NDCG@10': t / n} for g, (t, n) in sorted(totals.items())}
        return out


def _effective_rank(x):
    s = torch.linalg.svdvals(x - x.mean(dim=0))
    p = s / s.sum()
    return float(torch.exp(-(p * torch.log(p.clamp(min=1e-12))).sum()))


def _centroid_accuracy(products, probe):
    x = torch.nn.functional.normalize(products.index_select(0, probe['rows']), dim=1)
    train, test, y = probe['train'], probe['test'], probe['y']
    centroids = torch.zeros(probe['classes'], x.shape[1]).index_add(0, y[train], x[train])
    centroids = torch.nn.functional.normalize(centroids, dim=1)
    predicted = (x[test] @ centroids.T).argmax(dim=1)
    majority = torch.bincount(y[train], minlength=probe['classes']).argmax()
    return {'accuracy': float((predicted == y[test]).float().mean()),
            'majority_baseline': float((y[test] == majority).float().mean()),
            'macro_f1': macro_f1(y[test], predicted, probe['classes'])}


def macro_f1(truth, predicted, classes):
    """Unweighted mean F1 over the classes present in `truth` or `predicted`; rare labels count
    as much as common ones."""
    index = truth * classes + predicted
    confusion = torch.bincount(index, minlength=classes * classes).reshape(classes, classes).double()
    hits = confusion.diag()
    precision_den, recall_den = confusion.sum(dim=0), confusion.sum(dim=1)
    present = (precision_den + recall_den) > 0
    f1 = 2 * hits / (precision_den + recall_den).clamp(min=1)
    return float(f1[present].mean())
