"""New KG-only (protocol v3.0.0): personalized PageRank on the training graph.

For shopper u, `r = alpha * e_u + (1 - alpha) * r P`, run for the fixed `step_count(alpha)`
steps from `r = e_u`. `P` is the walk matrix of a `graph_variants.VariantGraph`: every node
type and every relation. The variant graph holds each relation in both directions (`rated`
and `rated_by`, `accessory_for` and `has_accessory`, ...), so a link is walked both ways
exactly once.
Purchase links weigh 1, fact links weigh `w`, and each row is divided by its total. A node
with no weighted link keeps a zero row. Products are ranked by `r`.

Spec: docs/protocol-v3-amendment-proposal.md, "New KG-only: personalized PageRank".
"""

import math

import torch

# float32 halves the step time; `kg_ppr_validation.precision_check` measures what it changes.
DTYPE = torch.float32
PURCHASE = ('rated', 'rated_by')
LINK_TYPES = {
    'category': ('belongs_to', 'contains_product', 'category_child_of', 'category_parent_of'),
    'brand': ('has_brand', 'brand_of'),
    'attribute': ('has_attribute', 'attribute_of'),
    'family': ('is_family', 'family_of', 'serves_family', 'served_by'),
    'series': ('in_series', 'series_contains'),
    'accessory': ('accessory_for', 'has_accessory'),
}


def step_count(alpha):
    """Steps after which at most 0.001 of the walk's mass has not yet restarted.

    That mass bounds the gap to the exact PageRank by 2 * 0.001 in summed absolute difference.
    """
    return math.ceil(math.log(0.001) / math.log(1 - alpha))


def relation_weights(relations, fact_weight, without=()):
    """Purchase links 1, fact links `fact_weight`; each link type in `without` gets 0 both ways."""
    dropped = {r for t in without for r in LINK_TYPES[t]}
    return {r: 1.0 if r in PURCHASE else 0.0 if r in dropped else float(fact_weight) for r in relations}


class Walk:
    """The walk matrix over `node_ids` (`{type: [ids]}`) and `edges` (`{relation: {(src, dst)}}`).

    `drop` names `(type, id)` nodes whose links are all removed (the hub check).
    """

    def __init__(self, node_ids, edges, relation_types, weights, drop=(), dtype=DTYPE):
        self.dtype = dtype
        self.index = {}
        for node_type, ids in node_ids.items():
            for i in ids:
                self.index[(node_type, i)] = len(self.index)
        self.products = torch.tensor([self.index[('Product', p)] for p in node_ids['Product']], dtype=torch.long)
        self.users = {u: self.index[('User', u)] for u in node_ids.get('User', ())}
        drop = {self.index[n] for n in drop}
        src, dst, val = [], [], []
        for relation, pairs in edges.items():
            weight = weights[relation]
            if not weight:
                continue
            s_type, d_type = relation_types[relation]
            for s, d in pairs:
                s, d = self.index[(s_type, s)], self.index[(d_type, d)]
                if s in drop or d in drop:
                    continue
                src.append(s)
                dst.append(d)
                val.append(weight)
        n = len(self.index)
        src, dst, val = torch.tensor(src, dtype=torch.long), torch.tensor(dst, dtype=torch.long), torch.tensor(val, dtype=dtype)
        totals = torch.zeros(n, dtype=dtype).index_add_(0, src, val)
        val = val / totals[src]
        # Stored as P transposed, so one step is `P^T @ R` with one column per shopper.
        self.transition_t = torch.sparse_coo_tensor(torch.stack([dst, src]), val, (n, n)).coalesce().to_sparse_csr()
        self.links = len(val)

    def rank(self, users, alpha, steps):
        """Nodes-by-users PageRank columns, one per user in `users`."""
        rows = torch.tensor([self.users[u] for u in users], dtype=torch.long)
        cols = torch.arange(len(users))
        r = torch.zeros(len(self.index), len(users), dtype=self.dtype)
        r[rows, cols] = 1.0
        for _ in range(steps):
            r = torch.sparse.mm(self.transition_t, r)
            r.mul_(1 - alpha)
            r[rows, cols] += alpha
        return r

    def product_scores(self, users, alpha, steps):
        """Users-by-products scores, products in `node_ids['Product']` order."""
        return self.rank(users, alpha, steps).index_select(0, self.products).T.contiguous()


def variant_walk(graph, fact_weight, without=(), drop=(), dtype=DTYPE):
    """`Walk` over a `VariantGraph` at one setting."""
    return Walk(graph.node_ids, graph.edges, graph.schema.relation_types,
                relation_weights(graph.schema.relation_types, fact_weight, without), drop, dtype)
