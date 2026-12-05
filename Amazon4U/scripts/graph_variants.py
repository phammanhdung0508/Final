"""Graph variants for the KG + GNN graph check (docs/kg-gnn-graph-check-plan.md).

The accepted encoder (`vectorized_models.VectorHeteroGNN`) and the checkpoint stack fix
the KG-v1 schema of 4 node types and 8 relations. This module runs the same encoder over
a `GraphSchema` instead, without changing any accepted code:

- `KG_V1`: the accepted schema. `SchemaHeteroGNN` on it equals `VectorHeteroGNN`
  parameter for parameter, bit for bit (tests/test_graph_variants.py).
- `NO_METADATA`: the KG-v1 schema with no category or brand edges. User and product
  embeddings start exactly as in the KG-v1 run with the same seed; the relation and self
  matrices are drawn after the (now empty) category and brand tables, so they differ.
  Relations without edges send no message.
- `KG_V2_C`: KG-v1 plus the KG-v2 brand key (`details.Brand`, else `store`), Attribute
  nodes from KG-v2 `details` facts and InstrumentFamily nodes from attempt C's roles.

Initialization follows `DifferentiableHeteroGNN`: one generator seeded once, embeddings in
node-type order, then each relation's layer 0 and layer 1 matrix in relation order, then
each node type's self matrices. Metadata edges use warm products only.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.differentiable_models import NODE_TYPES, RELATION_SCHEMAS, build_hetero_graph, validate_brand_id
from scripts.vectorized_models import RankingLoss, SupervisionIndex, _check_finite, bpr_with_endpoint_penalty, \
    ranking_loss, scoring_tables

EMBEDDING_DIM = 64
# How a user scores a product (docs/kg-gnn-v3-hillclimb.md, round 2). `user_vector` is the dot
# product of the two final representations; the other two pool the product's closeness to each
# of the user's training positives.
SCORING_RULES = ('user_vector', 'item_attention', 'item_softmax')
# Largest history-by-product logit matrix one `score_users` sub-chunk builds.
SCORE_ENTRIES = 2 ** 24


@dataclass(frozen=True)
class GraphSchema:
    name: str
    node_types: Tuple[str, ...]
    relations: Tuple[Tuple[str, str, str], ...]

    @property
    def relation_types(self) -> Dict[str, Tuple[str, str]]:
        return {rel: (src, dst) for rel, src, dst in self.relations}


_V1_RELATIONS = tuple((rel, src, dst) for rel, (src, dst) in RELATION_SCHEMAS.items())
KG_V1 = GraphSchema('kg_v1', NODE_TYPES, _V1_RELATIONS)
NO_METADATA = GraphSchema('no_metadata', NODE_TYPES, _V1_RELATIONS)
KG_V2_C = GraphSchema('kg_v2_c', NODE_TYPES + ('Attribute', 'InstrumentFamily'), _V1_RELATIONS + (
    ('has_attribute', 'Product', 'Attribute'),
    ('attribute_of', 'Attribute', 'Product'),
    ('is_family', 'Product', 'InstrumentFamily'),
    ('family_of', 'InstrumentFamily', 'Product'),
    ('serves_family', 'Product', 'InstrumentFamily'),
    ('served_by', 'InstrumentFamily', 'Product'),
))
KG_V3 = GraphSchema('kg_v3', NODE_TYPES + ('Attribute', 'InstrumentFamily', 'Series'), _V1_RELATIONS + (
    ('has_attribute', 'Product', 'Attribute'),
    ('attribute_of', 'Attribute', 'Product'),
    ('is_family', 'Product', 'InstrumentFamily'),
    ('family_of', 'InstrumentFamily', 'Product'),
    ('serves_family', 'Product', 'InstrumentFamily'),
    ('served_by', 'InstrumentFamily', 'Product'),
    ('in_series', 'Product', 'Series'),
    ('series_contains', 'Series', 'Product'),
    ('accessory_for', 'Product', 'Product'),
    ('has_accessory', 'Product', 'Product'),
))
SCHEMAS = {s.name: s for s in (KG_V1, NO_METADATA, KG_V2_C, KG_V3)}

PARAMETER_NAMES = {'User': 'user_embeddings', 'Product': 'product_embeddings',
                   'CategoryPath': 'category_embeddings', 'Brand': 'brand_embeddings',
                   'Attribute': 'attribute_embeddings', 'InstrumentFamily': 'family_embeddings',
                   'Series': 'series_embeddings'}


@dataclass(frozen=True)
class Design:
    """Diagnostic switches (docs/kg-gnn-overfit-check-plan.md); the default is the frozen KG + GNN."""
    matrices: bool = True
    relu: bool = True
    layer_mean: bool = False
    attention: bool = False
    time_rate: Optional[float] = None
    # Hill-climb switches (docs/kg-gnn-v3-hillclimb.md).
    product_ids: bool = True
    product_id_dropout: Optional[float] = None
    layers: int = 2
    scoring: str = 'user_vector'
    # Purchase messages at weight 1, the fact relations' messages averaged as one added group.
    buyers_full_weight: bool = False
    # Fact messages scaled by k / (k + buyers), so popular products lean on their buyers.
    fact_shrinkage: Optional[float] = None
    # Each training step hides this share of fact links, drawn anew; evaluation sees every link.
    fact_dropout: Optional[float] = None
    # Restart propagation (docs/kg-gnn-v3-redesign.md, idea A, after APPNP): `layers` steps of
    # z <- (1 - restart) * (mixed, two-side-normalized neighbour messages) + restart * h; scores use the last z.
    restart: Optional[float] = None
    # With restart: each step also gives the node's own current vector an equal share.
    self_links: bool = False
    # Idea A2 of docs/kg-gnn-v3-redesign.md, on buyers_full_weight: within each link type, a node
    # weighs its neighbours by softmax(own . neighbour / 8) instead of the plain mean, and its fact
    # types share the fact message by softmax(own . type message / 8). Buyers stay at full weight.
    # No new parameters.
    link_attention: bool = False
    # Idea B of docs/kg-gnn-v3-redesign.md, on buyers_full_weight: each user also takes, per fact
    # type, the mean of the facts of the products it bought (one entry per purchase and fact). A
    # batch's masked purchases also hide their entries, so a target never reaches its user.
    user_facts: bool = False
    # Idea C of docs/kg-gnn-v3-redesign.md (the part borrowed from HetGNN), on buyers_full_weight:
    # each training step, every node averages over at most this many neighbours per link type,
    # drawn anew after masking. Evaluation uses every neighbour.
    neighbour_cap: Optional[int] = None

    def __post_init__(self):
        if self.neighbour_cap is not None and (
                type(self.neighbour_cap) is not int or self.neighbour_cap < 1 or not self.buyers_full_weight
                or self.fact_shrinkage is not None
                or self.fact_dropout is not None or self.product_id_dropout is not None
                or self.time_rate is not None or self.layer_mean):
            raise ValueError('a neighbour cap needs a positive integer on buyers_full_weight alone')
        if self.user_facts and (not self.buyers_full_weight or self.fact_shrinkage is not None
                                or self.fact_dropout is not None or self.product_id_dropout is not None
                                or self.time_rate is not None or self.layer_mean):
            raise ValueError('user facts need buyers_full_weight alone')
        if self.link_attention and (not self.buyers_full_weight or self.fact_shrinkage is not None
                                    or self.fact_dropout is not None or self.product_id_dropout is not None
                                    or self.time_rate is not None or self.layer_mean):
            raise ValueError('link attention needs buyers_full_weight alone')
        if self.self_links and self.restart is None:
            raise ValueError('self links are defined only for restart propagation')
        if self.restart is not None and (
                not 0.0 < self.restart < 1.0 or self.matrices or self.relu or self.layer_mean or self.attention
                or self.time_rate is not None or not self.product_ids or self.product_id_dropout is not None
                or self.scoring != 'user_vector' or self.buyers_full_weight or self.fact_shrinkage is not None
                or self.fact_dropout is not None):
            raise ValueError('restart propagation needs a share strictly between 0 and 1 on the plain linear '
                             'no-matrices design, with no other switch')
        if self.fact_dropout is not None and (not self.buyers_full_weight or self.fact_shrinkage is not None
                                              or self.product_id_dropout is not None
                                              or not 0.0 < self.fact_dropout < 1.0):
            raise ValueError('fact dropout needs buyers_full_weight alone and a share strictly between 0 and 1')
        if self.fact_shrinkage is not None and (not self.buyers_full_weight or not self.fact_shrinkage > 0):
            raise ValueError('fact shrinkage needs buyers_full_weight and a positive k')
        if self.buyers_full_weight and (self.matrices or self.attention or self.scoring != 'user_vector'):
            raise ValueError('buyers_full_weight is defined only for the no-matrices user-vector design without attention')
        if self.scoring not in SCORING_RULES:
            raise ValueError(f'scoring must be one of {SCORING_RULES}')
        if self.scoring != 'user_vector' and (
                self.matrices or self.attention or self.time_rate is not None
                or self.product_id_dropout is not None or not self.product_ids or self.layers != 2):
            raise ValueError('history scoring is defined only for the plain two-layer no-matrices design')
        if self.attention and self.matrices:
            raise ValueError('attention is defined only for the no-matrices design')
        if self.time_rate is not None and (self.matrices or self.attention):
            raise ValueError('time is defined only for the no-matrices design without attention')
        if self.product_id_dropout is not None and not 0.0 < self.product_id_dropout < 1.0:
            raise ValueError('product ID dropout must lie strictly between 0 and 1')
        if self.product_id_dropout is not None and not self.product_ids:
            raise ValueError('product ID dropout needs trained product IDs')
        if type(self.layers) is not int or self.layers < 1:
            raise ValueError('layers must be an integer of at least 1')
        # Matrices and attention have one parameter set per layer, fixed at two.
        if self.layers != 2 and (self.matrices or self.attention):
            raise ValueError('layers other than 2 are defined only for the no-matrices design without attention')


DESIGNS = {'frozen': Design(), 'no_matrices': Design(matrices=False),
           'no_matrices_no_relu': Design(matrices=False, relu=False),
           'lightgcn_like': Design(matrices=False, relu=False, layer_mean=True)}
# Kept apart from DESIGNS, whose tests require every design to change the no-metadata output;
# attention cannot, by construction (docs/attention-variant-plan.md).
ATTENTION_DESIGNS = {'no_matrices_attention': Design(matrices=False, attention=True)}
# Time KG + GNN (docs/time-gnn-plan.md): users take a recency-weighted mean of their products.
TIME_DESIGNS = {'no_matrices_time': Design(matrices=False, time_rate=0.5)}
# Hill-climb candidates (docs/kg-gnn-v3-hillclimb.md), each one switch off `no_matrices`.
HILLCLIMB_DESIGNS = {'no_product_ids': Design(matrices=False, product_ids=False),
                     'product_id_dropout': Design(matrices=False, product_id_dropout=0.5),
                     'three_layers': Design(matrices=False, layers=3)}
# Round 2: score each candidate against each past purchase instead of one user vector.
ROUND2_DESIGNS = {'item_attention': Design(matrices=False, scoring='item_attention'),
                  'item_softmax': Design(matrices=False, scoring='item_softmax')}
# Round 3: facts add to the buyers' message instead of sharing its weight.
ROUND3_DESIGNS = {'buyers_full_weight': Design(matrices=False, buyers_full_weight=True)}
# Round 5: facts help products with few buyers and hurt popular ones, so shrink them by buyer count.
ROUND5_DESIGNS = {'fact_shrinkage': Design(matrices=False, buyers_full_weight=True, fact_shrinkage=50.0)}
# Round 6: hide a random 30% of fact links at each training step, so facts help only where they carry signal.
ROUND6_DESIGNS = {'fact_dropout': Design(matrices=False, buyers_full_weight=True, fact_dropout=0.3)}
# Round 7 (docs/kg-gnn-v3-redesign.md, idea A): restart propagation over ten steps, without and with self-links.
ROUND7_DESIGNS = {'restart': Design(matrices=False, relu=False, layers=10, restart=0.3),
                  'restart_self_links': Design(matrices=False, relu=False, layers=10, restart=0.3, self_links=True)}
# Round 8 (docs/kg-gnn-v3-redesign.md, idea A2): parameter-free attention over neighbours and fact types.
ROUND8_DESIGNS = {'link_attention': Design(matrices=False, buyers_full_weight=True, link_attention=True)}
# Round 9 (idea B): users read the facts of their purchases directly.
ROUND9_DESIGNS = {'user_facts': Design(matrices=False, buyers_full_weight=True, user_facts=True)}
# Round 10 (idea C): at most 20 neighbours per link type in each training step.
ROUND10_DESIGNS = {'neighbour_cap': Design(matrices=False, buyers_full_weight=True, neighbour_cap=20)}
# Round 11 (user, 2026-12-03, "combine all of it"): ideas A2, B and C together on buyers_full_weight.
# Restart (idea A) replaces this propagation, so it cannot join; the length dial (idea E) is scoring-only.
ROUND11_DESIGNS = {'combined': Design(matrices=False, buyers_full_weight=True, link_attention=True,
                                      user_facts=True, neighbour_cap=20)}
ALL_DESIGNS = DESIGNS | ATTENTION_DESIGNS | TIME_DESIGNS | HILLCLIMB_DESIGNS | ROUND2_DESIGNS | ROUND3_DESIGNS \
    | ROUND5_DESIGNS | ROUND6_DESIGNS | ROUND7_DESIGNS | ROUND8_DESIGNS | ROUND9_DESIGNS | ROUND10_DESIGNS \
    | ROUND11_DESIGNS
ATTENTION_SCALE = EMBEDDING_DIM ** -0.5
PURCHASE_RELATIONS = frozenset({'rated', 'rated_by'})
BUYER_BUCKETS = ((1, 2), (3, 9), (10, None))


def capped_links(src, dst, n_dst, cap, generator):
    """A random `cap` of each destination's links (all of them when it has fewer), drawn from `generator`."""
    order = torch.argsort(torch.rand(len(dst), generator=generator).to(dst.device))
    order = order.index_select(0, torch.argsort(dst.index_select(0, order), stable=True))
    d = dst.index_select(0, order)
    count = torch.bincount(d, minlength=n_dst)
    rank = torch.arange(len(d), device=d.device) - (torch.cumsum(count, 0) - count).index_select(0, d)
    keep = torch.sort(order[rank < cap]).values
    return src.index_select(0, keep), dst.index_select(0, keep)


def segment_softmax(score, segment, n):
    """Softmax of `score` within each value of `segment` (0 <= segment < n)."""
    top = torch.full((n,), float('-inf'), device=score.device, dtype=score.dtype)
    top = top.scatter_reduce(0, segment, score.detach(), reduce='amax', include_self=True)
    e = torch.exp(score - top.index_select(0, segment))
    total = torch.zeros(n, device=score.device, dtype=score.dtype).index_add(0, segment, e)
    return e / total.index_select(0, segment)


def recency_weights(users, times, rate):
    """Per link, `rate` to the power of the number of the user's distinct later times among `times`."""
    time_rank = torch.unique(times, return_inverse=True)[1]
    width = int(time_rank.max()) + 1 if len(time_rank) else 1
    keys, inverse = torch.unique(users * width + time_rank, return_inverse=True)
    owner = torch.div(keys, width, rounding_mode='floor')
    _, per_user = torch.unique_consecutive(owner, return_counts=True)
    first = torch.repeat_interleave(torch.cumsum(per_user, 0) - per_user, per_user)
    size = torch.repeat_interleave(per_user, per_user)
    later = size - 1 - (torch.arange(len(owner), device=owner.device) - first)
    return torch.pow(torch.tensor(rate, dtype=torch.float32, device=owner.device), later.to(torch.float32))[inverse]


def history_csr(graph, device):
    """Each user's condition-positive training products as CSR rows over product indices, in user order."""
    products = graph.node_to_idx['Product']
    rows = [sorted(products[p] for p in graph.context.positive_history.get(u, ())) for u in graph.users]
    lengths = torch.tensor([len(r) for r in rows], dtype=torch.long)
    ptr = torch.cat([torch.zeros(1, dtype=torch.long), torch.cumsum(lengths, 0)])
    idx = torch.tensor([i for r in rows for i in r], dtype=torch.long)
    return ptr.to(device), idx.to(device)


class VariantGraph:
    """Node lists and edge sets for one schema, shaped like `HeteroTrainingGraph`."""

    def __init__(self, schema, base, extra_nodes=None, extra_edges=None, purchase_times=None):
        self.schema = schema
        self.context, self.users, self.products = base.context, base.users, base.products
        if purchase_times is not None and set(purchase_times) != {
                (u, p) for u, items in base.context.all_rated_history.items() for p in items}:
            raise ValueError('purchase times must cover exactly the training pairs')
        self.purchase_times = purchase_times
        self.node_ids = {**base.node_ids, **(extra_nodes or {})}
        self.edges = {**base.edges, **(extra_edges or {})}
        if set(self.node_ids) != set(schema.node_types) or set(self.edges) != set(schema.relation_types):
            raise ValueError(f'graph does not match schema {schema.name}')
        self.node_to_idx = {t: {n: i for i, n in enumerate(ids)} for t, ids in self.node_ids.items()}


def _pairs(products, values, prefix):
    """Forward and reverse edge sets from `{product: values}`, warm products only."""
    forward = {(p, f'{prefix}{v}') for p in products for v in values.get(p, ())}
    return forward, {(d, s) for s, d in forward}


def build_variant_graph(schema, context, product_categories=None, product_brands=None, *,
                        kg_v2_brands=None, attributes=None, roles=None, purchase_times=None,
                        series=None, accessory_for=None, has_accessory=None):
    """The `VariantGraph` of `schema` for one condition's `TrainingContext`.

    `KG_V1` takes the KG-v1 categories and brands, `NO_METADATA` takes neither,
    `KG_V2_C` takes KG-v1 categories, `kg_v2_brands` (`{product: display name}`),
    `attributes` (`{product: ['field=value', ...]}`) and `roles`
    (`{product: (is_families, serves_families)}`).
    `KG_V3` additionally takes `series` (`{product: series_id}`), and the reciprocal
    accessory edges `accessory_for` and `has_accessory` (sets of `(src, dst)` pairs).
    They are treated as a reciprocal pair: `has_accessory` is the exact converse of
    `accessory_for`, avoiding double-reversal or duplicate edge counting.
    """
    if schema is NO_METADATA:
        if product_categories is not None or product_brands is not None:
            raise ValueError('the no-metadata graph takes no categories or brands')
        return VariantGraph(schema, build_hetero_graph(context), purchase_times=purchase_times)
    if schema is KG_V1:
        return VariantGraph(schema, build_hetero_graph(context, product_categories, product_brands),
                            purchase_times=purchase_times)
    if schema not in (KG_V2_C, KG_V3):
        raise ValueError(f'unknown schema {schema!r}')
    if product_brands is not None:
        raise ValueError(f'{schema.name} takes kg_v2_brands, not KG-v1 brands')
    brands = {p: f'b:{b}' for p, b in kg_v2_brands.items()}
    for b in set(brands.values()):
        validate_brand_id(b)
    base = build_hetero_graph(context, product_categories, brands)
    warm = base.products
    has_attr, attr_of = _pairs(warm, attributes or {}, 'a:')
    is_f, fam_of = _pairs(warm, {p: r[0] for p, r in (roles or {}).items()}, 'f:')
    serves, served = _pairs(warm, {p: r[1] for p, r in (roles or {}).items()}, 'f:')
    nodes = {'Attribute': sorted({a for _, a in has_attr}),
             'InstrumentFamily': sorted({f for _, f in is_f | serves})}
    edges = {'has_attribute': has_attr, 'attribute_of': attr_of, 'is_family': is_f,
             'family_of': fam_of, 'serves_family': serves, 'served_by': served}
    if schema is KG_V3:
        series_dict = {p: [s] if isinstance(s, str) else s for p, s in (series or {}).items()}
        in_ser, ser_cnt = _pairs(warm, series_dict, 's:')
        nodes['Series'] = sorted({s for _, s in in_ser})
        edges['in_series'] = in_ser
        edges['series_contains'] = ser_cnt

        acc_fwd = {(a, g) for a, g in (accessory_for or set()) if a in warm and g in warm}
        acc_bwd = {(g, a) for g, a in (has_accessory or set()) if g in warm and a in warm}
        if accessory_for is not None and has_accessory is not None:
            if acc_fwd != {(d, s) for s, d in acc_bwd}:
                raise ValueError('accessory_for and has_accessory must be exact inverses')
        elif accessory_for is not None:
            acc_bwd = {(d, s) for s, d in acc_fwd}
        elif has_accessory is not None:
            acc_fwd = {(d, s) for s, d in acc_bwd}
        edges['accessory_for'] = acc_fwd
        edges['has_accessory'] = acc_bwd
    return VariantGraph(schema, base, nodes, edges, purchase_times)


class SchemaHeteroGNN(nn.Module):
    """`VectorHeteroGNN` over a `GraphSchema`: same operator, losses and masking."""

    def __init__(self, graph: VariantGraph, init_seed: int, device, design: Design = Design(),
                 fact_penalty: Optional[float] = None, loss: RankingLoss = RankingLoss()):
        """`fact_penalty` adds that coefficient times the mean squared row norm of every fact
        table (every node table but User and Product) to each batch loss."""
        super().__init__()
        if loss != RankingLoss() and (design.scoring != 'user_vector' or fact_penalty is not None):
            raise ValueError('a non-BPR loss is defined only for user-vector scoring without the fact penalty')
        self.loss = loss
        self.graph = graph
        self.design = design
        schema = graph.schema
        self.fact_types = tuple(t for t in schema.node_types if t not in ('User', 'Product'))
        if fact_penalty is not None and not sum(len(graph.node_ids[t]) for t in self.fact_types):
            raise ValueError(f'{schema.name} has no fact rows to penalize')
        self.fact_penalty = fact_penalty
        self.node_types = schema.node_types
        self.relation_types = schema.relation_types
        self.incoming = {t: [r for r, (_, dst) in self.relation_types.items() if dst == t]
                         for t in self.node_types}
        self.n_products = len(graph.products)
        gen = torch.Generator(device='cpu').manual_seed(init_seed)
        for t in self.node_types:
            table = torch.normal(0.0, 0.1, size=(len(graph.node_ids[t]), EMBEDDING_DIM), generator=gen)
            if t == 'Product' and not design.product_ids:
                # Drawn and discarded, so every later table starts as in the design with IDs.
                setattr(self, PARAMETER_NAMES[t], nn.Parameter(torch.zeros_like(table).to(device),
                                                               requires_grad=False))
                continue
            setattr(self, PARAMETER_NAMES[t], nn.Parameter(table.to(device)))
        rel_w = {0: nn.ParameterDict(), 1: nn.ParameterDict()}
        for rel in self.relation_types:
            for layer in (0, 1):
                w = torch.empty(EMBEDDING_DIM, EMBEDDING_DIM, dtype=torch.float32)
                torch.nn.init.xavier_uniform_(w, gain=1.0, generator=gen)
                rel_w[layer][rel] = nn.Parameter(w.to(device))
        self_w = {0: nn.ParameterDict(), 1: nn.ParameterDict()}
        self_b = {0: nn.ParameterDict(), 1: nn.ParameterDict()}
        for t in self.node_types:
            for layer in (0, 1):
                w = torch.empty(EMBEDDING_DIM, EMBEDDING_DIM, dtype=torch.float32)
                torch.nn.init.xavier_uniform_(w, gain=1.0, generator=gen)
                self_w[layer][t] = nn.Parameter(w.to(device))
                self_b[layer][t] = nn.Parameter(torch.zeros(EMBEDDING_DIM, dtype=torch.float32, device=device))
        # Registration order matches VectorHeteroGNN, so Adam state lines up with it. Without
        # matrices they are still drawn above, so the ID embeddings start as in the frozen model.
        if design.matrices:
            self.relation_weights_l0, self.relation_weights_l1 = rel_w[0], rel_w[1]
            self.self_weights_l0, self.self_biases_l0 = self_w[0], self_b[0]
            self.self_weights_l1, self.self_biases_l1 = self_w[1], self_b[1]
        if design.attention:
            attn_gen = torch.Generator(device='cpu').manual_seed(init_seed)
            self.attention_l0, self.attention_l1 = nn.ParameterDict(), nn.ParameterDict()
            for layer in (0, 1):
                params = getattr(self, f'attention_l{layer}')
                for t in self.node_types:
                    if not self.incoming[t]:
                        continue
                    w = torch.empty(EMBEDDING_DIM, EMBEDDING_DIM, dtype=torch.float32)
                    torch.nn.init.xavier_uniform_(w, gain=1.0, generator=attn_gen)
                    params[f'{t}_w'] = nn.Parameter(w.to(device))
                    params[f'{t}_b'] = nn.Parameter(torch.zeros(EMBEDDING_DIM, device=device))
                    # Zero query: every score starts at 0, so the first weights are equal.
                    params[f'{t}_q'] = nn.Parameter(torch.zeros(EMBEDDING_DIM, device=device))
        if design.product_id_dropout is not None or design.fact_dropout is not None \
                or design.neighbour_cap is not None:
            # Its own stream, so the init draws and the trainer's streams are untouched.
            self.dropout_generator = torch.Generator(device='cpu').manual_seed(init_seed)
        if design.scoring == 'item_attention':
            # Its own generator, so every other table starts as in `no_matrices`.
            w = torch.empty(EMBEDDING_DIM, EMBEDDING_DIM, dtype=torch.float32)
            torch.nn.init.xavier_uniform_(w, gain=1.0, generator=torch.Generator(device='cpu').manual_seed(init_seed))
            self.history_attention = nn.Parameter(w.to(device))
        if design.scoring != 'user_vector':
            self.history_ptr, self.history_idx = history_csr(graph, device)
        for name, value in self.named_parameters():
            _check_finite(value.detach(), name)
        self.counts = {t: len(graph.node_ids[t]) for t in self.node_types}
        self.edges = {}
        for rel, (src_t, dst_t) in self.relation_types.items():
            s_map, d_map = graph.node_to_idx[src_t], graph.node_to_idx[dst_t]
            pairs = sorted((s_map[s], d_map[d]) for s, d in graph.edges[rel])
            self.edges[rel] = (torch.tensor([p[0] for p in pairs], dtype=torch.long, device=device),
                               torch.tensor([p[1] for p in pairs], dtype=torch.long, device=device))
        u_src, p_dst = self.edges['rated']
        p_src, u_dst = self.edges['rated_by']
        self.rated_keys = u_src * self.n_products + p_dst
        self.rated_by_keys = u_dst * self.n_products + p_src
        self.supervision = SupervisionIndex(graph.context, graph.users, graph.products, device)
        if design.user_facts:
            self.user_fact_entries = self._user_fact_entries()
        if design.time_rate is not None:
            if graph.purchase_times is None:
                raise ValueError('the time design needs the graph built with purchase times')
            users, products = graph.node_ids['User'], graph.node_ids['Product']
            self.rated_by_times = torch.tensor(
                [graph.purchase_times[(users[u], products[p])] for p, u in zip(p_src.tolist(), u_dst.tolist())],
                dtype=torch.long, device=device)

    def _user_fact_entries(self):
        """Per product-to-fact link type: (user, fact, purchase key), one row per purchase and fact."""
        users, products = self.edges['rated']
        out = {}
        for rel, (src_t, dst_t) in self.relation_types.items():
            if src_t != 'Product' or dst_t in ('User', 'Product') or not len(self.edges[rel][0]):
                continue
            src, dst = self.edges[rel]
            order = torch.argsort(src, stable=True)
            src, dst = src[order], dst[order]
            degree = torch.bincount(src, minlength=self.n_products)
            start = torch.cumsum(degree, 0) - degree
            k = degree.index_select(0, products)
            u = torch.repeat_interleave(users, k)
            p = torch.repeat_interleave(products, k)
            offset = torch.arange(len(u), device=u.device) - torch.repeat_interleave(torch.cumsum(k, 0) - k, k)
            out[rel] = (u, dst.index_select(0, start.index_select(0, p) + offset), u * self.n_products + p)
        return out

    def _user_fact_messages(self, h, mask_keys):
        """Sum over fact types of each type's mean, and how many types each user has."""
        total = torch.zeros_like(h['User'])
        types = torch.zeros(self.counts['User'], 1, device=total.device)
        for rel, (u, f, keys) in self.user_fact_entries.items():
            if mask_keys is not None:
                keep = self._kept(keys, mask_keys)
                u, f = u[keep], f[keep]
            count = torch.bincount(u, minlength=self.counts['User']).to(total.dtype).unsqueeze(1)
            sums = torch.zeros_like(total).index_add(0, u, h[self.relation_types[rel][1]].index_select(0, f))
            total = total + sums / count.clamp(min=1.0)
            types = types + (count > 0).to(total.dtype)
        return total, types

    def _kept(self, keys, mask_keys):
        return ~torch.isin(keys, mask_keys)

    def _masked_edges(self, mask_keys):
        if mask_keys is None:
            return self.edges
        edges = dict(self.edges)
        for rel, keys in (('rated', self.rated_keys), ('rated_by', self.rated_by_keys)):
            keep = self._kept(keys, mask_keys)
            src, dst = self.edges[rel]
            edges[rel] = (src[keep], dst[keep])
        return edges

    def user_link_weights(self, mask_keys=None):
        """Recency weights of the visible `rated_by` links, recomputed after masking."""
        users, times = self.edges['rated_by'][1], self.rated_by_times
        if mask_keys is not None:
            keep = self._kept(self.rated_by_keys, mask_keys)
            users, times = users[keep], times[keep]
        return recency_weights(users, times, self.design.time_rate)

    def forward(self, mask_keys: Optional[torch.Tensor] = None, record: Optional[dict] = None,
                product_keep: Optional[torch.Tensor] = None,
                fact_keep: Optional[Dict[str, torch.Tensor]] = None,
                sample_neighbours: bool = False) -> Dict[str, torch.Tensor]:
        """Node representations; with attention, `record` receives each layer's relation weights.

        `product_keep` (one 0 or 1 per product) multiplies the product ID rows before propagation."""
        edges = self._masked_edges(mask_keys)
        if fact_keep:
            edges = {rel: (src[fact_keep[rel]], dst[fact_keep[rel]]) if rel in fact_keep else (src, dst)
                     for rel, (src, dst) in edges.items()}
        if sample_neighbours:
            edges = {rel: capped_links(src, dst, self.counts[self.relation_types[rel][1]],
                                       self.design.neighbour_cap, self.dropout_generator)
                     for rel, (src, dst) in sorted(edges.items())}
        device = self.user_embeddings.device
        stats = {}
        for rel, (src, dst) in edges.items():
            count = torch.bincount(dst, minlength=self.counts[self.relation_types[rel][1]]).to(torch.float32)
            stats[rel] = (count.clamp(min=1.0).unsqueeze(1), (count > 0).to(torch.float32).unsqueeze(1))
        link_weights = {}
        if self.design.time_rate is not None:
            w = self.user_link_weights(mask_keys)
            dst = edges['rated_by'][1]
            total = torch.zeros(self.counts['User'], device=device).index_add(0, dst, w)
            stats['rated_by'] = (total.clamp(min=1.0).unsqueeze(1), stats['rated_by'][1])
            link_weights['rated_by'] = w.unsqueeze(1)
        active = {t: sum((stats[r][1] for r in self.incoming[t]),
                         torch.zeros(self.counts[t], 1, device=device)) for t in self.node_types}
        fact_active = {t: sum((stats[r][1] for r in self.incoming[t] if r not in PURCHASE_RELATIONS),
                              torch.zeros(self.counts[t], 1, device=device)) for t in self.node_types}
        fact_scale = {t: 1.0 for t in self.node_types}
        if self.design.fact_shrinkage is not None:
            k = self.design.fact_shrinkage
            for t in self.node_types:
                buyers = sum((torch.bincount(edges[r][1], minlength=self.counts[t]).to(torch.float32).unsqueeze(1)
                              for r in self.incoming[t] if r in PURCHASE_RELATIONS),
                             torch.zeros(self.counts[t], 1, device=device))
                fact_scale[t] = k / (k + buyers)
        h = {t: getattr(self, PARAMETER_NAMES[t]) for t in self.node_types}
        if product_keep is not None:
            h['Product'] = h['Product'] * product_keep
        if self.design.restart is not None:
            return self._restart_propagate(h, edges)
        layers = [h]
        matrices = self.design.matrices
        last = self.design.layers - 1
        for layer, relu in ((i, self.design.relu and i < last) for i in range(self.design.layers)):
            if matrices:
                rel_w = getattr(self, f'relation_weights_l{layer}')
                self_w = getattr(self, f'self_weights_l{layer}')
                self_b = getattr(self, f'self_biases_l{layer}')
            nxt = {}
            for t in self.node_types:
                if self.design.attention:
                    z = h[t] + self._attend(layer, t, h, edges, stats, record)
                    nxt[t] = F.relu(z) if relu else z
                    continue
                if self.design.link_attention:
                    z = h[t] + self._link_attend(t, h, edges, record, layer, mask_keys)
                    nxt[t] = F.relu(z) if relu else z
                    continue
                z = F.linear(h[t], self_w[t], self_b[t]) if matrices else h[t]
                messages = torch.zeros_like(z)
                purchases = torch.zeros_like(z)
                for rel in self.incoming[t]:
                    src, dst = edges[rel]
                    sent = h[self.relation_types[rel][0]].index_select(0, src)
                    if rel in link_weights:
                        sent = sent * link_weights[rel]
                    total = torch.zeros_like(z).index_add(0, dst, sent)
                    denom, is_active = stats[rel]
                    mean = (F.linear(total / denom, rel_w[rel]) if matrices else total / denom) * is_active
                    if self.design.buyers_full_weight and rel in PURCHASE_RELATIONS:
                        purchases = purchases + mean
                    else:
                        messages = messages + mean
                divisor = fact_active[t] if self.design.buyers_full_weight else active[t]
                if self.design.user_facts and t == 'User':
                    extra, types = self._user_fact_messages(h, mask_keys)
                    messages, divisor = messages + extra, divisor + types
                z = z + purchases + fact_scale[t] * messages / divisor.clamp(min=1.0)
                nxt[t] = F.relu(z) if relu else z
            h = nxt
            layers.append(h)
        if self.design.layer_mean:
            h = {t: torch.stack([layer[t] for layer in layers]).mean(dim=0) for t in self.node_types}
        for t in self.node_types:
            _check_finite(h[t], f'forward representation for {t}')
        return h

    def _restart_propagate(self, h, edges):
        """Idea A of docs/kg-gnn-v3-redesign.md. Counts come from `edges`, so they follow the masking.

        Per link type r, a link u -> v carries 1 / sqrt(d_r(u) d_r(v)). A node mixes its buyers'
        sum and the mean over its fact types of each type's sum in equal shares (with self-links,
        its own current vector takes an equal share too), and a missing group cedes its share."""
        device = h['User'].device
        operators, active = {}, {}
        for rel, (src, dst) in edges.items():
            src_t, dst_t = self.relation_types[rel]
            out_deg = torch.bincount(src, minlength=self.counts[src_t]).to(torch.float32)
            in_deg = torch.bincount(dst, minlength=self.counts[dst_t]).to(torch.float32)
            weight = torch.rsqrt(out_deg.index_select(0, src) * in_deg.index_select(0, dst))
            operators[rel] = torch.sparse_coo_tensor(torch.stack([dst, src]), weight,
                                                     (self.counts[dst_t], self.counts[src_t])).coalesce()
            active[rel] = (in_deg > 0).to(torch.float32).unsqueeze(1)
        shares = {}
        for t in self.node_types:
            zero = torch.zeros(self.counts[t], 1, device=device)
            buyers = sum((active[r] for r in self.incoming[t] if r in PURCHASE_RELATIONS), zero).clamp(max=1.0)
            fact_types = sum((active[r] for r in self.incoming[t] if r not in PURCHASE_RELATIONS), zero)
            facts = (fact_types > 0).to(torch.float32)
            own = 1.0 if self.design.self_links else 0.0
            total = own + buyers + facts
            # A node with no group and no self-link keeps only its restart term.
            total = torch.where(total > 0, total, torch.ones_like(total))
            shares[t] = (own / total, buyers / total, facts / total / fact_types.clamp(min=1.0))
        alpha = self.design.restart
        z = h
        for _ in range(self.design.layers):
            nxt = {}
            for t in self.node_types:
                own, buyers, facts = shares[t]
                mixed = own * z[t]
                for rel in self.incoming[t]:
                    sent = torch.sparse.mm(operators[rel], z[self.relation_types[rel][0]])
                    mixed = mixed + (buyers if rel in PURCHASE_RELATIONS else facts) * sent
                nxt[t] = (1.0 - alpha) * mixed + alpha * h[t]
            z = nxt
        for t in self.node_types:
            _check_finite(z[t], f'forward representation for {t}')
        return z

    def _link_attend(self, t, h, edges, record, layer, mask_keys=None):
        """Buyers' attention-weighted sum at full weight, plus the fact types' attention-weighted mix.

        With user facts, each of a user's (visible purchase, fact) types joins the fact mix as one more type."""
        target = h[t]
        purchases = torch.zeros_like(target)
        fact_rels, fact_msgs, fact_active = [], [], []
        for rel in self.incoming[t]:
            src, dst = edges[rel]
            sent = h[self.relation_types[rel][0]].index_select(0, src)
            score = (sent * target.index_select(0, dst)).sum(dim=1) * ATTENTION_SCALE
            weight = segment_softmax(score, dst, self.counts[t])
            message = torch.zeros_like(target).index_add(0, dst, sent * weight.unsqueeze(1))
            if rel in PURCHASE_RELATIONS:
                purchases = purchases + message
            else:
                fact_rels.append(rel)
                fact_msgs.append(message)
                fact_active.append(torch.bincount(dst, minlength=self.counts[t]) > 0)
        if self.design.user_facts and t == 'User':
            for rel, (u, f, keys) in self.user_fact_entries.items():
                if mask_keys is not None:
                    keep = self._kept(keys, mask_keys)
                    u, f = u[keep], f[keep]
                sent = h[self.relation_types[rel][1]].index_select(0, f)
                score = (sent * target.index_select(0, u)).sum(dim=1) * ATTENTION_SCALE
                weight = segment_softmax(score, u, self.counts[t])
                fact_rels.append(f'user_{rel}')
                fact_msgs.append(torch.zeros_like(target).index_add(0, u, sent * weight.unsqueeze(1)))
                fact_active.append(torch.bincount(u, minlength=self.counts[t]) > 0)
        if not fact_rels:
            return purchases
        msgs, active = torch.stack(fact_msgs), torch.stack(fact_active)
        scores = (msgs * target.unsqueeze(0)).sum(dim=2) * ATTENTION_SCALE
        scores = scores.masked_fill(~active, float('-inf')).masked_fill(~active.any(dim=0, keepdim=True), 0.0)
        weights = torch.softmax(scores, dim=0) * active
        if record is not None:
            record[(layer, t)] = (fact_rels, weights.detach())
        return purchases + (weights.unsqueeze(-1) * msgs).sum(dim=0)

    def _attend(self, layer, t, h, edges, stats, record):
        rels = self.incoming[t]
        if not rels:
            return torch.zeros_like(h[t])
        means, active = [], []
        for rel in rels:
            src, dst = edges[rel]
            total = torch.zeros_like(h[t]).index_add(0, dst, h[self.relation_types[rel][0]].index_select(0, src))
            denom, is_active = stats[rel]
            means.append(total / denom)
            active.append(is_active.squeeze(1) > 0)
        means, active = torch.stack(means), torch.stack(active)
        params = getattr(self, f'attention_l{layer}')
        scores = torch.tanh(F.linear(means, params[f'{t}_w'], params[f'{t}_b'])) @ params[f'{t}_q']
        none_active = ~active.any(dim=0, keepdim=True)
        scores = scores.masked_fill(~active, float('-inf')).masked_fill(none_active, 0.0)
        weights = torch.softmax(scores, dim=0) * active
        if record is not None:
            record[(layer, t)] = (rels, weights.detach())
        return (weights.unsqueeze(-1) * means).sum(dim=0)

    def attention_summary(self):
        """Mean learned relation weights per layer and node type, and for products by buyer count."""
        record = {}
        with torch.no_grad():
            self.forward(None, record=record)
        buyers = torch.bincount(self.edges['rated'][1], minlength=self.counts['Product']).cpu()
        summary = {}
        for (layer, t), (rels, weights) in sorted(record.items()):
            weights = weights.cpu()
            groups = {'all': weights.sum(dim=0) > 0}
            if t == 'Product':
                for lo, hi in BUYER_BUCKETS:
                    in_bucket = (buyers >= lo) & (buyers <= hi if hi is not None else True)
                    groups[f'{lo}+' if hi is None else f'{lo}-{hi}'] = groups['all'] & in_bucket
            summary.setdefault(f'layer_{layer}', {})[t] = {
                name: {'nodes': int(sel.sum()),
                       'mean_weight': {r: float(weights[i][sel].mean()) if sel.any() else None
                                       for i, r in enumerate(rels)}}
                for name, sel in groups.items()}
        return summary

    @property
    def scores_by_history(self):
        return self.design.scoring != 'user_vector'

    def representations(self):
        if self.scores_by_history:
            raise ValueError(f'{self.design.scoring} scoring has no user table; use score_users')
        h = self.forward(None)
        return scoring_tables(self.loss, h['User'], h['Product'])

    def _gather_history(self, users):
        """Every history entry of `users`: its position in `users` and its product index, grouped by user."""
        start = self.history_ptr.index_select(0, users)
        length = self.history_ptr.index_select(0, users + 1) - start
        segment = torch.repeat_interleave(torch.arange(len(users), device=users.device), length)
        first = (torch.cumsum(length, 0) - length).index_select(0, segment)
        offset = torch.arange(len(segment), device=users.device) - first
        return segment, self.history_idx.index_select(0, start.index_select(0, segment) + offset)

    def _pool(self, history, segment, n_segments, against):
        """Each segment's score per candidate column; `against` maps history vectors [E, d] to logits [E, K].

        Every segment must hold at least one entry. The segment maximum only shifts the
        exponent, so it is detached without changing the value or the gradient."""
        logits = against(history)
        key = against(history @ self.history_attention) if self.design.scoring == 'item_attention' else logits
        top = torch.zeros(n_segments, key.shape[1], device=key.device).scatter_reduce(
            0, segment.unsqueeze(1).expand_as(key), key.detach(), 'amax', include_self=False)
        weights = torch.exp(key - top.index_select(0, segment))
        total = torch.zeros_like(top).index_add(0, segment, weights)
        if self.design.scoring == 'item_softmax':
            count = torch.bincount(segment, minlength=n_segments).to(key.dtype).unsqueeze(1)
            return torch.log(total) + top - torch.log(count)
        return torch.zeros_like(top).index_add(0, segment, weights * logits) / total

    def score_users(self, user_indices, products=None, max_entries=SCORE_ENTRIES):
        """Scores [len(user_indices), n_products] of each user against every product, by its full history.

        `products` is an unmasked forward's Product table, computed here if not given. Users are
        scored in sub-chunks whose logit matrices hold at most `max_entries` values (or one user's
        history, if longer). A user without positive history scores 0 everywhere."""
        if products is None:
            products = self.forward(None)['Product']
        out = torch.zeros(len(user_indices), self.n_products, device=products.device)
        lengths = (self.history_ptr.index_select(0, user_indices + 1)
                   - self.history_ptr.index_select(0, user_indices)).tolist()
        per_chunk = max(1, max_entries // self.n_products)
        chunks, rows, used = [], [], 0
        for row, n in enumerate(lengths):
            if not n:
                continue
            if rows and used + n > per_chunk:
                chunks.append(rows)
                rows, used = [], 0
            rows.append(row)
            used += n
        if rows:
            chunks.append(rows)
        for rows in chunks:
            rows = torch.tensor(rows, dtype=torch.long, device=products.device)
            segment, items = self._gather_history(user_indices.index_select(0, rows))
            out[rows] = self._pool(products.index_select(0, items), segment, len(rows), lambda a: a @ products.T)
        return out

    def _history_batch_loss(self, products, users, positives, negatives):
        """BPR over pairs scored against the user's history minus the positive.

        Pairs left with no history are dropped from the loss and counted."""
        segment, items = self._gather_history(users)
        visible = items != positives.index_select(0, segment)
        segment, items = segment[visible], items[visible]
        has_history = torch.bincount(segment, minlength=len(users)) > 0
        kept = has_history.nonzero().squeeze(1)
        empty = torch.tensor(float(len(users) - len(kept)))
        if not len(kept):
            # No pair to rank: a zero loss that still reaches the product table.
            zero = products.sum() * 0.0
            return {'total_loss': zero, 'ranking_loss': zero, 'reg_loss': zero, 'empty_history_pairs': empty}
        segment = (torch.cumsum(has_history.long(), 0) - 1).index_select(0, segment)
        users, positives, negatives = (t.index_select(0, kept) for t in (users, positives, negatives))
        n = len(kept)
        segment = torch.cat([segment, segment + n])
        candidates = products.index_select(0, torch.cat([positives, negatives])).index_select(0, segment)
        history = products.index_select(0, torch.cat([items, items]))
        scores = self._pool(history, segment, 2 * n, lambda a: (a * candidates).sum(dim=-1, keepdim=True)).squeeze(1)
        loss = bpr_with_endpoint_penalty(scores[:n], scores[n:], self.user_embeddings, self.product_embeddings,
                                         users, positives, negatives)
        return {**loss, 'empty_history_pairs': empty}

    def compute_batch_loss(self, users, positives, negatives):
        self.supervision.check(users, positives, negatives)
        mask_keys = torch.unique(users * self.n_products + positives)
        keep = None
        if self.design.product_id_dropout is not None:
            draw = torch.rand(self.n_products, 1, generator=self.dropout_generator)
            keep = (draw >= self.design.product_id_dropout).to(torch.float32).to(self.product_embeddings.device)
        fact_keep = None
        if self.design.fact_dropout is not None:
            fact_keep = {rel: (torch.rand(len(src), generator=self.dropout_generator) >= self.design.fact_dropout)
                         .to(src.device) for rel, (src, _) in sorted(self.edges.items())
                         if rel not in PURCHASE_RELATIONS}
        h = self.forward(mask_keys, product_keep=keep, fact_keep=fact_keep,
                         sample_neighbours=self.design.neighbour_cap is not None)
        if self.scores_by_history:
            loss = self._history_batch_loss(h['Product'], users, positives, negatives)
        else:
            loss = ranking_loss(self.loss, h['User'].index_select(0, users), h['Product'], self.user_embeddings,
                                self.product_embeddings, users, positives, negatives, self.supervision)
        if self.fact_penalty is None:
            return loss
        rows = torch.cat([getattr(self, PARAMETER_NAMES[t]) for t in self.fact_types])
        penalty = self.fact_penalty * (rows ** 2).sum(dim=1).mean()
        return {**loss, 'total_loss': loss['total_loss'] + penalty, 'fact_penalty_loss': penalty}
