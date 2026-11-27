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
from scripts.vectorized_models import SupervisionIndex, _check_finite, bpr_with_endpoint_penalty

EMBEDDING_DIM = 64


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

    def __post_init__(self):
        if self.attention and self.matrices:
            raise ValueError('attention is defined only for the no-matrices design')
        if self.time_rate is not None and (self.matrices or self.attention):
            raise ValueError('time is defined only for the no-matrices design without attention')


DESIGNS = {'frozen': Design(), 'no_matrices': Design(matrices=False),
           'no_matrices_no_relu': Design(matrices=False, relu=False),
           'lightgcn_like': Design(matrices=False, relu=False, layer_mean=True)}
# Kept apart from DESIGNS, whose tests require every design to change the no-metadata output;
# attention cannot, by construction (docs/attention-variant-plan.md).
ATTENTION_DESIGNS = {'no_matrices_attention': Design(matrices=False, attention=True)}
# Time KG + GNN (docs/time-gnn-plan.md): users take a recency-weighted mean of their products.
TIME_DESIGNS = {'no_matrices_time': Design(matrices=False, time_rate=0.5)}
ALL_DESIGNS = DESIGNS | ATTENTION_DESIGNS | TIME_DESIGNS
BUYER_BUCKETS = ((1, 2), (3, 9), (10, None))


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

    def __init__(self, graph: VariantGraph, init_seed: int, device, design: Design = Design()):
        super().__init__()
        self.graph = graph
        self.design = design
        schema = graph.schema
        self.node_types = schema.node_types
        self.relation_types = schema.relation_types
        self.incoming = {t: [r for r, (_, dst) in self.relation_types.items() if dst == t]
                         for t in self.node_types}
        self.n_products = len(graph.products)
        gen = torch.Generator(device='cpu').manual_seed(init_seed)
        for t in self.node_types:
            table = torch.normal(0.0, 0.1, size=(len(graph.node_ids[t]), EMBEDDING_DIM), generator=gen)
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
        if design.time_rate is not None:
            if graph.purchase_times is None:
                raise ValueError('the time design needs the graph built with purchase times')
            users, products = graph.node_ids['User'], graph.node_ids['Product']
            self.rated_by_times = torch.tensor(
                [graph.purchase_times[(users[u], products[p])] for p, u in zip(p_src.tolist(), u_dst.tolist())],
                dtype=torch.long, device=device)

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

    def forward(self, mask_keys: Optional[torch.Tensor] = None,
                record: Optional[dict] = None) -> Dict[str, torch.Tensor]:
        """Node representations; with attention, `record` receives each layer's relation weights."""
        edges = self._masked_edges(mask_keys)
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
        h = {t: getattr(self, PARAMETER_NAMES[t]) for t in self.node_types}
        layers = [h]
        matrices = self.design.matrices
        for layer, relu in ((0, self.design.relu), (1, False)):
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
                z = F.linear(h[t], self_w[t], self_b[t]) if matrices else h[t]
                messages = torch.zeros_like(z)
                for rel in self.incoming[t]:
                    src, dst = edges[rel]
                    sent = h[self.relation_types[rel][0]].index_select(0, src)
                    if rel in link_weights:
                        sent = sent * link_weights[rel]
                    total = torch.zeros_like(z).index_add(0, dst, sent)
                    denom, is_active = stats[rel]
                    mean = total / denom
                    messages = messages + (F.linear(mean, rel_w[rel]) if matrices else mean) * is_active
                z = z + messages / active[t].clamp(min=1.0)
                nxt[t] = F.relu(z) if relu else z
            h = nxt
            layers.append(h)
        if self.design.layer_mean:
            h = {t: torch.stack([layer[t] for layer in layers]).mean(dim=0) for t in self.node_types}
        for t in self.node_types:
            _check_finite(h[t], f'forward representation for {t}')
        return h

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

    def representations(self):
        h = self.forward(None)
        return h['User'], h['Product']

    def compute_batch_loss(self, users, positives, negatives):
        self.supervision.check(users, positives, negatives)
        mask_keys = torch.unique(users * self.n_products + positives)
        h = self.forward(mask_keys)
        u = h['User'].index_select(0, users)
        s_pos = (u * h['Product'].index_select(0, positives)).sum(dim=-1)
        s_neg = (u * h['Product'].index_select(0, negatives)).sum(dim=-1)
        return bpr_with_endpoint_penalty(s_pos, s_neg, self.user_embeddings,
                                         self.product_embeddings, users, positives, negatives)
