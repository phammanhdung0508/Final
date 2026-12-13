"""Score Fretline's existing demo shopper offline from the training split only."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import torch

from scripts.graph_check_run import LOSSES, load_model, variant_graph
from scripts.graph_variants import ALL_DESIGNS, SchemaHeteroGNN
from scripts.training_only_data import TrainingOnlyData, load_training_rows

ROOT = Path(__file__).resolve().parents[1] / 'data'
RUN = ROOT / 'reports/kg-gnn-v3-hillclimb-v1/runs/run-19'
DATASET = ROOT / 'reports/profiling-mi-v1/dataset-flat'
RUN19_SPEC = {
    'graph': 'kg_v3',
    'condition': 'all_ratings',
    'seed': 42,
    'design': 'buyers_full_weight',
    'loss': 'softmax_dot',
}
RUN19_SHA256 = '1fa9171d2ebaae51b350f30d2048f635c40a9d0f58b46f9f86465d5473321058'


def _sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def score_demo():
    record = json.loads((RUN / 'record.json').read_text())
    spec = record['spec']
    if any(spec.get(key) != value for key, value in RUN19_SPEC.items()):
        raise ValueError('Unexpected Fretline checkpoint recipe')
    if record.get('run') != 19:
        raise ValueError('Unexpected Fretline checkpoint run')
    if spec.get('dataset_manifest_sha256') is None:
        raise ValueError('Run-19 record does not pin a training dataset manifest')
    digest = _sha256(RUN / 'best_model.pt')
    if digest != RUN19_SHA256:
        raise ValueError('Unexpected Fretline checkpoint checksum')
    saved = load_model(RUN / 'best_model.pt', digest)
    train = load_training_rows(DATASET, spec['dataset_manifest_sha256'])
    data = TrainingOnlyData(train)
    design = ALL_DESIGNS[spec['design']]
    graph = variant_graph(
        data,
        spec['graph'],
        spec['condition'],
        ROOT / 'processed/kg-v3-graph-mi-v8',
        spec['graph_facts_manifest_sha256'],
        manifest_sha256=spec['dataset_manifest_sha256'],
        with_times=design.time_rate is not None,
    )
    model = SchemaHeteroGNN(
        graph,
        spec['seed'],
        torch.device('cpu'),
        design,
        loss=LOSSES[spec['loss']],
    )
    model.eval()
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            parameter.copy_(saved['parameters'][name])
        users, items = model.representations()
        shopper_counts = Counter(user for user, _, _, _ in train)
        popularity = Counter(asin for _, asin, _, _ in train)
        shopper = min(shopper_counts, key=lambda user: (-shopper_counts[user], user))
        user_index = list(graph.users).index(shopper)
        scores = dict(zip(graph.products, (users[user_index] @ items.T).tolist(), strict=True))
    if set(scores) != set(popularity) or not all(map(math.isfinite, scores.values())):
        raise ValueError('Checkpoint must score the complete training product pool finitely')
    history = [
        {'parent_asin': asin, 'timestamp_ms': timestamp}
        for user, asin, _, timestamp in train if user == shopper
    ]
    owned = {item['parent_asin'] for item in history}
    ranked = sorted(scores.keys() - owned, key=lambda asin: (-scores[asin], asin))
    popularity_ranked = sorted(popularity, key=lambda asin: (-popularity[asin], asin))
    popular = popularity_ranked[:8]
    return {
        'rule': 'Most training interactions, ties by user_id',
        'model': {
            'run': 19,
            'spec': {key: spec[key] for key in RUN19_SPEC},
            'sha256': digest,
            'checkpointEpoch': saved['epoch'],
        },
        'pool': {'scoredProducts': len(scores)},
        'history': history,
        'rankedProductIds': ranked,
        'popularityProductIds': popularity_ranked,
        'kgGnnTop': [{'parent_asin': asin} for asin in ranked[:8]],
        'popularityTop': [{'parent_asin': asin} for asin in popular],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists')
    report = score_demo()
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=1)


if __name__ == '__main__':
    main()
