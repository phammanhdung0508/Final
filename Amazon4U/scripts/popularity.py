"""Popularity baseline: condition-positive training popularity, scored by the shared evaluator."""

import torch

from scripts.vectorized_evaluation import evaluate_scores


def evaluate_popularity(context, targets, *, chunk_users=256, validation_history=None):
    items = context.sorted_warm_items
    popularity = torch.tensor([float(context.popularity.get(p, 0)) for p in items], dtype=torch.float64)
    return evaluate_scores(context, items, lambda users: popularity.expand(len(users), -1), targets,
                           route_of=lambda u: ('non_personalized', None), chunk_users=chunk_users,
                           validation_history=validation_history)
