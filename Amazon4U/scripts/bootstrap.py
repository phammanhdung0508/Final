"""Paired bootstrap over eligible users, shared by the validation runners."""

import torch


def paired_bootstrap(a, c, *, resamples, seed):
    """Mean per-user difference, `a` minus `c`, with a 95% percentile interval."""
    if a.keys() != c.keys():
        raise ValueError('attempt and control must rank the same eligible users')
    users = sorted(a)
    diff = torch.tensor([a[u] - c[u] for u in users], dtype=torch.float64)
    generator = torch.Generator().manual_seed(seed)
    means = []
    for start in range(0, resamples, 50):
        idx = torch.randint(len(users), (min(50, resamples - start), len(users)), generator=generator)
        means.append(diff[idx].mean(dim=1))
    means = torch.cat(means).sort().values
    return {'mean_difference': float(diff.mean()), 'ci95': [float(means[int(0.025 * resamples)]),
                                                             float(means[int(0.975 * resamples) - 1])],
            'users': len(users), 'resamples': resamples, 'seed': seed}
