"""Compare fixed predictors by resampling complete training source groups."""

import numpy as np


def macro(confusion, *, balanced=False):
    matrix = np.asarray(confusion, dtype=float)
    if balanced:
        matrix = matrix / matrix.sum(axis=-1, keepdims=True)
    twice_hits = 2 * matrix.diagonal(axis1=-1, axis2=-2)
    return (twice_hits / (matrix.sum(-2) + matrix.sum(-1))).mean(axis=-1)


def paired_delta(
    groups, truth, baseline, candidate, *, balanced=False, seed=7519, blocks=64
):
    """Return a paired interval; predictions are fixed and not refit per draw."""
    y, a, b = (np.asarray(x) for x in (truth, baseline, candidate))
    sources = np.asarray(groups)
    if (
        sources.ndim != 1
        or not len(y)
        or any(v.shape != sources.shape or v.dtype.kind not in "iu" for v in (y, a, b))
    ):
        raise ValueError("Expected groups and three aligned integer label vectors")
    k = len(set(y))
    if (
        k not in (2, 3)
        or set(y) != set(range(k))
        or any(p.min() < 0 or p.max() >= k for p in (a, b))
    ):
        raise ValueError("Unexpected label")
    unique, inverse = np.unique(sources, return_inverse=True)
    n = len(unique)
    cells = np.zeros((n, 2, k, k), dtype=np.int32)
    for j, labels in enumerate((a, b)):
        np.add.at(cells[:, j], (inverse, y, labels), 1)
    if not (cells.sum(-1) > 0).all() or n < 2 or blocks < 1:
        raise ValueError("Need at least two complete source groups")
    observed = macro(cells.sum(axis=0), balanced=balanced)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(blocks):
        index = rng.integers(0, n, size=(32, n))
        sample = macro(cells[index].sum(axis=1), balanced=balanced)
        draws.extend(sample[:, 1] - sample[:, 0])
    return {
        "groups": n,
        "rows": len(y),
        "baseline": float(observed[0]),
        "candidate": float(observed[1]),
        "difference": float(observed[1] - observed[0]),
        "fixed_fit_interval_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        "agreement": float(np.mean(a == b)),
        "lost": int(((a == y) & (b != y)).sum()),
        "gained": int(((a != y) & (b == y)).sum()),
        "balanced": balanced,
        "replicates": len(draws),
        "seed": seed,
    }
