"""Task 1 calibration on labeled training-side predictions only.

One scalar gain and three centered biases are fitted by regularized NLL. For
classification the gain is positive, so only three fixed offsets are needed.
No class frequencies, labels or other passages enter production inference.
"""

from __future__ import annotations

import hashlib

import numpy as np

PENALTY = 0.0025
PARTS = 5


def fit_offset(logits, labels):
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    x, y = np.asarray(logits, dtype=np.float64), np.asarray(labels)
    if (
        y.ndim != 1
        or y.dtype.kind not in "iu"
        or x.shape != (len(y), 3)
        or not np.isfinite(x).all()
        or set(y) != {0, 1, 2}
    ):
        raise ValueError("Expected finite reader logits and three training labels")
    x = x - x.mean(axis=1, keepdims=True)
    n = len(y)
    target = np.eye(3)[y]
    prior = np.array([1.0, 0.0, 0.0, 0.0])

    def objective(theta):
        z = x * theta[0] + theta[1:]
        residual = softmax(z, axis=1) - target
        dev = theta - prior
        loss = (logsumexp(z, axis=1) - z[np.arange(n), y]).mean()
        grad = np.r_[(residual * x).sum(axis=1).mean(), residual.mean(axis=0)]
        return loss + 0.5 * PENALTY * (dev @ dev), grad + PENALTY * dev

    result = minimize(
        objective,
        prior.copy(),
        method="L-BFGS-B",
        bounds=[(0.3, 4.0), (None, None), (None, None), (None, None)],
        jac=True,
        options={"gtol": 1e-9, "ftol": 1e-12, "maxiter": 250},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError("Bias calibration did not converge")
    shift = result.x[1:] / result.x[0]
    return shift - shift.mean()


def assignment(group):
    if not isinstance(group, str) or not group:
        raise ValueError("Expected a training source key")
    h = hashlib.sha256(("reader-calibration/" + group).encode()).digest()
    return int.from_bytes(h[:4], "little") % PARTS


def held_offsets(logits, labels, groups):
    """Every returned row is calibrated without its source component."""
    y = np.asarray(labels)
    g = np.asarray(groups)
    if g.shape != y.shape or g.ndim != 1:
        raise ValueError("Misaligned training groups")
    splits = np.asarray([assignment(str(k)) for k in g])
    if len(set(splits)) != PARTS:
        raise ValueError("Missing calibration fold")
    output = np.empty((len(y), 3), dtype=np.float64)
    for split in range(PARTS):
        check = splits == split
        if not set(g[check]).isdisjoint(set(g[~check])):
            raise ValueError("A source component crossed calibration partitions")
        output[check] = fit_offset(np.asarray(logits)[~check], y[~check])
    return output


def calibrated(scores, offset):
    a, b = np.asarray(scores, dtype=float), np.asarray(offset, dtype=float)
    if (
        a.shape != (3,)
        or b.shape != (3,)
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
        or abs(b.sum()) > 1e-8
    ):
        raise ValueError("One finite vector and one centered offset required")
    return a + b
