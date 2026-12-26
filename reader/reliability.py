"""Convex fusion of document-level training scores, independent at inference."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from reader.calibration import PARTS, PENALTY, assignment, calibrated, fit_offset


@dataclass(frozen=True)
class Fusion:
    weights: tuple[float, float]
    offset: tuple[float, float, float]

    def __post_init__(self):
        w = np.asarray(self.weights, dtype=float)
        if (
            w.shape != (2,)
            or not np.isfinite(w).all()
            or (w < 0).any()
            or not np.isclose(w.sum(), 1, rtol=0, atol=1e-8)
        ):
            raise ValueError("Expected a convex pair of weights")
        calibrated(np.zeros(3), self.offset)

    def one(self, first, second):
        scores = np.asarray([first, second], dtype=float)
        if scores.shape != (2, 3) or not np.isfinite(scores).all():
            raise ValueError("Pass exactly two logit vectors for the same passage")
        return calibrated(np.asarray(self.weights) @ scores, self.offset)


def fit_fusion(first, second, labels, *, single=False):
    """Positive scales and zero-sum bias with shrinkage towards equal weighting."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp, softmax

    y = np.asarray(labels)
    a = np.asarray(first, dtype=float)
    b = np.asarray(second, dtype=float)
    if (
        y.ndim != 1
        or y.dtype.kind not in "iu"
        or set(y) != {0, 1, 2}
        or a.shape != (len(y), 3)
        or b.shape != a.shape
        or not np.isfinite(a).all()
        or not np.isfinite(b).all()
    ):
        raise ValueError("Expected aligned, labeled training logits")
    if single:
        return Fusion((1.0, 0.0), tuple(fit_offset(a, y).tolist()))
    x = np.stack((a, b), axis=1)
    x -= x.mean(axis=-1, keepdims=True)
    target = np.eye(3)[y]
    prior = np.array([0.5, 0.5, 0.0, 0.0, 0.0])

    def objective(theta):
        z = np.einsum("njk,j->nk", x, theta[:2]) + theta[2:]
        err = softmax(z, axis=1) - target
        gradient = np.r_[np.einsum("njk,nk->j", x, err) / len(y), err.mean(axis=0)]
        nll = (logsumexp(z, axis=1) - z[np.arange(len(y)), y]).mean()
        d = theta - prior
        return nll + 0.5 * PENALTY * (d @ d), gradient + PENALTY * d

    result = minimize(
        objective,
        prior.copy(),
        jac=True,
        method="L-BFGS-B",
        bounds=[(0, 4), (0, 4)] + [(None, None)] * 3,
        options={"gtol": 1e-9, "ftol": 1e-12, "maxiter": 250},
    )
    scales = result.x[:2]
    gain = scales.sum()
    if not result.success or gain < 0.1:
        raise ValueError("Both predictors lost support")
    bias = result.x[2:] / gain
    return Fusion(tuple((scales / gain).tolist()), tuple((bias - bias.mean()).tolist()))


def crossfit(first, second, labels, groups, *, single=False):
    y, g = np.asarray(labels), np.asarray(groups)
    if y.shape != g.shape or y.ndim != 1 or not len(y):
        raise ValueError("Misaligned groups")
    splits = np.asarray([assignment(str(group)) for group in g])
    output = np.empty((len(y), 3), dtype=np.float64)
    for fold in range(PARTS):
        check = splits == fold
        if not check.any() or not set(g[check]).isdisjoint(set(g[~check])):
            raise ValueError("Invalid component split")
        model = fit_fusion(first[~check], second[~check], y[~check], single=single)
        for i in np.flatnonzero(check):
            output[i] = model.one(first[i], second[i])
    return output
