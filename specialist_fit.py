"""Calibration and paired comparisons on organizer-labeled training passages."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from reader.calibration import PARTS, PENALTY, assignment
from reader.reliability import Fusion, fit_fusion
from specialist import adjust
from study.fit_author import report
from study.paired_f1 import paired_delta


CONDITIONS = ("as_deployed", "middle_only", "typography")


def decision(scores, margin, coef):
    if scores.shape != (len(margin), 3):
        raise ValueError("Misaligned scores")
    return np.asarray([adjust(score, m, coef) for score, m in zip(scores, margin, strict=True)])


def logit_pair(x, fit):
    if x.ndim != 3 or x.shape[1:] != (2,3) or not np.isfinite(x).all():
        raise ValueError("Expected paired three-way logits")
    return np.asarray([fit.one(*v) for v in x])


def fit_conditional(triple, margin, labels, *, control=False):
    y = np.asarray(labels)
    if (
        y.ndim != 1 or y.dtype.kind not in "iu" or set(y) != {0,1,2}
        or triple.shape != (len(y),3) or margin.shape != y.shape
        or not np.isfinite(triple).all() or not np.isfinite(margin).all()
    ):
        raise ValueError("Expected three-class training labels and one extra margin per text")
    use = y != 1
    x = np.column_stack((triple[:,2]-triple[:,0], margin, np.ones(len(y))))[use]
    target = (y[use]==2).astype(float)
    prior = np.asarray([1.,0.,0.])
    def objective(u):
        z=x @ u
        dev=u-prior
        loss=np.mean(np.logaddexp(0,z) - target*z) + 0.5*PENALTY*(dev @ dev)
        return loss, (x.T@(expit(z)-target))/len(z) + PENALTY*dev
    result = minimize(
        objective,prior.copy(),method="L-BFGS-B",jac=True,
        bounds=[(0,4),(0,0 if control else 4),(None,None)],
        options={"gtol":1e-9,"ftol":1e-12,"maxiter":250},
    )
    if not result.success or not np.isfinite(result.x).all() or result.x[:2].sum() < 0.1:
        raise ValueError("Conditional calibration failed")
    return result.x.tolist()


def estimate(x, margin, y):
    fused = fit_fusion(x[:,0], x[:,1], y)
    scores = logit_pair(x, fused)
    return {
        "pair": asdict(fused),
        "control": fit_conditional(scores, margin, y, control=True),
        "candidate": fit_conditional(scores, margin, y),
    }


def decisions(x, margin, fit):
    score = logit_pair(x, Fusion(**fit["pair"]))
    base = score.argmax(1)
    control = decision(score, margin, fit["control"])
    candidate = decision(score, margin, fit["candidate"])
    if not (
        np.array_equal(candidate==1,base==1)
        and np.array_equal(control==1,base==1)
    ):
        raise ValueError("A model changed the generated class")
    return np.column_stack((base,control,candidate))


def cross_calibrate(impressions, y, groups):
    """Fit every coefficient on clean, component-disjoint complements."""
    g = np.asarray(groups)
    labels = np.asarray(y)
    if g.shape != labels.shape or labels.ndim != 1:
        raise ValueError("Misaligned group vector")
    where = np.asarray([assignment(str(k)) for k in g])
    x, m = impressions["as_deployed"]
    out = {k:np.full((len(y),3),-1,dtype=np.int64) for k in impressions}
    fits = []
    for i in range(PARTS):
        score = where == i
        train = ~score
        if not score.any() or set(g[score]) & set(g[train]):
            raise ValueError("Missing or leaking cross-calibration fold")
        fit = estimate(x[train], m[train], labels[train])
        fits.append(fit)
        for k,(a,b) in impressions.items():
            out[k][score] = decisions(a[score], b[score], fit)
    if any((entry < 0).any() for entry in out.values()):
        raise ValueError("Unscored rows")
    return out, fits


def comparison(y, g, predictions):
    base, control, candidate = predictions.T
    return {
        "baseline": report(y,base),
        "binary_control": report(y,control),
        "candidate": report(y,candidate),
        "vs_frozen_pair": paired_delta(g,y,base,candidate),
        "vs_binary_control": paired_delta(g,y,control,candidate),
    }


def summarize(y, g, original_length, result):
    if set(result)!=set(CONDITIONS):
        raise ValueError("Missing required conditions")
    if len(y)!=3*len(original_length) or not np.array_equal(y,np.arange(len(y))%3):
        raise ValueError("Need complete, ordered triples")
    summary={}
    for name in CONDITIONS:
        p=result[name]
        condition = comparison(y,g,p)
        bins={}
        for key,lo,hi in (("lt512",0,512),("512-895",512,896),("ge896",896,np.inf)):
            use=np.repeat((original_length>=lo)&(original_length<hi),3)
            if use.sum()<6:
                raise ValueError("Not enough groups in a length bin")
            bins[key] = comparison(y[use],g[use],p[use])
        condition["by_source_length"] = bins
        summary[name] = condition
    return summary


def gate(summary, *, historical=False):
    diffs = {k:summary[k]["vs_frozen_pair"]["difference"] for k in CONDITIONS}
    avg_shift=(diffs["middle_only"]+diffs["typography"])/2
    floor = min(summary[k]["candidate"]["macro_f1"] for k in CONDITIONS) - min(
        summary[k]["baseline"]["macro_f1"] for k in CONDITIONS)
    main=summary["as_deployed"]
    if historical:
        checks={
            "positive_paired_lower_bound": main["vs_frozen_pair"]["fixed_fit_interval_95"][0] > 0.,
            "better_worst": floor>0,
            "average_shift_gain":avg_shift>0,
            "limited_downside":min(diffs.values())>=-0.001,
        }
    else:
        checks={
            "clean_gain": diffs["as_deployed"]>=0.001,
            "beats_control":main["vs_binary_control"]["difference"]>0,
            "average_shift_gain":avg_shift>=0.001,
            "better_worst":floor>0,
            "limited_downside":min(diffs["middle_only"],diffs["typography"])>=-0.002,
        }
    return {"passed":all(checks.values()),"checks":checks,"deltas":diffs,"average_shift_delta":avg_shift,
            "worst_delta":floor}
