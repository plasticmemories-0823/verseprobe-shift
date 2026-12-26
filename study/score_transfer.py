"""Assess a training-fitted reader fusion and its single-reader ablation."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from reader import calibration, reliability
from reader.classify import seal
from reader.duet import RECIPES
from reader.reliability import Fusion, crossfit, fit_fusion
from reader.windows import digest
from study import window_eval
from study.crossfit import save
from study.fit_author import report
from study.paired_f1 import paired_delta
from study.passage_cache import INPUT
from study.window_calibrate import load_scores

POLICIES = ("learned", "calibrated_first")


def code():
    root = Path(__file__).resolve().parents[1]
    return {
        **seal(root),
        "reader/reliability.py": digest(Path(reliability.__file__)),
        "reader/calibration.py": digest(Path(calibration.__file__)),
        "study/score_transfer.py": digest(Path(__file__)),
        "study/window_eval.py": digest(Path(window_eval.__file__)),
        "study/window_calibrate.py": digest(
            Path(__file__).with_name("window_calibrate.py")
        ),
        "study/paired_f1.py": digest(Path(__file__).with_name("paired_f1.py")),
    }


def fit_trial(first, second, y, groups, extra):
    models = {}
    scores = {}
    for name in POLICIES:
        single = name == "calibrated_first"
        models[name] = asdict(fit_fusion(first, second, y, single=single))
        scores[name] = crossfit(first, second, y, groups, single=single)
    a, b = extra
    held = {}
    folds = np.asarray([calibration.assignment(str(g)) for g in groups])
    for name in POLICIES:
        z = np.empty_like(first, dtype=np.float64)
        for fold in range(calibration.PARTS):
            check = folds == fold
            model = fit_fusion(
                first[~check],
                second[~check],
                y[~check],
                single=name == "calibrated_first",
            )
            for i in np.flatnonzero(check):
                z[i] = model.one(a[i], b[i])
        held[name] = z
    return models, scores, held


def compare(first, y, groups, scores):
    baseline = first.argmax(1)
    out = {"first_raw": report(y, baseline)}
    for name in POLICIES:
        predicted = scores[name].argmax(1)
        out[name] = {
            "metrics": report(y, predicted),
            "vs_first": paired_delta(groups, y, baseline, predicted),
        }
    out["using_second_reader"] = paired_delta(
        groups, y, scores["calibrated_first"].argmax(1), scores["learned"].argmax(1)
    )
    return out


def matching(receipt, checkpoints):
    if (
        receipt["task"] != 1
        or receipt["source_training_only"] != INPUT["dev"]
        or receipt["code"] != code()
        or receipt["checkpoints"] != checkpoints
        or receipt["recipes"] != [list(pair) for pair in RECIPES]
        or receipt["penalty"] != calibration.PENALTY
        or set(receipt["models"]) != set(POLICIES)
    ):
        raise ValueError("Expected the fitted development fusion")
    return {key: Fusion(**spec) for key, spec in receipt["models"].items()}


def run(lab, logits, dest, *, fixed=None):
    part = "dev" if fixed is None else "blind"
    trial = logits / "metrics.json"
    info = json.loads(trial.read_bytes())
    if (
        info["task"] != 1
        or info["part"] != part
        or info["source_training_only"] != INPUT[part]
        or info["code"] != digest(Path(window_eval.__file__))
        or info["inference_files"] != seal(Path(__file__).resolve().parents[1])
        or len(info["direct_text_checks"]) != 2
        or any(r["checked"] != 12 for r in info["direct_text_checks"])
    ):
        raise ValueError("Expected the audited training-only reader run")
    _, _, groups, y = window_eval.trial(lab / "token-1", part, lab / "work")
    first, second = load_scores(logits, "as_deployed", info, y)
    dest.mkdir(parents=True, exist_ok=False)
    result = {
        "task": 1,
        "part": part,
        "training_only": True,
        "source": INPUT[part],
        "trial": digest(trial),
        "direct_text_checks": info["direct_text_checks"],
    }
    if part == "dev":
        extra = load_scores(logits, "middle_only", info, y)
        models, scores, middle = fit_trial(first, second, y, groups, extra)
        fixed = dest / "fusion.json"
        data = {
            "task": 1,
            "source_training_only": INPUT[part],
            "checkpoints": info["checkpoints"],
            "recipes": [list(pair) for pair in RECIPES],
            "code": code(),
            "penalty": calibration.PENALTY,
            "models": models,
            "trial": digest(trial),
            "primary": "learned",
            "ablation": "calibrated_first",
        }
        save(fixed, data)
        result["middle_only"] = compare(extra[0], y, groups, middle)
    else:
        known = matching(json.loads(fixed.read_bytes()), info["checkpoints"])
        scores = {
            name: np.stack(
                [model.one(a, b) for a, b in zip(first, second, strict=True)]
            )
            for name, model in known.items()
        }
    result["fusion"] = digest(fixed)
    result["as_deployed"] = compare(first, y, groups, scores)
    save(dest / "metrics.json", result)
    for variant in ("as_deployed", "middle_only"):
        if variant in result:
            r = result[variant]
            print(
                variant,
                "baseline",
                r["first_raw"]["macro_f1"],
                "learned",
                r["learned"]["metrics"]["macro_f1"],
                "first calibrated",
                r["calibrated_first"]["metrics"]["macro_f1"],
                flush=True,
            )
            print("delta", r["learned"]["vs_first"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("lab", "logits", "dest"):
        cli.add_argument(k, type=Path)
    cli.add_argument("--fixed", type=Path)
    run(**vars(cli.parse_args()))
