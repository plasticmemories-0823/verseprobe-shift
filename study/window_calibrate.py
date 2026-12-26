"""Estimate one fixed training-side Task 1 correction and check source stability."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reader import calibration
from reader.classify import seal
from reader.duet import RECIPES
from reader.windows import digest
from study import window_eval
from study.crossfit import save
from study.fit_author import report
from study.paired_f1 import paired_delta
from study.passage_cache import INPUT


def load_scores(logits, name, manifest, labels):
    npz = logits / f"{name}.npz"
    if digest(npz) != manifest["logits"][name]:
        raise ValueError("Changed reader prediction")
    with np.load(npz, allow_pickle=False) as data:
        a, b = data["first"], data["second"]
    if (
        a.shape != (len(labels), 3)
        or a.shape != b.shape
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("Wrong training-side logits")
    return a, b


def summarize(y, groups, a, b, offsets):
    blend = 0.5 * (a + b)
    adjusted = (blend + offsets).argmax(axis=1)
    first = a.argmax(axis=1)
    raw = blend.argmax(axis=1)
    return {
        "first": report(y, first),
        "second": report(y, b.argmax(axis=1)),
        "blend": report(y, raw),
        "corrected": report(y, adjusted),
        "raw_vs_first": paired_delta(groups, y, first, raw),
        "adjusted_vs_first": paired_delta(groups, y, first, adjusted),
        "adjusted_vs_raw": paired_delta(groups, y, raw, adjusted),
    }


def length_breakdown(tokens, ids, y, a, b, offsets):
    """Training-only diagnostic stratified by original length, never an input."""
    if not np.array_equal(y, np.arange(len(y)) % 3):
        raise ValueError("Expected intact training triples")
    sizes = np.repeat([len(tokens.read(i)) for i in ids[::3]], 3)
    blended = 0.5 * (a + b)
    values = (
        ("first", a),
        ("second", b),
        ("blend", blended),
        ("corrected", blended + offsets),
    )
    result = {}
    for name, mask in (
        ("up_to_286", sizes <= 286),
        ("287_to_382", (sizes > 286) & (sizes <= 382)),
        ("383_to_768", (sizes > 382) & (sizes <= 768)),
        ("over_768", sizes > 768),
    ):
        if not mask.any():
            continue
        result[name] = {"triples": int(mask.sum() // 3)}
        for key, z in values:
            result[name][key] = report(y[mask], z[mask].argmax(axis=1))["macro_f1"]
    return result


def evaluate(lab, logits, dest, *, fixed=None):
    part = "dev" if fixed is None else "blind"
    trial = logits / "metrics.json"
    manifest = json.loads(trial.read_bytes())
    if (
        manifest["part"] != part
        or manifest["task"] != 1
        or manifest["source_training_only"] != INPUT[part]
        or manifest["code"] != digest(Path(window_eval.__file__))
        or manifest["inference_files"] != seal(Path(__file__).resolve().parents[1])
    ):
        raise ValueError("Use matched Task 1 training-only logits")
    tokens, ids, groups, y = window_eval.trial(lab / "token-1", part, lab / "work")
    a, b = load_scores(logits, "as_deployed", manifest, y)
    code = digest(Path(calibration.__file__))
    recipes = [list(pair) for pair in RECIPES]
    dest.mkdir(parents=True, exist_ok=False)
    if part == "dev":
        blend = 0.5 * (a + b)
        offsets = calibration.held_offsets(blend, y, groups)
        frozen = {
            "task": 1,
            "part": part,
            "source_training_only": INPUT[part],
            "recipes": recipes,
            "checkpoints": manifest["checkpoints"],
            "calibrator": code,
            "penalty": calibration.PENALTY,
            "offset": calibration.fit_offset(blend, y).tolist(),
            "trial": digest(trial),
            "code": digest(Path(__file__)),
        }
        fixed = dest / "correction.json"
        save(fixed, frozen)
    else:
        frozen = json.loads(fixed.read_bytes())
        if (
            frozen["part"] != "dev"
            or frozen["task"] != 1
            or frozen["source_training_only"] != INPUT["dev"]
            or frozen["checkpoints"] != manifest["checkpoints"]
            or frozen["calibrator"] != code
            or frozen["penalty"] != calibration.PENALTY
            or frozen["recipes"] != recipes
            or frozen["code"] != digest(Path(__file__))
        ):
            raise ValueError("Use the pre-fitted development correction")
        offsets = calibration.calibrated(np.zeros(3), frozen["offset"])
    result = {
        "part": part,
        "task": 1,
        "training_only": True,
        "source": INPUT[part],
        "correction": digest(fixed),
        "trial": digest(trial),
        "correction_protocol": "five-fold source-disjoint"
        if part == "dev"
        else "previously fitted on development",
        "as_deployed": summarize(y, groups, a, b, offsets),
        "by_training_original_length": length_breakdown(tokens, ids, y, a, b, offsets),
    }
    if part == "dev":
        a2, b2 = load_scores(logits, "middle_only", manifest, y)
        result["middle_only"] = summarize(y, groups, a2, b2, offsets)
    save(dest / "metrics.json", result)
    for key in ("as_deployed", "middle_only"):
        if key in result:
            print(
                key,
                {
                    k: result[key][k]["macro_f1"]
                    for k in ("first", "second", "blend", "corrected")
                },
                flush=True,
            )
            print("vs first", result[key]["adjusted_vs_first"], flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "logits", "dest"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--fixed", type=Path)
    evaluate(**vars(cli.parse_args()))
