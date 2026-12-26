"""Serve the exact training-validated Task 1 readers and fixed calibration.

The two development checkpoints were fitted on 15,564 training triples.
The calibration used 830 other labeled training triples. No production
refitting takes place here. This preserves the checked class offsets.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from reader.classify import FIRST, VIEWS, Reader
from reader.duet import RECIPES, SOURCE_CACHE
from reader.windows import digest
from study.crossfit import save
from study.fit_author import rest
from study.passage_cache import INPUT
from study.score_transfer import POLICIES, matching
from verse.predict import infer, package, validate


def verified_weights(first, second, fusion, confirmation, policy):
    if policy not in POLICIES:
        raise ValueError("Unknown policy")
    checked = json.loads(confirmation.read_bytes())
    if (
        checked["part"] != "blind"
        or checked["task"] != 1
        or not checked["training_only"]
        or checked["source"] != INPUT["blind"]
        or checked["fusion"] != digest(fusion)
        or policy not in checked["as_deployed"]
    ):
        raise ValueError("Need matched historical confirmation")
    checkpoints = []
    for folder, recipe in zip((first, second), RECIPES, strict=True):
        file = folder / "checkpoint.json"
        meta = json.loads(file.read_bytes())
        options = meta["settings"]
        if (
            options["smoke"]
            or options["full"]
            or options["fit_triples"] != 15564
            or options["check_triples"] != 830
            or options["cache_sha256"] != SOURCE_CACHE
            or recipe != (options["length"], options["seed"])
            or digest(folder / "reader.safetensors") != meta["weights"]
        ):
            raise ValueError("Incorrect or changed development model")
        checkpoints.append(digest(file))
    weights = matching(json.loads(fusion.read_bytes()), checkpoints)[policy]
    return weights, {
        "task": 1,
        "policy": policy,
        "checkpoints": checkpoints,
        "calibration": digest(fusion),
        "confirmation": digest(confirmation),
        "inference_code": digest(Path(__file__)),
        "views": VIEWS,
        "weights": list(weights.weights),
        "offset": list(weights.offset),
        "fit_triples": 15564,
        "calibration_triples": 830,
        "external_api": False,
        "submitted": False,
    }


class VerifiedReader:
    def __init__(self, base, first, second, weights, device):
        self.weights = weights
        self.members = [
            Reader(base, path, device, development=True) if gain > 0 else None
            for path, gain in zip((first, second), weights.weights, strict=True)
        ]

    def predict(self, text):
        if not isinstance(text, str):
            raise TypeError("Provide one passage only")
        vectors = [
            member.scores(text) if member is not None else np.zeros(3)
            for member in self.members
        ]
        return int(self.weights.one(*vectors).argmax())


def prepare(
    base,
    first,
    second,
    fusion,
    confirmation,
    source,
    out,
    *,
    policy,
    phase,
    expected,
    device="cpu",
    limit=None,
):
    if (
        phase not in (1, 2)
        or (phase == 1 and expected != FIRST)
        or digest(source) != expected
    ):
        raise ValueError("Unrecognized official release")
    if limit is not None and (device != "cuda" or not 60 <= limit <= 85):
        raise ValueError("Invalid temperature setting")
    torch.set_num_threads(1)
    start = time.monotonic()
    weights, method = verified_weights(first, second, fusion, confirmation, policy)
    out.mkdir(exist_ok=False, parents=True)
    save(out / "method.json", method)
    engine = VerifiedReader(base, first, second, weights, device)
    n = 0

    def predict_one(text):
        nonlocal n
        if n % 12 == 0:
            rest(limit)
        label = engine.predict(text)
        n += 1
        if n % 500 == 0:
            print("serialized", n, flush=True)
        return label

    temp = out / "prediction.part"
    with temp.open("x", encoding="utf8", newline="\n") as stream:
        proof = infer(source, stream, predict_one, 1)
    validate(temp, 1, proof)
    if proof[0] != n or not n or (phase == 1 and n != 3000):
        raise ValueError("Incomplete prediction file")
    if (
        digest(source) != expected
        or verified_weights(first, second, fusion, confirmation, policy)[1] != method
    ):
        raise ValueError("Source or model changed during prediction")
    path = out / "prediction.json"
    temp.rename(path)
    archive = out / f"VerseProbe-Verified-T1-P{phase}.zip"
    predicted = package(path, archive)
    receipt = {
        **method,
        "phase": phase,
        "device": device,
        "rows": n,
        "archive": digest(archive),
        "prediction": predicted,
        "ordered_id_digest": proof[1],
        "input": expected,
        "seconds": round(time.monotonic() - start, 2),
    }
    save(out / "receipt.json", receipt)
    print("prepared locally", phase, n, receipt["archive"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "first", "second", "fusion", "confirmation", "source", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--policy", choices=POLICIES, required=True)
    cli.add_argument("--phase", choices=(1, 2), type=int, required=True)
    cli.add_argument("--expected", required=True)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    cli.add_argument("--limit", type=int)
    prepare(**vars(cli.parse_args()))
