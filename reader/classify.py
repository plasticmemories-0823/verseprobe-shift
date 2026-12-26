"""Reproducible single-passage prediction for the multilingual task."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from reader.encoder import amp, load
from reader.windows import REVISION, Input, digest, padded, view
from study.crossfit import save
from study.fit_author import rest
from verse.predict import infer, package, validate

# Three crops of exactly one document. All weights are fixed, even for short
# passages. No language, title key, document ID or neighbour joins the input.
VIEWS = (("ends", 0.48), ("thirds", 0.27), ("center", 0.25))
FIRST = "be880a3f5bc35b39d9d97018a7ccea9cbdb8b909dcfd1a8c6d7ee9499b72bf79"


def score_views(tokens, width):
    return padded([view(tokens, width, k) for k, _ in VIEWS])


def combine(logits):
    x = np.asarray(logits, dtype=np.float64)
    if x.shape != (len(VIEWS), 3) or not np.isfinite(x).all():
        raise ValueError("Expected three finite class scores for every view")
    return np.array([w for _, w in VIEWS]) @ x


class Reader:
    def __init__(self, base, weights, device, *, development=False):
        info = json.loads((weights / "checkpoint.json").read_bytes())
        p = info["settings"]
        if (
            p["backbone_revision"] != REVISION
            or p["smoke"]
            or not (development or p["full"])
        ):
            raise ValueError("Expected a complete training run")
        checkpoint = weights / "reader.safetensors"
        if digest(checkpoint) != info["weights"]:
            raise ValueError("Reader digest mismatch")
        self.device = torch.device(device)
        self.width = p["length"]
        self.tokenize = Input(base)
        self.net = (
            load(base, frozen=p["freeze"], trained=checkpoint).to(self.device).eval()
        )

    @torch.inference_mode()
    def scores(self, text: str):
        if not isinstance(text, str):
            raise TypeError("Pass one text string")
        ids = torch.as_tensor(
            score_views(self.tokenize(text), self.width), device=self.device
        )
        with amp(self.device):
            outputs = self.net(ids)
        return combine(outputs.cpu().numpy())

    def predict(self, text: str) -> int:
        return int(np.argmax(self.scores(text)))


def seal(path):
    return {
        f"{p.parent.name}/{p.name}": digest(p)
        for p in (
            path / "reader/encoder.py",
            path / "reader/windows.py",
            path / "reader/classify.py",
            path / "verse/predict.py",
            path / "verse/records.py",
            path / "study/fit_author.py",
            path / "study/passage_cache.py",
        )
    }


def predict_one(
    *, model, source, weights, phase, expected, out, device="cpu", limit=None
):
    if phase not in (1, 2) or (phase == 1 and expected != FIRST):
        raise ValueError("Unrecognized evaluation phase")
    if limit and (device != "cuda" or not 60 <= limit <= 85):
        raise ValueError("Bad thermal cap")
    if digest(source) != expected:
        raise ValueError("Input does not match its release")
    torch.set_num_threads(2)
    out.mkdir(parents=True, exist_ok=False)
    ckpt = digest(weights / "checkpoint.json")
    code = seal(Path(__file__).resolve().parents[1])
    manifest = {
        "contest": "COLING 2027 AIGCTrustDetect",
        "task": 1,
        "phase": phase,
        "evaluation_file_sha256": expected,
        "backbone_revision": REVISION,
        "checkpoint_sha256": ckpt,
        "source_files": code,
        "views": VIEWS,
        "external_api": False,
        "input_contract": "one text, no metadata, no inter-document state",
        "device": device,
    }
    save(out / "method.json", manifest)
    started = time.monotonic()
    reader = Reader(model, weights, device)
    issued = 0

    def call(text):
        nonlocal issued
        if issued % 24 == 0:
            rest(limit)
        # Only this document reaches the model. The counter schedules cooling.
        label = reader.predict(text)
        issued += 1
        if issued % 500 == 0:
            print("serialized", issued, flush=True)
        return label

    temp = out / "prediction.part"
    with temp.open("x", encoding="utf8", newline="\n") as f:
        proof = infer(source, f, call, 1)
    validate(temp, 1, proof)
    if proof[0] != issued or (phase == 1 and issued != 3000):
        raise ValueError("Incomplete prediction file")
    if (
        digest(source) != expected
        or digest(weights / "checkpoint.json") != ckpt
        or code != seal(Path(__file__).resolve().parents[1])
    ):
        raise ValueError("Experiment changed during inference")
    path = out / "prediction.json"
    temp.rename(path)
    dest = out / f"VerseProbe-Reader-T1-P{phase}.zip"
    pred = package(path, dest)
    receipt = {
        **manifest,
        "archive": digest(dest),
        "prediction": pred,
        "ordered_id_digest": proof[1],
        "rows": proof[0],
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    save(out / "receipt.json", receipt)
    print(
        json.dumps(
            {k: receipt[k] for k in ("task", "phase", "rows", "archive", "elapsed_s")}
        ),
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "source", "weights", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--phase", type=int, choices=(1, 2), required=True)
    p.add_argument("--expected", required=True)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--limit", type=int)
    predict_one(**vars(p.parse_args()))
