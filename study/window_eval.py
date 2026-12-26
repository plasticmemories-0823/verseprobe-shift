"""Evaluate exact multi-view Task 1 inference on organizer training text only."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from reader.classify import Reader, combine, score_views, seal
from reader.duet import RECIPES, SOURCE_CACHE
from reader.encoder import amp
from reader.windows import digest
from study.crossfit import save
from study.fit_author import report, rest
from study.paired_f1 import paired_delta
from study.passage_cache import INPUT, Cache
from verse.assess import rows

CACHE_HASH = SOURCE_CACHE


def trial(cache, part, source_dir):
    """Use original component keys, including any linked triples."""
    if part not in INPUT or digest(cache / "cache.json") != CACHE_HASH:
        raise ValueError("Unrecognized split or token cache")
    reader = Cache(cache, part)
    source = source_dir / f"1-{part}.jsonl"
    if digest(source) != INPUT[part]:
        raise ValueError("Unrecognized training source")
    groups = []
    labels = []
    indexes = []
    for i, row in enumerate(rows(source)):
        if part == "dev" and not reader.check[i // 3]:
            continue
        groups.append(row["group"])
        labels.append(row["y"])
        indexes.append(i)
    y = np.asarray(labels)
    if len(y) != {"dev": 2490, "blind": 8418}[part] or not np.array_equal(
        y, np.arange(len(y)) % 3
    ):
        raise ValueError("Unexpected training rows")
    return reader, np.asarray(indexes), np.asarray(groups), y


def crop(ids, variant):
    if variant == "as_deployed":
        return ids
    if variant == "middle_only":
        return ids[int(0.20 * len(ids)) : max(1, int(0.80 * len(ids)))]
    raise ValueError("Unknown variant")


@torch.inference_mode()
def predict(model, tokens, indexes, *, variant, limit):
    """One passage at a time, including during validation."""
    sink = np.empty((len(indexes), 3), dtype=float)
    for i, index in enumerate(indexes):
        if i % 24 == 0:
            rest(limit)
        passage = crop(tokens.read(index), variant)
        x = torch.as_tensor(score_views(passage, model.width), device=model.device)
        with amp(model.device):
            logits = model.net(x)
        sink[i] = combine(logits.cpu().numpy())
    return sink


def compare(y, groups, a, b):
    both = 0.5 * (a + b)
    return {
        "first": report(y, a.argmax(1)),
        "second": report(y, b.argmax(1)),
        "uniform_blend": report(y, both.argmax(1)),
        "second_vs_first": paired_delta(groups, y, a.argmax(1), b.argmax(1)),
        "blend_vs_first": paired_delta(groups, y, a.argmax(1), both.argmax(1)),
    }


def compare_live(model, source, tokens, ids, scores, *, limit):
    """Check the ordinary raw-text path against the exact cached-token recipe."""
    indexes = np.linspace(0, len(ids) - 1, min(12, len(ids)), dtype=int)
    probes = {int(ids[row]): int(row) for row in indexes}
    deltas = []
    rest(limit)
    for i, item in enumerate(rows(source)):
        if i not in probes:
            continue
        passage = item["text"]
        if not np.array_equal(model.tokenize(passage), tokens.read(i)):
            raise ValueError("Cached training tokens differ from direct tokenization")
        actual = model.scores(passage)
        target = scores[probes[i]]
        if actual.argmax() != target.argmax():
            raise ValueError("Training check differs from direct prediction")
        deltas.append(float(np.max(np.abs(actual - target))))
    if len(deltas) != len(probes) or max(deltas) > 0.0625:
        raise ValueError("Score mismatch with direct text classifier")
    return {"checked": len(deltas), "max_abs_error": max(deltas)}


def evaluate(lab, base, first, second, dest, *, part="dev", device="cuda", limit=80):
    if device not in ("cpu", "cuda") or not 60 <= limit <= 85:
        raise ValueError("Unexpected device or thermal guard")
    torch.set_num_threads(1)
    tokens, ids, groups, y = trial(lab / "token-1", part, lab / "work")
    dest.mkdir(parents=True, exist_ok=False)
    result = {
        "part": part,
        "task": 1,
        "source_training_only": INPUT[part],
        "code": digest(Path(__file__)),
        "inference_files": seal(Path(__file__).resolve().parents[1]),
        "logits": {},
        "direct_text_checks": [],
        "checkpoints": [],
        "device": device,
        "rows": len(ids),
        "groups": len(set(groups)),
    }
    variants = ("as_deployed", "middle_only") if part == "dev" else ("as_deployed",)
    predictions = {k: [] for k in variants}
    start = time.monotonic()
    for number, folder in enumerate((first, second), start=1):
        file = folder / "checkpoint.json"
        meta = json.loads(file.read_bytes())
        p = meta["settings"]
        if (
            (p["length"], p["seed"]) != RECIPES[number - 1]
            or p["smoke"]
            or p["full"]
            or p["cache_sha256"] != CACHE_HASH
            or p["fit_triples"] != 15564
            or p["check_triples"] != 830
        ):
            raise ValueError("Use matched training-only development checkpoints")
        result["checkpoints"].append(digest(file))
        model = Reader(base, folder, device, development=True)
        for variant in variants:
            a = predict(
                model,
                tokens,
                ids,
                variant=variant,
                limit=limit if device == "cuda" else None,
            )
            predictions[variant].append(a)
            if variant == "as_deployed":
                result["direct_text_checks"].append(
                    compare_live(
                        model,
                        lab / "work" / f"1-{part}.jsonl",
                        tokens,
                        ids,
                        a,
                        limit=limit if device == "cuda" else None,
                    )
                )
            print(
                "completed",
                number,
                variant,
                len(a),
                round(time.monotonic() - start, 1),
                flush=True,
            )
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
    for name, (a, b) in predictions.items():
        result[name] = compare(y, groups, a, b)
        np.savez(dest / f"{name}.npz", first=a, second=b)
        result["logits"][name] = digest(dest / f"{name}.npz")
        print(name, result[name], flush=True)
    result["elapsed_s"] = round(time.monotonic() - start, 1)
    save(dest / "metrics.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("lab", "base", "first", "second", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("--part", choices=tuple(INPUT), default="dev")
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--limit", type=int, default=80)
    evaluate(**vars(p.parse_args()))
