"""Fit a multilingual detector on official training triples, with no test path."""

from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from reader.encoder import amp, load, objective
from reader.windows import REVISION, digest, padded, view
from study.passage_cache import Cache


def report(truth, prediction):
    matrix = np.bincount(
        3 * np.asarray(truth) + np.asarray(prediction), minlength=9
    ).reshape(3, 3)
    denom = matrix.sum(1) + matrix.sum(0)
    f1 = 2 * np.diag(matrix) / np.maximum(1, denom)
    return {
        "macro_f1": float(f1.mean()),
        "class_f1": f1.tolist(),
        "confusion": matrix.tolist(),
    }


def make_batch(groups, rng, width):
    result = []
    for cache, i in groups:
        # Randomize the field of view, never the correspondence of the labels.
        # Use the same viewing rule throughout a triple to avoid label cues.
        kind = rng.choice(
            ("ends", "ends", "thirds", "thirds", "span", "start", "center")
        )
        n = int(width) if rng.random() > 0.18 else rng.choice((96, 160, 224))
        n = min(n, width)
        offset = rng.random()
        for c in range(3):
            result.append(view(cache.read(3 * i + c), n, kind, offset))
    return padded(result)


def factor(i, total):
    n = max(1, int(0.065 * total))
    if i < n:
        return (i + 1) / n
    x = (i - n) / max(1, total - n)
    return 0.095 + 0.905 * 0.5 * (1 + math.cos(math.pi * x))


def opt_for(net, lr, where):
    buckets = {}
    for name, param in net.trainable().items():
        if name.startswith("classifier."):
            rate = lr * 5
        else:
            layer = int(name.split(".")[3])
            rate = lr * (0.94 ** (11 - layer))
        buckets.setdefault((rate, param.ndim > 1), []).append(param)
    return torch.optim.AdamW(
        [
            {
                "params": ps,
                "weight_decay": 0.01 if decay else 0.0,
                "lr": v,
                "base_lr": v,
            }
            for (v, decay), ps in buckets.items()
        ],
        betas=(0.9, 0.98),
        eps=1e-6,
        fused=where.type == "cuda",
    )


def rest(limit):
    if limit is None:
        return None
    t = time.monotonic()
    while True:
        temp = float(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "-i",
                    "0",
                    "--query-gpu=temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                timeout=10,
            )
        )
        if not math.isfinite(temp):
            raise RuntimeError("GPU temperature unavailable")
        if temp < limit:
            return temp
        if time.monotonic() - t > 240:
            raise RuntimeError("Cooling deadline exceeded")
        time.sleep(1.6)


@torch.inference_mode()
def validate(net, groups, width, batch, device, temperature):
    net.eval()
    results = {}
    for kind in ["ends", "center"]:
        out = []
        for i in range(0, len(groups), batch):
            views = [
                view(c.read(3 * g + y), width, kind)
                for c, g in groups[i : i + batch]
                for y in range(3)
            ]
            ids = torch.as_tensor(padded(views), device=device)
            with amp(device):
                logits = net(ids)
            out.append(logits.cpu().numpy())
            if (i // batch + 1) % 25 == 0:
                rest(temperature)
        results[kind] = np.concatenate(out, axis=0)
    truth = np.tile(np.arange(3), len(groups))
    results["combined"] = 0.60 * results["ends"] + 0.40 * results["center"]
    return results, {k: report(truth, v.argmax(1)) for k, v in results.items()}


def partitions(root, full):
    primary = Cache(root, "dev")
    train = []
    check = []
    for i in range(len(primary)):
        if full or not primary.check[i]:
            train.append((primary, i))
        else:
            check.append((primary, i))
    if full:
        confirmation = Cache(root, "blind")
        train.extend((confirmation, i) for i in range(len(confirmation)))
    return train, check


def fit(a):
    if (
        a.epochs < 1
        or a.groups < 1
        or a.accum < 1
        or a.freeze < 0
        or a.freeze >= 12
        or not 96 <= a.length <= 512
        or not 0 < a.lr < 0.001
    ):
        raise ValueError("Invalid training options")
    if a.limit and (a.device != "cuda" or not 60 <= a.limit <= 85):
        raise ValueError("Invalid thermal cap")
    device = torch.device(a.device)
    if device.type == "cuda" and not (
        torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ):
        raise ValueError("BF16 GPU required for the GPU setting")
    if a.limit:
        rest(a.limit)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.set_num_threads(2)
    rng = random.Random(a.seed)
    t = time.monotonic()
    train, check = partitions(a.cache, a.full)
    if a.smoke:
        train = train[: a.groups * a.accum * 8]
        check = check[:10]
    a.out.mkdir(parents=True, exist_ok=False)

    def emit(**record):
        line = json.dumps(
            {"elapsed": round(time.monotonic() - t, 2), **record}, allow_nan=False
        )
        print(line, flush=True)
        with (a.out / "training.jsonl").open("a", encoding="utf8", newline="\n") as f:
            print(line, file=f)

    meta = {k: v for k, v in vars(a).items() if not isinstance(v, Path)}
    meta.update(
        {
            "torch": torch.__version__,
            "backbone_revision": REVISION,
            "cache_sha256": digest(a.cache / "cache.json"),
            "fit_triples": len(train),
            "check_triples": len(check),
            "check_scope": "official training data only",
        }
    )
    emit(event="load", config=meta)
    net = load(a.base, frozen=a.freeze).to(device)
    optimizer = opt_for(net, a.lr, device)
    effective = a.groups * a.accum
    total = math.ceil(len(train) / effective) * a.epochs
    step = last = 0
    measured = 0.0
    best = -1
    for epoch in range(a.epochs):
        net.train()
        rng.shuffle(train)
        for b in range(0, len(train), effective):
            samples = train[b : b + effective]
            optimizer.zero_grad(set_to_none=True)
            for param in optimizer.param_groups:
                param["lr"] = param["base_lr"] * factor(step, total)
            summed = 0.0
            for j in range(0, len(samples), a.groups):
                group = samples[j : j + a.groups]
                ids = torch.as_tensor(make_batch(group, rng, a.length), device=device)
                with amp(device):
                    logits = net(ids)
                    loss = objective(logits, a.relative, a.smoothing) * (
                        len(group) / len(samples)
                    )
                loss.backward()
                summed += loss.item()
            torch.nn.utils.clip_grad_norm_(
                net.trainable().values(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            step += 1
            measured += summed
            if step == 1 or step % 6 == 0 or step == total:
                current = rest(a.limit)
                if step == 1 or step % 48 == 0 or step == total:
                    peak = (
                        torch.cuda.max_memory_allocated(0) // 1048576
                        if device.type == "cuda"
                        else None
                    )
                    emit(
                        event="train",
                        epoch=epoch + 1,
                        step=step,
                        total=total,
                        mean_loss=round(measured / (step - last), 6),
                        peak_mib=peak,
                        gpu_c=current,
                    )
                    measured = 0.0
                    last = step
        stats = {}
        if check:
            results, stats = validate(net, check, a.length, a.groups, device, a.limit)
            goodness = stats["combined"]["macro_f1"]
            emit(event="development", epoch=epoch + 1, stats=stats)
        else:
            goodness = epoch + 1
        if goodness > best:
            best = goodness
            tmp = a.out / "new.safetensors"
            net.snapshot(tmp)
            dest = a.out / "reader.safetensors"
            tmp.replace(dest)
            if check:
                np.savez(a.out / "development.npz", **results)
            checkpoint = {
                "settings": meta,
                "epoch": epoch + 1,
                "weights": digest(dest),
                "metrics": stats,
            }
            (a.out / "checkpoint.json").write_text(
                json.dumps(checkpoint, indent=2, allow_nan=False) + "\n",
                encoding="utf8",
                newline="\n",
            )
        if a.smoke:
            break
    # Reload the saved head and encoder layers into the same frozen backbone.
    del optimizer
    t0 = time.monotonic()
    net.restore(a.out / "reader.safetensors")
    if check:
        probe, _ = validate(
            net, check[: min(10, len(check))], a.length, a.groups, device, a.limit
        )
        with np.load(a.out / "development.npz", allow_pickle=False) as file:
            d = float(
                np.abs(
                    file["combined"][: len(probe["combined"])] - probe["combined"]
                ).max()
            )
        if d > 0.12:
            raise RuntimeError("Checkpoint round-trip mismatch")
    else:
        d = None
    emit(
        event="reloaded",
        reload_s=round(time.monotonic() - t0, 3),
        max_delta=d,
        checkpoint=digest(a.out / "checkpoint.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("cache", "base", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--length", type=int, default=288)
    p.add_argument("--groups", type=int, default=4)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--freeze", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.000024)
    p.add_argument("--relative", type=float, default=0.24)
    p.add_argument("--smoothing", type=float, default=0.018)
    p.add_argument("--seed", type=int, default=137)
    p.add_argument("--limit", type=int)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--full", action="store_true")
    fit(p.parse_args())
