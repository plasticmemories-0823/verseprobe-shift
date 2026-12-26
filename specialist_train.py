"""Train the binary specialist only on the official fitting subset."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from reader.encoder import amp
from reader.windows import REVISION, digest, padded
from specialist import EPOCHS, GROUPS, PEAK, SEED, TERMS, new_model, objective, training_views, views
from specialist_data import Normalized, save
from study.fit_author import factor, opt_for, rest


def free_mib():
    if os.name != "nt":
        return None
    # MEMORYSTATUSEX, 2 DWORDs and 7 ULONGLONGs.
    status = (ctypes.c_ulonglong * 8)()
    status[0] = ctypes.sizeof(status)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("Cannot read available memory")
    return status[2] // (1024 * 1024)


def guard(limit):
    start = time.monotonic()
    mem = free_mib()
    while mem is not None and mem < 1100:
        if time.monotonic()-start > 180:
            raise MemoryError("Low available memory")
        time.sleep(1.5)
        mem = free_mib()
    return rest(limit), mem


def auc(margins):
    from scipy.stats import rankdata
    x = np.asarray(margins, dtype=float)
    if x.ndim != 1 or not len(x) or len(x)%2 or not np.isfinite(x).all():
        raise ValueError("Human and refined margins must be aligned")
    n = len(x)//2
    return float((rankdata(x)[1::2].sum()-n*(n+1)*.5) / (n*n))


@torch.inference_mode()
def holdout(net, cache, check, device, limit):
    net.eval()
    values = []
    # This routine is solely for efficient scoring of the labeled development set.
    # No attention, representation or statistic is shared across documents.
    for start in range(0, len(check), 3):
        ordered = [
            crop
            for i in check[start:start+3]
            for label in (0,2)
            for crop in views(cache.read(i*3+label))
        ]
        ids = torch.as_tensor(padded(ordered), device=device)
        with amp(device):
            z = net(ids)
        margins = np.diff(z.cpu().numpy().astype(float), axis=-1)
        values.extend(margins.reshape(-1,3).mean(axis=1).tolist())
        if (start//3)%12 == 0:
            guard(limit)
    return np.asarray(values)


def train(root, base, normalized, target, device="cuda", limit=76, smoke=False):
    use_cuda = device == "cuda"
    if use_cuda and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and 60<=limit<=76):
        raise ValueError("Need a BF16 CUDA device with temperature limit between 60 and 76")
    if not use_cuda:
        limit = None
    device = torch.device(device)
    cache = Normalized(root, normalized, "dev")
    fit = np.flatnonzero(~cache.check).tolist()
    dev = np.flatnonzero(cache.check).tolist()
    if len(fit) != 15564 or len(dev) != 830:
        raise ValueError("Unexpected fitting or development size")
    if smoke:
        fit, dev = fit[:8*GROUPS], dev[:6]
    target.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()

    def emit(**d):
        v = json.dumps({"elapsed": round(time.monotonic()-start,2), **d}, allow_nan=False)
        print(v,flush=True)
        with (target/"training.jsonl").open("a", encoding="utf8", newline="\n") as f:
            print(v,file=f)

    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    rng = random.Random(SEED)
    cfg = {
        "training":TERMS, "check_groups":len(dev), "fit_groups":len(fit),
        "input_cache":digest(normalized/"cache.json"),
        "source":{
            file:digest(Path(__file__).with_name(file)) for file in (
                "specialist.py","specialist_data.py","specialist_train.py"
            )},
        "revision":REVISION, "torch":str(torch.__version__), "device":str(device), "smoke":smoke,
    }
    emit(event="load",free_mib=free_mib(), config=cfg)
    guard(limit)
    model = new_model(base).to(device)
    opt = opt_for(model, PEAK, device)
    guard(limit)
    steps = math.ceil(len(fit)/GROUPS) * EPOCHS
    best = -1.0
    i = last = 0
    running = 0.
    for epoch in range(1,EPOCHS+1):
        model.train()
        rng.shuffle(fit)
        for j in range(0,len(fit),GROUPS):
            opt.zero_grad(set_to_none=True)
            for pg in opt.param_groups:
                pg["lr"] = pg["base_lr"] * factor(i, steps)
            x = torch.as_tensor(training_views(cache,fit[j:j+GROUPS],rng), device=device)
            with amp(device):
                loss = objective(model(x))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable().values(), 1.0, error_if_nonfinite=True)
            opt.step()
            running += loss.item()
            i += 1
            if i == 1 or i%6 == 0 or i==steps:
                temp, free = guard(limit)
                if i == 1 or i%60 == 0 or i==steps:
                    emit(event="update", step=i, total=steps, epoch=epoch,
                         loss=round(running/(i-last),6), gpu_c=temp, free_mib=free,
                         peak_mib=torch.cuda.max_memory_allocated()//1048576 if use_cuda else None)
                    running = 0.
                    last=i
        margins = holdout(model,cache,dev,device,limit)
        criterion = auc(margins)
        emit(event="development",epoch=epoch,auc=criterion,triples=len(dev))
        if criterion>best:
            best=criterion
            tmp = target/"writing.safetensors"
            model.snapshot(tmp)
            dst = target/"reader.safetensors"
            tmp.replace(dst)
            np.save(target/"development.npy",margins,allow_pickle=False)
            card = {
                "config":cfg,"epoch":epoch,"development_auc":criterion,"weights":digest(dst)
            }
            save(target/"checkpoint.json",card)
        if smoke:
            break
    del opt
    model.restore(target/"reader.safetensors")
    reference=np.load(target/"development.npy",allow_pickle=False)
    replay=holdout(model,cache,dev[:6],device,limit)
    delta=float(np.abs(reference[:len(replay)]-replay).max())
    if delta>0.12:
        raise ValueError("Restored weights changed the ranking margin")
    emit(event="done",epoch=card["epoch"],best=best,max_abs_reload=delta,weights=card["weights"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    for name in ("root","base","normalized","target"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    parser.add_argument("--limit",type=int,default=76)
    parser.add_argument("--smoke",action="store_true")
    train(**vars(parser.parse_args()))
