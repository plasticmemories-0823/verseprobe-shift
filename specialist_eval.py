"""Development cross-fit and a single gated retrospective comparison.

No evaluation-phase interface lives here. Only the release's digest-bound labeled
training files, token caches and already verified base-reader diagnostics are read.
"""
from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from reader.classify import Reader, combine, score_views, seal
from reader.encoder import amp
from reader.windows import digest
from specialist import Specialist, TERMS, infer_tokens, normalize
from specialist_data import Normalized, prepare, save
from specialist_fit import CONDITIONS, cross_calibrate, decisions, estimate, gate, summarize
from specialist_train import guard
from study import window_eval
from study.passage_cache import INPUT
from study.score_transfer import matching
from study.window_calibrate import load_scores

PLAN = "d710f0037c020482d79c9e9cf74e34a273c8be79e081463d8677d1763a959de5"
HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads(file.read_bytes())


def code():
    sealed = {name:digest(HERE/name) for name in (
        "plan.md","specialist.py","specialist_train.py","specialist_data.py",
        "specialist_fit.py","specialist_eval.py",
    )}
    if sealed["plan.md"]!=PLAN:
        raise ValueError("Changed comparison protocol")
    return sealed


def checked_reader(root):
    model = root/"fit"
    snap = read(model/"checkpoint.json")
    meta = snap["config"]
    if not (
        meta["fit_groups"]==15564 and meta["check_groups"]==830
        and not meta["smoke"] and meta["training"]==TERMS
        and snap["epoch"] in (1,2,3)
        and digest(model/"reader.safetensors") == snap["weights"]
        and digest(root/"data-dev/cache.json")==meta["input_cache"]
        and all(code()[p]==h for p,h in meta["source"].items())
    ):
        raise ValueError("Unrecognized specialist fit")
    return snap


def two_reader_inputs(dual, logits, pair_fit, labels, part):
    info=read(logits/"metrics.json")
    checkpoints=[digest(dual/name/"checkpoint.json") for name in ("reader288","reader384")]
    pair=read(pair_fit)
    bound=matching(pair,checkpoints)["learned"]
    if not (
        info["task"] == 1 and info["part"] == part and info["source_training_only"] == INPUT[part]
        and info["code"] == digest(Path(window_eval.__file__))
        and info["inference_files"] == seal(Path(window_eval.__file__).resolve().parents[1])
        and info["checkpoints"]==checkpoints and len(info["direct_text_checks"])==2
        and all(record["checked"]==12 for record in info["direct_text_checks"])
        and (part!="dev" or pair["trial"] == digest(logits/"metrics.json"))
    ):
        raise ValueError("Expected original paired-reader training diagnostics")
    arrays={"as_deployed": np.stack(load_scores(logits,"as_deployed",info,labels),axis=1)}
    if part=="dev":
        arrays["middle_only"]=np.stack(load_scores(logits,"middle_only",info,labels),axis=1)
    return arrays, bound, checkpoints


@torch.inference_mode()
def base_score(model, ids):
    x=torch.as_tensor(score_views(ids,model.width), device=model.device)
    with amp(model.device):
        y=model.net(x)
    return combine(y.cpu().numpy())


def free_reader():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_arrays(root, base, dual, views_root, pair_fit, work, dest, part, device, limit):
    t=time.monotonic()
    norm = Normalized(root, work/("data-"+part),part)
    o=norm.original
    select=np.flatnonzero(norm.check) if part=="dev" else np.arange(len(norm.groups))
    expected={"dev":830,"blind":2806}[part]
    if len(select)!=expected:
        raise ValueError("Unexpected comparison size")
    groups=np.repeat(norm.groups[select],3)
    ids=(select[:,None]*3+np.arange(3)).ravel()
    labels=ids%3
    counts=np.diff(o.at)[ids[::3]]
    if len(set(groups))!=expected:
        raise ValueError("Need one distinct component per comparison triple")
    dual_scores, frozen, checkpoints=two_reader_inputs(
        dual,views_root/(part+"-views"),pair_fit,labels,part)
    shifted={name:[] for name in ("typography",) if name not in dual_scores}
    if part=="blind":
        shifted["middle_only"]=[]
    probes={int(ids[i]):int(i) for i in np.linspace(0,len(ids)-1,12,dtype=int)}
    probe_text={}
    exceptions={}
    for j,line in enumerate(norm.source.open(encoding="utf8")):
        if part=="dev" and not norm.check[j//3]:
            continue
        record = json.loads(line)
        if norm.groups[j//3] != record["group"] or record["y"] != j%3:
            raise ValueError("Unexpected source alignment")
        raw = record["text"]
        if j in probes:
            probe_text[j]=raw
        once=normalize(raw)
        if normalize(once)!=once:
            exceptions[j]=once
    if len(probe_text)!=len(probes):
        raise ValueError("Missing heartbeat examples")
    checks=[]
    print("validation",part,len(ids),"passages, normalization non-idempotence",len(exceptions),flush=True)
    for fold, name in enumerate(("reader288","reader384")):
        guard(limit)
        reader=Reader(base,dual/name,device,development=True)
        original_errors=[]
        for j,raw in probe_text.items():
            if not np.array_equal(reader.tokenize(normalize(raw)),norm.read(j)):
                raise ValueError("Typography tokens differ")
            score=reader.scores(raw)
            cached=dual_scores["as_deployed"][probes[j],fold]
            if cached.argmax()!=score.argmax():
                raise ValueError("Released decision differs for this GPU or cache")
            original_errors.append(float(np.max(np.abs(score-cached))))
        if max(original_errors)>0.0625:
            raise ValueError("Excessive base-reader replay error")
        checks.append({"name":name, "raw_count":len(probe_text),"max_abs":max(original_errors)})
        for condition in shifted:
            scores=np.empty((len(ids),3),dtype=float)
            for row,j in enumerate(ids):
                if row%24==0:
                    guard(limit)
                tokens=norm.read(j) if condition=="typography" else window_eval.crop(o.read(j),condition)
                scores[row]=base_score(reader,tokens)
                if row%1000==999:
                    print("projected",name,condition,row+1,round(time.monotonic()-t,1),flush=True)
            if condition=="typography":
                for j,raw in probe_text.items():
                    direct=reader.scores(normalize(raw))
                    if not np.allclose(scores[probes[j]],direct,atol=1e-6,rtol=0):
                        raise ValueError("Normalized scores do not match single-text path")
            shifted[condition].append(scores)
            np.save(dest/(name+"-"+condition+".npy"),scores,allow_pickle=False)
        del reader
        free_reader()
    for condition,arrays in shifted.items():
        dual_scores[condition]=np.stack(arrays,axis=1)

    guard(limit)
    third=Specialist(base,work/"fit/reader.safetensors",device)
    margins={}
    for condition in ("as_deployed","middle_only"):
        result=np.empty(len(ids),dtype=float)
        for i,j in enumerate(ids):
            if i%24==0:
                guard(limit)
            words=window_eval.crop(norm.read(j),condition)
            result[i]=infer_tokens(third.net,words,third.device)
            if i%1000==999:
                print("projected","specialist",condition,i+1,round(time.monotonic()-t,1),flush=True)
        np.save(dest/("specialist-"+condition+".npy"),result,allow_pickle=False)
        margins[condition]=result
    margins["typography"]=margins["as_deployed"].copy()
    for k,j in enumerate(ids):
        if j in exceptions:
            margins["typography"][k]=third.margin(exceptions[j])
    for condition in ("as_deployed","typography"):
        errs=[]
        for j,raw in probe_text.items():
            direct=third.margin(normalize(raw) if condition=="typography" else raw)
            errs.append(abs(direct-margins[condition][probes[j]]))
        if max(errs)>1e-6:
            raise ValueError("Specialist does not match direct raw-text inference")
        checks.append({"name":"specialist-"+condition,"raw_count":len(errs),"max_abs":max(errs)})
    del third
    free_reader()
    scores={name:(dual_scores[name],margins[name]) for name in CONDITIONS}
    np.savez(dest/"aligned.npz", labels=labels, groups=groups, original_length=counts,
             **{"pair_"+name:a for name,(a,b) in scores.items()},
             **{"specialist_"+name:b for name,(a,b) in scores.items()})
    print("projection complete",part,round(time.monotonic()-t,1),flush=True)
    return scores,groups,labels,counts,checks,frozen,checkpoints


def evaluate(root, base, dual, views_root, pair_fit, work, *, history=False, device="cuda", limit=76):
    if device=="cuda" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and 60<=limit<=76):
        raise ValueError("CUDA BF16 and thermal cap required")
    if device=="cpu":
        limit=None
    torch.set_num_threads(1)
    snap=checked_reader(work)
    stamp={"code":code(), "checkpoint":digest(work/"fit/checkpoint.json"),
           "weights":snap["weights"], "frozen_fusion":digest(pair_fit)}
    part = "blind" if history else "dev"
    dest = work/("comparison-"+part)
    if history:
        decision=read(work/"comparison-dev/report.json")
        if decision["stage"]!="dev" or decision["stamp"]!=stamp or not decision["gate"]["passed"]:
            raise ValueError("Historical comparison requires unchanged, successful admission")
        if not gate(decision["conditions"])["passed"]:
            raise ValueError("Development decision failed recomputation")
        fitted=decision["fixed"]
        if digest(work/"comparison-dev/lock.json") != decision["frozen"]:
            raise ValueError("Development lock mismatch")
        if read(work/"comparison-dev/lock.json")!={"stamp":stamp,"fixed":fitted}:
            raise ValueError("Coefficients changed")
        dest.mkdir(exist_ok=False)
        prepare(root,base,work/"data-blind","blind")
        train = Normalized(root,work/"data-dev","dev")
        compare = Normalized(root,work/"data-blind","blind")
        if not set(train.groups).isdisjoint(compare.groups):
            raise ValueError("Components crossed split")
        del train,compare
    else:
        dest.mkdir(exist_ok=False)
    data, groups, y, counts, checks, frozen, checkpoints = run_arrays(
        root, base, dual, views_root, pair_fit, work, dest, part, device, limit)
    if history:
        folds=[]
        predictions={k:decisions(a,b,fitted) for k,(a,b) in data.items()}
    else:
        predictions,folds=cross_calibrate(data,y,groups)
        fitted=estimate(*data["as_deployed"],y)
    if not (
        np.allclose(fitted["pair"]["weights"],frozen.weights,atol=1e-10,rtol=0) and
        np.allclose(fitted["pair"]["offset"],frozen.offset,atol=1e-10,rtol=0)
    ):
        raise ValueError("Paired coefficients changed")
    lock=dest/"lock.json"
    save(lock,{"stamp":stamp,"fixed":fitted})
    conditions=summarize(y,groups,counts,predictions)
    route=gate(conditions,historical=history)
    report={
        "stage":part, "official_training_only":True,
        "groups":len(counts), "rows":len(y), "source":INPUT[part],
        "selected_epoch":snap["epoch"],"paired_checkpoints":checkpoints,
        "device":device, "stamp":stamp, "fixed":fitted, "frozen":digest(lock),
        "calibration_complements":folds, "checks":checks,
        "conditions":conditions,"gate":route,
        "aligned_sha256":digest(dest/"aligned.npz"),
    }
    save(dest/"report.json",report)
    for name, part_result in conditions.items():
        print(name, part_result["vs_frozen_pair"],flush=True)
    print("admission",route,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for item in ("root","base","dual","views_root","pair_fit","work"):
        p.add_argument(item,type=Path)
    p.add_argument("--history",action="store_true")
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--limit",type=int,default=76)
    evaluate(**vars(p.parse_args()))
