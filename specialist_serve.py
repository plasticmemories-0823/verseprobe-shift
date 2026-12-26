"""Text-only companion to the unchanged two-reader production decision.

The exported interface takes one string and returns one integer. It has no
dataset, group-key, filename, language-identifier or batch-inference argument.
Construct the callable from verified, local training artifacts in advance.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from reader.classify import Reader
from reader.verified import verified_weights
from reader.windows import REVISION, digest
from specialist import Specialist, TERMS, adjust
from specialist_eval import code
from specialist_fit import gate
from study.passage_cache import INPUT


def read(p):
    return json.loads(p.read_bytes())


def validate_specialist(work, pair_fit, base_weights, checkpoints):
    path = work/"fit/checkpoint.json"
    params = work/"fit/reader.safetensors"
    trained = read(path)
    cfg = trained["config"]
    stamp = {
        "code":code(), "checkpoint":digest(path),
        "weights":digest(params), "frozen_fusion":digest(pair_fit),
    }
    if (
        cfg["smoke"] or cfg["fit_groups"]!=15564 or cfg["check_groups"]!=830
        or cfg["revision"]!=REVISION or cfg["training"]!=TERMS
        or trained["weights"]!=stamp["weights"] or trained["epoch"] not in (1,2,3)
        or any(stamp["code"][p]!=h for p,h in cfg["source"].items())
    ):
        raise ValueError("Mismatched human/refined reader")
    locks=[]
    for name,groups in (("dev",830),("blind",2806)):
        folder=work/("comparison-"+name)
        lock=read(folder/"lock.json")
        report=read(folder/"report.json")
        if not (
            report["stamp"]==stamp and report["stage"]==name
            and report["paired_checkpoints"]==checkpoints
            and report["source"]==INPUT[name] and report["official_training_only"] is True
            and report["groups"]==groups and report["rows"]==3*groups
            and report["frozen"]==digest(folder/"lock.json")
            and lock=={"stamp":stamp,"fixed":report["fixed"]}
            and gate(report["conditions"],historical=name=="blind")["passed"]
            and report["gate"]["passed"]
        ):
            raise ValueError("Missing, stale or unsuccessful confirmation")
        locks.append(lock)
    if locks[0]!=locks[1]:
        raise ValueError("Historical and development coefficients disagree")
    fixed=locks[0]["fixed"]
    expected=asdict(base_weights)
    for name in ("weights","offset"):
        if not np.allclose(expected[name],fixed["pair"][name],rtol=0,atol=1e-10):
            raise ValueError("Base calibration mismatch")
    adjust(np.zeros(3),0.,fixed["candidate"])
    return fixed["candidate"], {
        **stamp, "confirmation":digest(work/"comparison-blind/report.json"),
        "calibration":digest(work/"comparison-dev/lock.json"),
        "serving_code":digest(Path(__file__)),
    }


class ConfirmedSpecialist:
    def __init__(self, base, dual, pair_fit, pair_confirmation, work, device="cuda"):
        folders=[dual/"reader288",dual/"reader384"]
        self.fusion,method=verified_weights(
            *folders,pair_fit,pair_confirmation,"learned")
        self.coef,proof=validate_specialist(work,pair_fit,self.fusion,method["checkpoints"])
        self.members=[Reader(base,p,device,development=True) for p in folders]
        self.binary=Specialist(base,work/"fit/reader.safetensors",device)
        self.method={**method,"specialist":proof,"adjustment":self.coef}

    def predict(self,text):
        if not isinstance(text,str) or not text.strip():
            raise TypeError("Provide one nonempty passage")
        original=self.fusion.one(*(r.scores(text) for r in self.members))
        if int(original.argmax())==1:
            return 1
        return adjust(original,self.binary.margin(text),self.coef)
