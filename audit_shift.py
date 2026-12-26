"""Verify per-group positions, score alignment and outcomes from local artifacts.

This audit loads only labeled training projections in the specified stage. It
emits aggregate counts and fixed-fit intervals. It never constructs a detector
for an evaluation file.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import expit

from reader.calibration import assignment
from reader.reliability import crossfit
from reader.windows import digest
from specialist_data import save
from specialist_eval import code, read
from specialist_fit import CONDITIONS, gate


def check(flag, why):
    if not flag:
        raise ValueError(why)


def stats(matrix):
    m=np.asarray(matrix,dtype=np.int64)
    denom=m.sum(1)+m.sum(0)
    check(np.min(denom)>0,"Missing label")
    return 2*np.diag(m)/denom


def independent_f1(y,p):
    counts=np.zeros((3,3),dtype=np.int64)
    np.add.at(counts,(y,p),1)
    return counts,stats(counts)


def verify_cell(y, predictions, cell):
    for col, name in enumerate(("baseline","binary_control","candidate")):
        matrix, f1=independent_f1(y,predictions[:,col])
        check(matrix.tolist()==cell[name]["confusion"],f"{name} confusion matrix differs")
        check(np.allclose(f1,cell[name]["class_f1"],rtol=0,atol=1e-12),"Class score mismatch")
        check(abs(float(f1.mean())-cell[name]["macro_f1"]) < 1e-12, "Macro-F1 mismatch")
    for col,name in enumerate(("vs_frozen_pair","vs_binary_control")):
        out=cell[name]
        check(out["rows"]==len(y)==out["groups"]*3,"Row count mismatch")
        check(out["gained"]==int(np.sum((y!=predictions[:,col])&(y==predictions[:,2]))),"Wins mismatch")
        check(out["lost"]==int(np.sum((y==predictions[:,col])&(y!=predictions[:,2]))),"Losses mismatch")
        check(out["replicates"]==2048,"Unexpected paired bootstrap count")
        check(abs((out["candidate"]-out["baseline"])-out["difference"])<1e-12,"Delta mismatch")
        check(abs(float(np.mean(predictions[:,col]==predictions[:,2]))-out["agreement"])<1e-12,"Agreement mismatch")


def replay(x,z,models,folds):
    decisions=np.zeros((len(x),3),dtype=np.int64)
    for fold,model in enumerate(models):
        keep=folds==fold
        a,b=model["pair"]["weights"]
        scores=x[keep,0,:]*a+x[keep,1,:]*b + np.asarray(model["pair"]["offset"])
        base=scores.argmax(1)
        decisions[keep,0]=base
        for ix,key in enumerate(("control","candidate"),1):
            r,s,t=model[key]
            check(0<=r<=4 and 0<=s<=4 and math.isfinite(t),"Invalid coefficients")
            check(key!="control" or s==0,"Reader leaked into calibration control")
            logodds=r*(scores[:,2]-scores[:,0])+s*z[keep]+t
            chosen=np.where(base==1,1,np.where(expit(logodds)>.5,2,0))
            decisions[keep,ix]=chosen
    check(np.array_equal(decisions[:,0]==1,decisions[:,2]==1),"Base LGT routing changed")
    return decisions


def main(work, history):
    stage="blind" if history else "dev"
    folder=work/("comparison-"+stage)
    report=read(folder/"report.json")
    check(report["stamp"]["code"]==code(),"Protocol changed")
    check(report["stage"]==stage and report["official_training_only"],"Stage mismatch")
    check(report["frozen"]==digest(folder/"lock.json"),"Frozen policy mismatch")
    check(report["stamp"]["weights"]==digest(work/"fit/reader.safetensors"),"Checkpoint mismatch")
    check(report["aligned_sha256"]==digest(folder/"aligned.npz"),"Local projection changed")
    check(report["gate"]==gate(report["conditions"], historical=history),"Gate mismatch")
    with np.load(folder/"aligned.npz",allow_pickle=False) as data:
        y=data["labels"]
        g=data["groups"]
        lengths=data["original_length"]
        check(np.array_equal(y,np.tile([0,1,2],report["groups"])),"Incomplete original triples")
        check(len(set(g))==report["groups"]==len(lengths),"Unequal source groups")
        check(np.array_equal(g,np.repeat(g[::3],3)),"Interleaved groups")
        clean=data["pair_as_deployed"]
        if not history:
            folds=np.asarray([assignment(str(group)) for group in g])
            fits=report["calibration_complements"]
            check(set(folds)==set(range(5)) and len(fits)==5,"Calibration partition")
            oracle=crossfit(clean[:,0],clean[:,1],y,g).argmax(1)
        else:
            folds=np.zeros(len(y),dtype=int)
            fits=[report["fixed"]]
            dev=read(work/"comparison-dev/report.json")
            check(dev["gate"]["passed"] and dev["fixed"]==report["fixed"],"Coefficient drift")
        for k in CONDITIONS:
            x,z=data["pair_"+k],data["specialist_"+k]
            predicted=replay(x,z,fits,folds)
            if k=="as_deployed" and not history:
                check(np.array_equal(oracle,predicted[:,0]),"Public cross-fit differs")
            result=report["conditions"][k]
            verify_cell(y,predicted,result)
            for name,start,stop in (("lt512",0,512),("512-895",512,896),("ge896",896,np.inf)):
                selected=np.repeat((lengths>=start)&(lengths<stop),3)
                verify_cell(y[selected],predicted[selected],result["by_source_length"][name])
    record={
        "verified":True, "stage":stage, "summary_sha256":digest(folder/"report.json"),
        "source_groups":report["groups"],"projections":len(CONDITIONS),
        "length_slices":len(CONDITIONS)*3,
        "verified_confusion_matrices":len(CONDITIONS)*4*3,
        "verified_win_loss_pairs":len(CONDITIONS)*4*2,
        "trained_on_official_examples_only":True,
        "admission_passed":report["gate"]["passed"],
    }
    save(folder/"audit.json",record)
    print(json.dumps(record))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("work",type=Path)
    p.add_argument("--history",action="store_true")
    a=p.parse_args()
    main(a.work,a.history)
