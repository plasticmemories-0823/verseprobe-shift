"""Generate single-passage decisions from a confirmed specialist.

The original pair remains untouched. The submission package is assembled
separately with build_submission.py and the revised technical report.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from reader.verified import verified_weights
from reader.windows import FILES, asset, digest
from reproduce import PHASE2, verify_source
from specialist_data import save
from specialist_serve import ConfirmedSpecialist, validate_specialist
from specialist_train import guard
from verse.predict import infer, validate


def inspect_model(*,base,dual,pair_fit,pair_confirmation,work):
    verify_source()
    for name in FILES:
        asset(base,name)
    weights,method=verified_weights(
        dual/"reader288",dual/"reader384",pair_fit,pair_confirmation,"learned")
    coefficient,signature=validate_specialist(work,pair_fit,weights,method["checkpoints"])
    return {
        **method,"variant":"conditional-human-refined",
        "specialist":signature,"adjustment":coefficient,
        "specialist_driver":digest(Path(__file__)),
    }


def serialize(source, dest, predictor, limit):
    """Pass only one string to the predictor. IDs stay inside verse.predict."""
    seen=0

    def one(text):
        nonlocal seen
        if seen%12==0:
            guard(limit)
        answer=predictor(text)
        seen+=1
        return answer

    with dest.open("x",encoding="utf8",newline="\n") as stream:
        result=infer(source,stream,one,1)
    validate(dest,1,result)
    if seen!=result[0]:
        raise ValueError("Incomplete decision stream")
    return result


def predict(paths, *, source, out, device, limit):
    if digest(source)!=PHASE2:
        raise ValueError("Expected unmodified official input")
    if out.exists() or any(out.resolve().is_relative_to(paths[name].resolve()) for name in ("base","work","dual")):
        raise ValueError("Use a new run directory outside the model directories")
    if device=="cuda":
        if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and 60<=limit<=76):
            raise ValueError("CUDA BF16 and a 60–76 degree temperature guard required")
    else:
        limit=None
    torch.set_num_threads(1)
    t=time.monotonic()
    status=inspect_model(**paths)
    guard(limit)
    model=ConfirmedSpecialist(**paths,device=device)
    if any(model.method[k]!=status[k] for k in model.method):
        raise ValueError("Model changed while loading")
    out.mkdir(exist_ok=False,parents=True)
    save(out/"method.json", status)
    tmp=out/"prediction.part"
    n,order=serialize(source,tmp,model.predict,limit)
    if n!=1000 or digest(source)!=PHASE2 or inspect_model(**paths)!=status:
        raise ValueError("Inputs changed or incomplete run")
    pred=out/"prediction.json"
    tmp.rename(pred)
    receipt={**status,"input":PHASE2,"phase":2,"rows":n,"ordered_id_digest":order,
             "prediction":digest(pred),"device":device,"seconds":round(time.monotonic()-t,2)}
    save(out/"receipt.json",receipt)
    print("Completed",n,"individual predictions in",receipt["seconds"],"seconds")
    print("Local prediction SHA-256",receipt["prediction"])


def main():
    parser=argparse.ArgumentParser()
    for name in ("base","dual","pair-fit","pair-confirmation","work"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--source",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--limit",type=int,default=76)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    opts=parser.parse_args()
    paths={k:getattr(opts,k) for k in ("base","dual","pair_fit","pair_confirmation","work")}
    if opts.check:
        if opts.source or opts.out:
            parser.error("--check takes no input or output file")
        status=inspect_model(**paths)
        print("Specialist identity, reference pair and release checks passed.")
        print("Frozen coefficients",json.dumps(status["adjustment"]))
    elif not (opts.source and opts.out):
        parser.error("Both --source and --out are required for prediction")
    else:
        predict(paths,source=opts.source,out=opts.out,device=opts.device,limit=opts.limit)


if __name__=="__main__":
    main()
