"""Run the fixed Task 1 model offline on an explicitly supplied official release."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
POLICY = "learned"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--phase", choices=(1, 2), type=int, default=2)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--expected")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--limit", type=int, default=76)
    opt = parser.parse_args()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = "1"
    if opt.device == "cpu" or opt.check:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
    if opt.phase == 2 and opt.expected and opt.expected.strip().lower() == (
        "be880a3f5bc35b39d9d97018a7ccea9cbdb8b909dcfd1a8c6d7ee9499b72bf79"
    ):
        parser.error("The feedback release cannot be used for the ranking phase")
    from reader.verified import prepare, verified_weights
    from reader.windows import FILES, asset

    first = WEIGHTS / "reader288"
    second = WEIGHTS / "reader384"
    base = WEIGHTS / "base"
    fusion = WEIGHTS / "fusion.json"
    confirmation = WEIGHTS / "confirmation.json"
    if opt.check:
        if opt.source or opt.out:
            parser.error("Use --check alone to verify the weights without reading an input")
        for item in FILES:
            asset(base, item)
        _, report = verified_weights(first, second, fusion, confirmation, POLICY)
        print("Verified", report["policy"], report["weights"], "training calibration")
        return
    if not opt.expected or not opt.source or not opt.out:
        parser.error("Supply --source, --expected SHA256 and a fresh --out directory")
    if opt.out.exists() or opt.out.resolve().is_relative_to(WEIGHTS):
        parser.error("Use a fresh destination outside the weights folder")
    prepare(
        base,
        first,
        second,
        fusion,
        confirmation,
        opt.source,
        opt.out,
        policy=POLICY,
        phase=opt.phase,
        expected=opt.expected.strip().lower(),
        device=opt.device,
        limit=opt.limit if opt.device == "cuda" else None,
    )


if __name__ == "__main__":
    main()
