"""Rebuild VerseProbe or stage the original checkpoints for an authorized audit."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from reader.duet import SOURCE_CACHE
from reader.windows import FILES, MODEL, REVISION, asset, digest
from study.split import DIGEST

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights"
BASE = WEIGHTS / "base"
READERS = ("reader288", "reader384")
PHASE2 = "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139"
DEFAULT_WORK = ROOT / "private" / "rebuild"


def read(path):
    return json.loads(path.read_bytes())


def require(path, expected):
    if not path.is_file() or digest(path) != expected:
        raise ValueError(f"Missing or mismatched file: {path}")


def verify_source():
    """Check the public release without loading weights or competition inputs."""
    seal = read(WEIGHTS / "seal.json")
    fusion = read(WEIGHTS / "fusion.json")
    for name, expected in (seal["files"] | fusion["code"]).items():
        require(ROOT / name, expected)
    for name, expected in zip(READERS, fusion["checkpoints"], strict=True):
        require(WEIGHTS / name / "checkpoint.json", expected)
    require(WEIGHTS / "fusion.json", read(WEIGHTS / "confirmation.json")["fusion"])
    if fusion["primary"] != seal["policy"] or seal["task"] != 1:
        raise ValueError("Inconsistent release metadata")


def install(source, target, expected):
    """Copy only after checking the input, preserving any existing local file."""
    require(source, expected)
    if target.exists():
        require(target, expected)
        return
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as folder:
        tmp = Path(folder) / target.name
        shutil.copyfile(source, tmp)
        require(tmp, expected)
        if target.exists():
            raise FileExistsError(target)
        tmp.rename(target)


def fetch_base(local):
    if local is None:
        from huggingface_hub import hf_hub_download

    for name, expected in FILES.items():
        target = BASE / name
        if target.exists():
            require(target, expected)
        elif local is not None:
            install(local / name, target, expected)
        else:
            hf_hub_download(
                repo_id=MODEL, filename=name, revision=REVISION, local_dir=BASE, token=False
            )
            asset(BASE, name)
        print("Verified", name)


def stage(folder):
    files = {}
    for name in READERS:
        expected = read(WEIGHTS / name / "checkpoint.json")["weights"]
        relative = Path(name) / "reader.safetensors"
        require(folder / relative, expected)
        files[relative] = expected
    for relative, expected in files.items():
        install(folder / relative, WEIGHTS / relative, expected)
        print("Verified", relative)


def prepare_training(source, work):
    """Build a fresh cache or reuse only the byte-identical prepared inputs."""
    from study import passage_cache, split

    require(source, DIGEST[1])
    for name in FILES:
        asset(BASE, name)
    raw, cache = work / "work", work / "token-1"
    if not work.exists():
        work.mkdir(parents=True)
        split.prepare(1, source.parent, raw, training_file=source)
        passage_cache.build(raw, BASE, cache)
    elif {p.name for p in work.iterdir()} != {"work", "token-1"}:
        raise FileExistsError("Choose a fresh --work directory or a prepared cache")
    require(cache / "cache.json", SOURCE_CACHE)
    for part, expected in passage_cache.INPUT.items():
        require(raw / f"1-{part}.jsonl", expected)
        passage_cache.Cache(cache, part)
    print("Verified training partitions and token cache", flush=True)


def launch(module, *args):
    subprocess.run(
        [sys.executable, "-B", "-m", f"study.{module}", *map(str, args)],
        cwd=ROOT,
        check=True,
    )


def train(work, device):
    """Use fresh processes and the original reader settings and fit order."""
    for name in READERS:
        spec = read(WEIGHTS / name / "checkpoint.json")["settings"]
        keys = (
            "epochs", "length", "groups", "accum", "freeze",
            "lr", "relative", "smoothing", "seed",
        )
        flags = [item for key in keys for item in (f"--{key}", spec[key])]
        if device == "cuda":
            flags.extend(["--limit", spec["limit"]])
        launch(
            "fit_author", work / "token-1", BASE, work / name, *flags, "--device", device
        )
    for part in ("dev", "blind"):
        views = work / f"{part}-views"
        launch(
            "window_eval", work, BASE, work / READERS[0], work / READERS[1],
            views, "--part", part, "--device", device, "--limit", 76,
        )
        for module, suffix, filename in (
            ("window_calibrate", "cal", "correction.json"),
            ("score_transfer", "fusion", "fusion.json"),
        ):
            flags = []
            if part == "blind":
                flags = ["--fixed", work / f"dev-{suffix}" / filename]
            launch(module, work, views, work / f"{part}-{suffix}", *flags)
    from reader.verified import verified_weights

    _, method = verified_weights(*trained_files(work), "learned")
    print("Verified new training run", method["weights"])


def trained_files(work):
    return (
        work / READERS[0], work / READERS[1],
        work / "dev-fusion" / "fusion.json", work / "blind-fusion" / "metrics.json",
    )


def predict_retrained(work, source, out, device):
    from reader.verified import prepare

    require(source, PHASE2)
    if out.exists() or out.is_relative_to(WEIGHTS) or out.is_relative_to(work):
        raise ValueError("Use a new output directory outside both model directories")
    prepare(
        BASE, *trained_files(work), source, out, policy="learned", phase=2,
        expected=PHASE2, device=device, limit=76 if device == "cuda" else None,
    )
    if read(out / "receipt.json")["rows"] != 1000:
        raise ValueError("Unexpected prediction count")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("verify", help="Check source and metadata without model assets")
    fetch = commands.add_parser("fetch-base", help="Get only the three pinned base files")
    fetch.add_argument("--from-dir", type=Path, help="Use an existing offline snapshot")
    audit = commands.add_parser("stage", help="Install two authorized reader files")
    audit.add_argument("--weights", required=True, type=Path)
    fit = commands.add_parser("train", help="Fit on the official training file only")
    fit.add_argument("--prepare-only", action="store_true")
    predict = commands.add_parser("predict-retrained", help="Use a fresh training run")
    predict.add_argument("--out", required=True, type=Path)
    for command in (fit, predict):
        command.add_argument("--source", required=True, type=Path)
        command.add_argument("--work", type=Path, default=DEFAULT_WORK)
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    verify_source()
    if args.command == "verify":
        print("Verified release code and public metadata")
    elif args.command == "fetch-base":
        fetch_base(args.from_dir)
    elif args.command == "stage":
        stage(args.weights)
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        if args.device == "cpu":
            os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        work = args.work.resolve()
        if args.command == "train":
            prepare_training(args.source.resolve(), work)
            if not args.prepare_only:
                train(work, args.device)
        else:
            predict_retrained(work, args.source.resolve(), args.out.resolve(), args.device)


if __name__ == "__main__":
    main()
