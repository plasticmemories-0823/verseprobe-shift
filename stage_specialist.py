"""Stage the original specialist for a local, authorized parameter audit."""
from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from reproduce import ROOT, read, require, verify_source

STAGES = ("comparison-dev", "comparison-blind")
FILES = ("fit/checkpoint.json",) + tuple(
    f"{stage}/{leaf}.json"
    for stage in STAGES
    for leaf in ("lock", "report", "audit")
)


def stage(weights: Path, dest: Path, metadata: Path = ROOT / "diagnostics") -> None:
    expected = read(metadata / FILES[0])["weights"]
    require(weights, expected)
    final = dest.resolve()
    if final.exists() or not final.is_relative_to((ROOT / "private").resolve()):
        raise ValueError("Use a new directory below private/")
    final.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=final.parent) as tmp:
        folder = Path(tmp) / "stage"
        for key in FILES:
            target = folder / key
            target.parent.mkdir(parents=True, exist_ok=True)
            if (metadata / key).is_symlink():
                raise ValueError("Expected ordinary metadata files")
            copyfile(metadata / key, target)
        active = folder / "fit/reader.safetensors"
        copyfile(weights, active)
        require(active, expected)
        if read(folder / STAGES[0] / "lock.json") != read(folder / STAGES[1] / "lock.json"):
            raise ValueError("Inconsistent fit records")
        if final.exists():
            raise FileExistsError(final)
        folder.rename(final)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights", required=True, type=Path)
    p.add_argument("--dest", required=True, type=Path)
    args = p.parse_args()
    verify_source()
    stage(args.weights, args.dest)
    print("Staged the specialist. Run specialist_predict.py with --check next.")
