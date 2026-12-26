"""Only package the released three-reader method. Never send files to a service."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_submission import build
from reader.windows import digest
from reproduce import ROOT, read, require, verify_source

REPOSITORY = "https://github.com/plasticmemories-0823/verseprobe-shift"


def confirm(run: Path, root: Path = ROOT) -> None:
    """Check the receipt against the exact published fit, including the specialist."""
    method = read(run / "method.json")
    receipt = read(run / "receipt.json")
    if method.get("variant") != "conditional-human-refined":
        raise ValueError("A confirmed single-passage specialist run is required")
    if any(key not in receipt or receipt[key] != value for key, value in method.items()):
        raise ValueError("Prediction receipt and method disagree")
    require(root / "specialist_predict.py", method["specialist_driver"])
    require(root / "reader" / "verified.py", method["inference_code"])
    require(root / "weights" / "fusion.json", method["calibration"])
    require(root / "weights" / "confirmation.json", method["confirmation"])
    readers = ("reader288", "reader384")
    if method["checkpoints"] != [
        digest(root / "weights" / name / "checkpoint.json") for name in readers
    ]:
        raise ValueError("Wrong reference pair")

    p = root / "diagnostics"
    dev = p / "comparison-dev"
    held = p / "comparison-blind"
    lock = read(dev / "lock.json")
    stamp = lock["stamp"]
    if lock != read(held / "lock.json"):
        raise ValueError("Calibration changed before confirmation")
    require(p / "fit" / "checkpoint.json", stamp["checkpoint"])
    if read(p / "fit" / "checkpoint.json")["weights"] != stamp["weights"]:
        raise ValueError("Specialist identity mismatch")
    if stamp["frozen_fusion"] != method["calibration"]:
        raise ValueError("Wrong original calibration")
    for name, sha in stamp["code"].items():
        if Path(name).name != name:
            raise ValueError("Invalid source name")
        require(root / name, sha)
    for folder, tag, n in ((dev, "dev", 830), (held, "blind", 2806)):
        report = read(folder / "report.json")
        audit = read(folder / "audit.json")
        if not (
            report["stage"] == tag and report["groups"] == n and report["rows"] == n * 3
            and report["official_training_only"] is True and report["gate"]["passed"] is True
            and report["stamp"] == stamp and report["fixed"] == lock["fixed"]
            and report["frozen"] == digest(folder / "lock.json")
            and report["paired_checkpoints"] == method["checkpoints"]
            and audit["stage"] == tag and audit["verified"] is True
            and audit["admission_passed"] is True
            and audit["summary_sha256"] == digest(folder / "report.json")
        ):
            raise ValueError(f"Unconfirmed or stale {tag} report")
    specialist = {
        **stamp,
        "confirmation": digest(held / "report.json"),
        "calibration": digest(dev / "lock.json"),
        "serving_code": digest(root / "specialist_serve.py"),
    }
    if method["specialist"] != specialist or method["adjustment"] != lock["fixed"]["candidate"]:
        raise ValueError("Wrong published specialist or coefficients")
    if method["weights"] != lock["fixed"]["pair"]["weights"] or method["offset"] != lock["fixed"]["pair"]["offset"]:
        raise ValueError("Reference coefficients changed")


def package(run: Path, out: Path) -> str:
    verify_source()
    confirm(run)
    return build(run, ROOT / "technical_report.pdf", REPOSITORY, out)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print("Verified three-file archive", package(args.run, args.out))
