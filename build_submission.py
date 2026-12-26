"""Create the Task 1 Phase 2 archive locally. No connection to CodaBench."""

import argparse
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from reader.windows import digest
from reproduce import PHASE2, ROOT, read, require
from verse.predict import validate
from verse.records import items


def build(run, report, repository, out):
    if (
        not re.fullmatch(r"https://github\.com/[a-zA-Z0-9-]+/[a-zA-Z0-9_.-]+", repository)
        or repository.lower() == "https://github.com/owner/repository"
        or repository.endswith(("/.", "/..", ".git"))
    ):
        raise ValueError("Expected a single public GitHub repository URL")
    receipt = read(run / "receipt.json")
    if (
        receipt["task"] != 1 or receipt["phase"] != 2 or receipt["rows"] != 1000
        or receipt["input"] != PHASE2 or receipt["policy"] != "learned"
    ):
        raise ValueError("Use a complete Phase 2 run with the pinned input")
    prediction = run / "prediction.json"
    require(prediction, receipt["prediction"])
    validate(prediction, 1, (1000, receipt["ordered_id_digest"]))
    if len({row["id"] for row in items(prediction)}) != 1000:
        raise ValueError("Repeated identifier")
    pdf = report.read_bytes()
    if not pdf.startswith(b"%PDF-") or b"%%EOF" not in pdf[-1024:]:
        raise ValueError("Expected a complete PDF file")
    files = {
        "prediction.json": prediction.read_bytes(),
        "technical_report.pdf": pdf,
        "github_url.txt": (repository + "\n").encode("utf8"),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out, "x") as archive:
        for name, body in files.items():
            entry = ZipInfo(name, (2026, 1, 1, 0, 0, 0))
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, body, compress_type=ZIP_DEFLATED)
    with ZipFile(out) as archive:
        if archive.namelist() != list(files) or any(
            archive.read(name) != body for name, body in files.items()
        ):
            raise ValueError("Archive verification failed")
    return digest(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--repository", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    checksum = build(args.run, ROOT / "technical_report.pdf", args.repository, args.out)
    print("Verified local archive SHA-256", checksum)
