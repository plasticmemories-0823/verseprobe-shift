"""Serialize only (input id, integer label). Never collect a batch of passages."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import zipfile
from pathlib import Path

from study.crossfit import save
from study.split import sha
from verse.detector import Detector
from verse.records import items


def add_id(h, key):
    if (type(key) not in (str, int)) or key == "":
        raise ValueError("invalid identifier")
    payload = json.dumps(key, ensure_ascii=False, allow_nan=False).encode("utf8")
    h.update(len(payload).to_bytes(8, "big"))
    h.update(payload)


def infer(source, writer, classify, task):
    """The only API available to the classifier is classify(text) -> int."""
    stream = hashlib.sha256()
    count = 0
    writer.write("[\n")
    for record in items(source):
        if set(record) != {"text", "id"} or type(record["text"]) is not str:
            raise ValueError("expected an id and one text string")
        label = classify(record["text"])
        if type(label) is not int or not 0 <= label < 4 - task:
            raise ValueError("invalid output label")
        key = record["id"]
        add_id(stream, key)
        if count:
            writer.write(",\n")
        writer.write(
            json.dumps(
                {"id": key, "label": label},
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
        count += 1
    writer.write("\n]\n")
    if not count:
        raise ValueError("empty input")
    return count, stream.hexdigest()


def validate(path, task, expected):
    stream = hashlib.sha256()
    count = 0
    for row in items(path):
        if (
            set(row) != {"id", "label"}
            or type(row["label"]) is not int
            or not 0 <= row["label"] < 4 - task
        ):
            raise ValueError("invalid serialized row")
        add_id(stream, row["id"])
        count += 1
    if not count or (count, stream.hexdigest()) != expected:
        raise ValueError("incomplete or reordered output")


def package(file, dest):
    entry = zipfile.ZipInfo("prediction.json", (2026, 1, 1, 0, 0, 0))
    entry.compress_type = zipfile.ZIP_DEFLATED
    entry.external_attr = 0o100644 << 16
    with zipfile.ZipFile(dest, "x") as z, z.open(entry, "w") as w, file.open("rb") as f:
        while block := f.read(65536):
            w.write(block)
    with zipfile.ZipFile(dest) as z:
        if z.namelist() != ["prediction.json"]:
            raise ValueError("single prediction file required")
        with z.open("prediction.json") as f:
            observed = hashlib.file_digest(f, "sha256").hexdigest()
        if observed != sha(file):
            raise ValueError("zip roundtrip failed")
    return observed


def run(task, phase, source, model, out, *, digest):
    start = time.monotonic()
    if task not in (1, 2) or phase not in ((1, 2) if task == 1 else (1,)):
        raise ValueError("invalid competition phase")
    if sha(source) != digest:
        raise ValueError("test file differs from pinned source")
    engine = Detector(model)
    if engine.task != task or engine.info["scope"] != "full":
        raise ValueError("use the corresponding final model only")
    out.mkdir(exist_ok=False, parents=True)
    temp = out / "prediction.part"
    with engine, temp.open("x", encoding="utf8", newline="\n") as writer:
        check = infer(source, writer, engine.predict, task)
    validate(temp, task, check)
    if task == 1 and phase == 1 and check[0] != 3000:
        raise ValueError("unexpected record count")
    if sha(source) != digest:
        raise ValueError("input changed during inference")
    path = out / "prediction.json"
    temp.rename(path)
    file = out / f"VerseProbe-T{task}-P{phase}.zip"
    predicted = package(path, file)
    receipt = {
        "contest": "COLING 2027 AIGCTrustDetect",
        "task": task,
        "phase": phase,
        "input": digest,
        "model": sha(model / "seal.json"),
        "prediction": predicted,
        "archive": sha(file),
        "rows": check[0],
        "ordered_id_digest": check[1],
        "seconds": round(time.monotonic() - start, 1),
        "external_api": False,
        "status": "local format checks passed, no submission via this command",
    }
    save(out / "receipt.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", type=int, choices=(1, 2))
    p.add_argument("phase", type=int, choices=(1, 2))
    p.add_argument("source", type=Path)
    p.add_argument("model", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--digest", required=True)
    args = p.parse_args()
    run(args.task, args.phase, args.source, args.model, args.out, digest=args.digest)
