"""Tokenize only organizer training triples and keep component disjointness."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from reader.windows import REVISION, Input, digest
from study.split import DIGEST

INPUT = {
    "dev": "2b888fdfc8ae1610086b4c38e499ab995ca2755a11739a8bebdf46a38d45ad30",
    "blind": "8f197a40ec19d5ac96f67a6601b672e1a43fdc000fc20604c1fbbcd8a848cb46",
}


def portion(group):
    # Never used by the classifier. A compact training-side diagnostic partition.
    return (
        int.from_bytes(
            hashlib.sha256(("vp-recheck/" + group).encode()).digest()[:4], "little"
        )
        % 20
        == 0
    )


def build(work, model, dest):
    info = json.loads((work / "1-split.json").read_bytes())
    if info["training_sha256"] != DIGEST[1] or info["hashes"] != INPUT:
        raise ValueError("Unrecognized release")
    enc = Input(model)
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {"release": DIGEST[1], "revision": REVISION, "parts": {}}
    start = time.monotonic()
    groups = set()
    for part, expected in INPUT.items():
        path = work / f"1-{part}.jsonl"
        if digest(path) != expected:
            raise ValueError("Training source changed")
        offsets = [0]
        sides = []
        found = set()
        last = None
        buf = dest / f"{part}.u32"
        with path.open(encoding="utf-8") as src, buf.open("xb") as out:
            for i, line in enumerate(src):
                d = json.loads(line)
                if d["y"] != i % 3 or (i % 3 and last != d["group"]):
                    raise ValueError("Incomplete group")
                last = d["group"]
                if i % 3 == 0:
                    found.add(last)
                    sides.append(portion(last))
                x = enc(d["text"])
                out.write(x.tobytes())
                offsets.append(offsets[-1] + len(x))
                if (i + 1) % 6000 == 0:
                    print(part, i + 1, round(time.monotonic() - start, 1), flush=True)
        if len(offsets) != 1 + 3 * len(sides) or not found.isdisjoint(groups):
            raise ValueError("Train partition collision or truncated source")
        groups.update(found)
        ix = dest / f"{part}.npz"
        np.savez(
            ix,
            offsets=np.asarray(offsets, dtype=np.int64),
            check=np.asarray(sides, dtype=bool),
        )
        obj = {
            "triples": len(sides),
            "tokens": int(offsets[-1]),
            "groups": len(found),
            "check": sum(sides),
            "buffer": digest(buf),
            "index": digest(ix),
        }
        manifest["parts"][part] = obj
        print(part, {k: v for k, v in obj.items() if isinstance(v, int)}, flush=True)
    (dest / "cache.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf8", newline="\n"
    )


class Cache:
    def __init__(self, path, part):
        if part not in INPUT:
            raise ValueError("Training splits only")
        info = json.loads((path / "cache.json").read_bytes())
        if info["release"] != DIGEST[1] or info["revision"] != REVISION:
            raise ValueError("Cache metadata")
        cfg = info["parts"][part]
        buf = path / f"{part}.u32"
        ix = path / f"{part}.npz"
        if digest(buf) != cfg["buffer"] or digest(ix) != cfg["index"]:
            raise ValueError("Corrupt cache")
        self.data = np.memmap(buf, dtype="<u4", mode="r")
        with np.load(ix, allow_pickle=False) as d:
            self.check = d["check"]
            self.at = d["offsets"]
        if (
            self.at[0]
            or len(self.data) != self.at[-1]
            or len(self.at) != 1 + 3 * len(self.check)
            or (np.diff(self.at) <= 0).any()
        ):
            raise ValueError("Token offset mismatch")

    def __len__(self):
        return len(self.check)

    def read(self, row):
        if not 0 <= row < len(self.at) - 1:
            raise IndexError("Bad row")
        return self.data[self.at[row] : self.at[row + 1]]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("work", "model", "dest"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    build(a.work, a.model, a.dest)
