"""Training-side artifacts only. The accepted input files are digest-bound."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reader.duet import SOURCE_CACHE
from reader.windows import REVISION, Input, digest
from specialist import normalize
from study.passage_cache import INPUT, Cache, portion


def save(path, value):
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
    path.write_bytes((payload + "\n").encode())


def meta(root, part):
    if part not in INPUT or digest(root / "token-1/cache.json") != SOURCE_CACHE:
        raise ValueError("Expected the standard Task 1 training split")
    source = root / f"work/1-{part}.jsonl"
    if digest(source) != INPUT[part]:
        raise ValueError("Expected the official training release only")
    original = Cache(root/"token-1", part)
    if part == "dev":
        if len(original) != 16394 or original.check.sum() != 830:
            raise ValueError("Wrong split size")
    elif len(original) != 2806:
        raise ValueError("Wrong historical comparison")
    return original, source


def prepare(root, base, folder, part="dev"):
    original, source = meta(root, part)
    tokenizer = Input(base)
    folder.mkdir(parents=True, exist_ok=False)
    data = folder/"tokens.u32"
    offsets = [0]
    groups = []
    changes = [0, 0, 0]
    data_rows = 0
    with data.open("xb") as dest, source.open(encoding="utf8") as f:
        for rowno, line in enumerate(f):
            row = json.loads(line)
            group, label, text = row["group"], row["y"], row["text"]
            if label != rowno % 3 or (label and group != groups[-1]):
                raise ValueError("Training order changed")
            if not label:
                groups.append(group)
                if bool(original.check[rowno//3]) != portion(group):
                    raise ValueError("Development split changed")
            normal = normalize(text)
            changes[label] += int(normal != text)
            ids = tokenizer(normal)
            dest.write(ids.tobytes())
            offsets.append(offsets[-1]+len(ids))
            data_rows += 1
            if data_rows % 9000 == 0:
                print("processed", data_rows, "official training rows", flush=True)
    if data_rows != len(original) * 3:
        raise ValueError("Incomplete training cache")
    index = folder/"index.npz"
    np.savez(index, offsets=np.asarray(offsets, dtype=np.int64), groups=np.asarray(groups))
    bundle = {
        "source": INPUT[part], "partition": part, "revision": REVISION,
        "prepared_by": digest(Path(__file__)),
        "specialist": digest(Path(__file__).with_name("specialist.py")),
        "data": digest(data), "index": digest(index), "triples": len(groups),
        "terms": int(offsets[-1]), "layout_changes_by_class": changes,
    }
    save(folder/"cache.json", bundle)
    print("prepared", bundle, flush=True)


class Normalized:
    def __init__(self, root, folder, part):
        self.original, self.source = meta(root, part)
        self.manifest = json.loads((folder/"cache.json").read_bytes())
        k = self.manifest
        data = folder/"tokens.u32"
        index = folder/"index.npz"
        if not (
            k["source"] == INPUT[part] and k["revision"] == REVISION
            and k["partition"] == part and k["triples"] == len(self.original)
            and digest(data) == k["data"] and digest(index) == k["index"]
            and k["prepared_by"] == digest(Path(__file__))
            and k["specialist"] == digest(Path(__file__).with_name("specialist.py"))
        ):
            raise ValueError("Cache mismatch")
        self.data = np.memmap(data, dtype="<u4", mode="r")
        with np.load(index, allow_pickle=False) as ix:
            self.at = ix["offsets"]
            self.groups = ix["groups"]
        self.check = self.original.check.copy()
        if len(self.groups) != len(self.check) or self.at[0] or self.at[-1] != len(self.data) or (
            np.diff(self.at) <= 0
        ).any() or len(self.at) != 3 * len(self.check) + 1:
            raise ValueError("Invalid normalized cache")
        if not np.array_equal(self.check, np.asarray([portion(str(key)) for key in self.groups])):
            raise ValueError("Split changed")
        if not set(self.groups[self.check]).isdisjoint(self.groups[~self.check]):
            raise ValueError("Component overlaps the development set")

    def read(self, index):
        if not 0 <= index < len(self.at)-1:
            raise IndexError("Passage out of range")
        return self.data[self.at[index]:self.at[index+1]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for key in ("root", "base", "folder"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    prepare(**vars(args))
