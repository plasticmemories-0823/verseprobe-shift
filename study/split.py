"""Build immutable train-side development and confirmation components."""

import argparse
import hashlib
import json
import unicodedata
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from verse.records import items

DIGEST = {
    1: "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b",
}
COLUMNS = {
    1: ("human_written_text", "llm_generated_text", "llm_refined_text"),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def key(x):
    return hashlib.sha256(x.encode("utf8")).digest()


def canonical(x):
    return " ".join(unicodedata.normalize("NFC", x).split()).casefold()


def source(task, record):
    if task != 1:
        raise ValueError("Task 1 training data only")
    group = record["group_id"]
    if not isinstance(group, str) or not group:
        raise ValueError("empty group key")
    return key(f"task-{task}/{group}")


def components(task, path):
    # Merge groups across identical normalized passages, including cross-label
    # copies. This is stricter than holding out only the source group.
    owner, parent = {}, {}

    def root(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    count = 0
    for r in items(path):
        group = source(task, r)
        parent.setdefault(group, group)
        for col in COLUMNS[task]:
            x = r[col]
            if not isinstance(x, str):
                raise TypeError("expected text")
            sig = key(canonical(x))
            other = owner.setdefault(sig, group)
            u, v = sorted((root(group), root(other)))
            parent[v] = u
        count += 1
    if count != 19200:
        raise ValueError("wrong number of source records")
    return {g: root(g).hex() for g in parent}


def partition(group):
    # A fixed 15% probability per component, selected before fitting anything.
    return (
        "blind"
        if int.from_bytes(key("verseproof-1/" + group)[:4], "big") % 100 < 15
        else "dev"
    )


def prepare(task, folder, out, *, training_file=None):
    file = training_file if training_file is not None else folder / f"task{task}.json"
    if sha(file) != DIGEST[task]:
        raise ValueError("unrecognized training snapshot")
    mapping = components(task, file)
    out.mkdir(exist_ok=True, parents=True)
    counts = Counter()
    seen = set()
    dest = {k: out / f"{task}-{k}.jsonl" for k in ("dev", "blind")}
    with ExitStack() as stack:
        files = {
            k: stack.enter_context(p.open("x", encoding="utf8", newline="\n"))
            for k, p in dest.items()
        }
        for row in items(file):
            group = mapping[source(task, row)]
            split = partition(group)
            for y, col in enumerate(COLUMNS[task]):
                text = row[col]
                token = (y, key(text))
                if token in seen:
                    counts["repeated"] += 1
                    continue
                seen.add(token)
                counts[f"{split}.{y}"] += 1
                rec = {"text": text, "group": group, "y": y}
                print(
                    json.dumps(rec, ensure_ascii=False, separators=(",", ":")),
                    file=files[split],
                )
    receipt = {
        "task": task,
        "training_sha256": DIGEST[task],
        "source_groups": len(mapping),
        "components": dict(Counter(map(partition, set(mapping.values())))),
        "records": dict(counts),
        "hashes": {k: sha(p) for k, p in dest.items()},
    }
    (out / f"{task}-split.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf8"
    )
    print(receipt, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("task", type=int, nargs="+", choices=(1,))
    opt = ap.parse_args()
    for task in opt.task:
        prepare(task, opt.folder, opt.out)
