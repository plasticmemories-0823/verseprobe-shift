"""Passage-local sampling. No query has access to other evaluation documents."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

MODEL = "FacebookAI/xlm-roberta-base"
REVISION = "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"
FILES = {
    "config.json": "d66ed8cd4f2a93b358c245e50736fa389ed4f35c0bae7aad0b32abb20c62b579",
    "tokenizer.json": "a898ea75433890f6610f4e470b8ebeb0c21dce5c8dd61f892eb09eb5919d2e2c",
    "model.safetensors": "6fd4797bc397c3b8b55d6bb5740366b57e6a3ce91c04c77f22aafc0c128e6feb",
}


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def asset(base, name):
    path = Path(base) / name
    if digest(path) != FILES[name]:
        raise ValueError("Unexpected multilingual model revision")
    return path


class Input:
    def __init__(self, root):
        from tokenizers import Tokenizer

        self.t = Tokenizer.from_file(str(asset(root, "tokenizer.json")))
        if self.t.get_vocab_size() != 250002 or self.t.truncation or self.t.padding:
            raise ValueError("Unexpected tokenizer")

    def __call__(self, text):
        if not isinstance(text, str) or not text.strip():
            raise TypeError("Expected exactly one nonempty text")
        tokens = self.t.encode(text, add_special_tokens=False).ids
        if not tokens:
            return np.array([3], dtype="<u4")
        return np.asarray(tokens, dtype="<u4")


def view(x, n, kind, offset=0.5):
    """Return n or fewer tokens with a visible separator between discontinuous excerpts."""
    if len(x) == 0 or n < 32 or n > 512 or not 0 <= offset <= 1:
        raise ValueError("Invalid passage or view settings")
    outer = n - 2
    if kind not in ("ends", "span", "thirds", "center", "start", "finish"):
        raise ValueError("Unknown reading view")
    if kind == "center":
        # A deliberately cropped reading for shifts in lead or byline conventions.
        x = x[int(0.18 * len(x)) : max(1, int(0.82 * len(x)))]
    if len(x) <= outer:
        body = x
    elif kind == "ends":
        k = (outer - 1) * 3 // 5
        body = np.r_[x[:k], 2, x[-(outer - 1 - k) :]]
    elif kind == "thirds":
        a = (outer - 2) // 3
        b = outer - 2 - 2 * a
        i = a + round((len(x) - 2 * a - b) * offset)
        body = np.r_[x[:a], 2, x[i : i + b], 2, x[-a:]]
    else:
        pos = 0 if kind == "start" else 1 if kind == "finish" else offset
        i = round((len(x) - outer) * pos)
        body = x[i : i + outer]
    return np.concatenate(([0], body, [2])).astype(np.int32, copy=False)


def padded(rows):
    if not rows:
        raise ValueError("Empty view batch")
    x = np.ones((len(rows), 8 * ((max(map(len, rows)) + 7) // 8)), dtype=np.int64)
    for i, r in enumerate(rows):
        x[i, : len(r)] = r
    return x
