"""Iterate JSON arrays one item at a time without retaining the other records."""

import json
from pathlib import Path


def items(path: Path, chunk: int = 65536):
    if not 1 <= chunk <= 16777216:
        raise ValueError("invalid read size")
    decoder = json.JSONDecoder()
    with path.open(encoding="utf-8-sig") as f:
        data = ""
        end = False

        def refill():
            nonlocal data, end
            part = f.read(chunk)
            if not part:
                end = True
            data += part

        def trim():
            nonlocal data
            data = data.lstrip()
            while not data and not end:
                refill()
                data = data.lstrip()

        trim()
        if not data.startswith("["):
            raise ValueError("expected array")
        data = data[1:]
        first = True
        while True:
            trim()
            if data.startswith("]"):
                if data[1:].strip() or f.read().strip():
                    raise ValueError("trailing data")
                return
            if not first:
                if not data.startswith(","):
                    raise ValueError("missing comma")
                data = data[1:]
                trim()
            first = False
            if not data.startswith("{"):
                raise ValueError("expected object")
            while True:
                try:
                    record, pos = decoder.raw_decode(data)
                except json.JSONDecodeError:
                    if end or len(data) > 40_000_000:
                        raise
                    refill()
                    continue
                break
            data = data[pos:]
            yield record
