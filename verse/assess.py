"""Iterate the labeled training partitions."""

import json
from pathlib import Path


def rows(path):
    with Path(path).open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)
