"""Write an audit record atomically with deterministic JSON encoding."""

import json


def save(file, data):
    body = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
    tmp = file.with_name(file.name + ".part")
    with tmp.open("x", encoding="utf-8", newline="\n") as writer:
        writer.write(body + "\n")
    tmp.replace(file)
