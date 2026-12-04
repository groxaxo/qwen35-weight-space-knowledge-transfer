"""Frozen input and result files shared by the V20 training and evaluation."""
from hashlib import sha256
import json


def frozen_rows(folder, split):
    path = folder / f"{split}.jsonl"
    raw = path.read_bytes()
    receipt = json.loads((folder / "manifest.json").read_text())[split]
    records = [json.loads(line) for line in raw.splitlines()]
    if sha256(raw).hexdigest() != receipt["sha256"] or len(records) != receipt["examples"]:
        raise ValueError(f"Frozen input differs from manifest: {path}")
    if len({row["id"] for row in records}) != len(records):
        raise ValueError(f"Duplicate input IDs: {path}")
    return records


def atomic_json(path, payload, compare=False):
    encoded = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if compare and path.exists():
        if path.read_text() != encoded:
            raise ValueError(f"Existing run has different inputs or settings: {path}")
        return
    temp = path.with_suffix(".part")
    temp.write_text(encoded)
    temp.replace(path)
