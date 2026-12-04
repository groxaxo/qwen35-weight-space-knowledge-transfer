#!/usr/bin/env python3
"""Stage frozen feedback-resynthesis inputs in a NEW workspace; CPU/stdlib only.

Prepare the named V5 sibling with the repository's existing V5 preparation
helper first. This utility downloads nothing, imports no model code, changes
no V5 files, and copies no generated candidates or final experiment results.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys

V5_NAME = "qwen35-transfer-v5-3090-20261203"

def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def read(path):
    return json.loads(path.read_text(encoding="utf-8"))

def source_file(root, name):
    rel = PurePosixPath(name)
    if "\\" in name or rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ValueError("Unsafe source-relative path: " + name)
    path = root.joinpath(*rel.parts)
    if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root):
        raise ValueError("Expected a regular source file: " + name)
    return path

def check_hash(path, expected):
    if digest(path) != expected:
        raise ValueError("SHA-256 mismatch: " + str(path))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="Verify inputs and plan without writing.")
    args = parser.parse_args()
    try:
        source = args.source.expanduser().resolve()
        candidate = args.destination.expanduser().absolute()
        if candidate.is_symlink():
            raise ValueError("Destination must not be a symlink")
        destination = candidate.resolve()
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError("Destination and frozen source must not overlap")
        if candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
            raise ValueError("Destination must be new or completely empty")
        p = read(source_file(source, "protocol.json"))
        info = read(source_file(source, "runs/run_info.json"))
        parent = read(source_file(source, "PARENT_RECEIPT.json"))
        environment = read(source_file(source, "runs/environment_receipt.json"))
        check_hash(source_file(source, "protocol.json"), info["protocol_sha256"])
        check_hash(source_file(source, "run_pilot.py"), info["runner_sha256"])
        for name, expected in p["source_hashes"].items():
            check_hash(source_file(source, name), expected)
        for name, expected in p["data_sha256"].items():
            check_hash(source_file(source, name + ".json"), expected)
        for name, field in (("preflight", "reused_preflight_sha256"),
                            ("fixture_probe", "reused_fixture_probe_sha256")):
            check_hash(source_file(source, "runs/" + name + ".json"), parent[field])
        v5 = destination.parent / V5_NAME
        if destination == v5 or not (v5 / "run_v5.py").is_file():
            raise ValueError("Prepare the V5 sibling first: " + str(v5))
        for name in ("source_v3/common.py", "source_v3/keyed_memory.py", "source_v3/scoring.py"):
            if not (v5 / name).is_file():
                raise ValueError("V5 preparation dependency is missing: " + name)
        for name, expected in environment["imported_helpers_sha256"].items():
            check_hash(source_file(v5, name), expected)
        check_hash(v5 / "runs/v5_step350.npz", p["baseline_v5_sha256"])
        imported = read(v5 / "runs/import_receipt.json")["models"]
        if imported != info["model_hashes"]:
            raise ValueError("V5 import receipt differs from measured model hashes")
        for role, directory in (("student", "student08b"), ("teacher", "teacher4b")):
            model = v5 / "models" / directory
            for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
                if not (model / name).is_file():
                    raise ValueError("Missing local model input: " + str(model / name))
            for name, expected in imported[role].items():
                check_hash(model / name, expected)
        names = set(p["source_hashes"])
        names.update(n + ".json" for n in p["data_sha256"])
        names.update(("protocol.json", "PARENT_RECEIPT.json", "run_pilot.py",
                      "audit_results.py", "runs/preflight.json", "runs/fixture_probe.json"))
        for name in ("test_controller.py", "test_32k_budget.py", "fixture_probe.py",
                     "REPRODUCE.md", "stage_fresh_run.py"):
            if (source / name).is_file():
                names.add(name)
        plan = [(source_file(source, name), name) for name in sorted(names)]
        hashes = {name: digest(path) for path, name in plan}
        receipt = {"schema_version": 1, "source": str(source), "destination": str(destination),
                   "v5_workspace": str(v5), "dry_run": args.dry_run,
                   "copied_sha256": hashes, "files_to_copy": len(plan),
                   "source_run_info_sha256": digest(source_file(source, "runs/run_info.json")),
                   "source_environment_receipt_sha256": digest(source_file(source, "runs/environment_receipt.json")),
                   "imported_helpers_verified": True,
                   "model_shards_verified": True, "protocol_preserved": True,
                   "generation_outputs_copied": False, "gpu_executed": False,
                   "candidate_code_executed": False, "downloads_performed": False}
        if args.dry_run:
            print(json.dumps(receipt, indent=2))
            return 0
        destination.mkdir(parents=True, exist_ok=True)
        if any(destination.iterdir()):
            raise ValueError("Destination changed after validation; refusing to write")
        for path, name in plan:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with path.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            check_hash(target, hashes[name])
        with (destination / "STAGING_RECEIPT.json").open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}), file=sys.stderr)
        return 1

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
