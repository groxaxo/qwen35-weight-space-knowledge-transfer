#!/usr/bin/env python3
"""Verify frozen public evidence and repository dependencies without executing them.

Standard library only. No model loads, pickle loading, downloads, or writes.
The manifest establishes byte consistency, not scientific validity or authorship.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

HERE = Path(__file__).resolve().parent
HEX = re.compile(r"[0-9a-f]{64}\Z")


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def safe_file(root: Path, relative: str) -> Path:
    """Reject absolute paths, traversal and symlinks before reading a payload."""
    if not isinstance(relative, str) or "\\" in relative:
        raise ValueError("Invalid relative path")
    part = PurePosixPath(relative)
    if part.is_absolute() or not part.parts or any(p in (".", "..") for p in part.parts):
        raise ValueError(f"Unsafe relative path: {relative!r}")
    result = root
    for component in part.parts:
        result = result / component
        if result.is_symlink():
            raise ValueError(f"Symlink not allowed in evidence/dependency: {relative}")
    if not result.is_file():
        raise ValueError(f"Missing regular file: {relative}")
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Path leaves declared root: {relative}")
    return result


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify(package: Path = HERE, repo_root: Path | None = None,
           include_dependencies: bool = True) -> dict:
    evidence = package / "evidence"
    manifest = read_json(safe_file(evidence, "MANIFEST.json"))
    if manifest.get("schema_version") != 1 or manifest.get("hash_algorithm") != "sha256":
        raise ValueError("Unsupported evidence manifest")
    expected, changed = set(), []
    for row in manifest["files"]:
        name = row["path"]
        if name in expected or name == "MANIFEST.json":
            raise ValueError(f"Duplicate or reserved manifest path: {name}")
        expected.add(name)
        path = safe_file(evidence, name)
        for key in ("original_sha256", "public_sha256"):
            if not isinstance(row[key], str) or not HEX.fullmatch(row[key]):
                raise ValueError(f"Malformed checksum: {name}")
        if path.stat().st_size != row["public_size_bytes"] or digest(path) != row["public_sha256"]:
            raise ValueError(f"Public-byte integrity failure: {name}")
        identical = row["original_sha256"] == row["public_sha256"]
        if bool(row["byte_identical"]) != identical:
            raise ValueError(f"Inconsistent byte-identical declaration: {name}")
        if identical and row["transformations"]:
            raise ValueError(f"Unexpected transformation declaration: {name}")
        if not identical:
            if not row["transformations"]:
                raise ValueError(f"Undocumented transformation: {name}")
            for transformation in row["transformations"]:
                if transformation["id"] not in manifest["transformations"] or transformation["count"] < 1:
                    raise ValueError(f"Invalid transformation declaration: {name}")
            changed.append(name)
    actual = set()
    for path in evidence.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlink present in evidence")
        if path.is_file():
            actual.add(path.relative_to(evidence).as_posix())
    if actual != expected | {"MANIFEST.json"}:
        raise ValueError(f"Evidence file set differs: {sorted(actual ^ (expected | {'MANIFEST.json'}))}")
    receipt = safe_file(evidence, "ORIGINAL_SOURCE_HASHES.json")
    if digest(receipt) != manifest["original_source_receipt_sha256"]:
        raise ValueError("Original retrieval checksum receipt changed")
    original_hashes = read_json(receipt)
    candidates = read_json(safe_file(evidence, "runs/optimization.json"))["candidates"]
    patch_hashes = {"runs/" + c["artifact"]: c["sha256"] for c in candidates}
    for row in manifest["files"]:
        original = original_hashes.get(row["path"], patch_hashes.get(row["path"]))
        if original is None and row["path"] != "ORIGINAL_SOURCE_HASHES.json":
            raise ValueError(f"No original checksum receipt: {row['path']}")
        if original is not None and row["original_sha256"] != original:
            raise ValueError(f"Original checksum receipt disagrees: {row['path']}")
    dependency_count = 0
    if include_dependencies:
        repo_root = (repo_root or package.parents[1]).resolve()
        dependencies = read_json(safe_file(package, "DEPENDENCIES.json"))
        if dependencies.get("schema_version") != 1:
            raise ValueError("Unsupported dependency manifest")
        destinations = set()
        for row in dependencies["files"]:
            relative = PurePosixPath(row["destination"])
            if ("\\" in row["destination"] or relative.is_absolute()
                    or not relative.parts or ".." in relative.parts):
                raise ValueError("Unsafe reproduction destination")
            if row["destination"] in destinations:
                raise ValueError("Duplicate reproduction destination")
            destinations.add(row["destination"])
            path = safe_file(repo_root, row["repository_path"])
            if not HEX.fullmatch(row["sha256"]) or digest(path) != row["sha256"]:
                raise ValueError(f"Repository dependency changed: {row['repository_path']}")
            dependency_count += 1
    return {"ok": True, "evidence_files_verified": len(expected),
            "byte_identical_to_original": len(expected) - len(changed),
            "documented_redacted_files": changed,
            "repository_dependencies_verified": dependency_count,
            "scope": "Byte consistency only; no GPU execution or fresh-process replay."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path)
    parser.add_argument("--evidence-only", action="store_true",
                        help="Skip external repository dependencies for a standalone evidence copy.")
    args = parser.parse_args()
    try:
        report = verify(repo_root=args.repo_root, include_dependencies=not args.evidence_only)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False))
        return 1
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
