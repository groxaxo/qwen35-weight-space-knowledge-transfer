#!/usr/bin/env python3
"""Prepare a NEW empty V5 workspace; never run training or download models.

Only public checked files are copied. Original inputs/code/results are retained
in reference_v5/, while runs/ starts empty. Model directories, if supplied, are
verified against the original shard receipt and linked without changing them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import sys

sys.dont_write_bytecode = True
from check_integrity import HERE, digest, read_json, safe_file, verify

CORE = ("run_v5.py", "build_v5_data.py", "training.json", "validation.json",
        "sealed_test.json", "protocol.json")


def destination_path(root: Path, relative: str) -> Path:
    rel = PurePosixPath(relative)
    if "\\" in relative or rel.is_absolute() or not rel.parts or ".." in rel.parts:
        raise ValueError(f"Unsafe destination path: {relative}")
    return root.joinpath(*rel.parts)


def validate_destination(destination: Path) -> Path:
    candidate = destination.expanduser().absolute()
    if candidate.is_symlink():
        raise ValueError("Destination must not be a symlink")
    resolved = candidate.resolve()
    if resolved.is_relative_to((HERE / "evidence").resolve()):
        raise ValueError("Destination must be outside the frozen evidence directory")
    if candidate.exists() and (not candidate.is_dir() or any(candidate.iterdir())):
        raise ValueError("Destination must be new or an entirely empty directory")
    return resolved


def model_info(role: str, directory: Path | None, evidence: Path) -> dict:
    expected = read_json(evidence / "runs/import_receipt.json")["models"][role]
    config = read_json(evidence / "source_v3/experiment.json")
    info = {"role": role, "revision": config[role + "_revision"],
            "expected_shard_sha256": expected, "provided": directory is not None}
    if directory is None:
        return info
    directory = directory.expanduser().resolve()
    if not directory.is_dir():
        raise ValueError(f"{role} model directory does not exist")
    for name, sha in expected.items():
        path = directory / name
        if not path.is_file() or digest(path) != sha:
            raise ValueError(f"{role} model shard missing or different: {name}")
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (directory / name).is_file():
            raise ValueError(f"{role} model directory lacks {name}")
    if role == "student" and digest(directory / "config.json") != digest(evidence / "models/student08b/config.json"):
        raise ValueError("Student config differs from the imported V5 config")
    info.update({"directory": str(directory), "shard_hashes_verified": True,
                 "tokenizer_hashes_recorded_by_original_run": False})
    return info


def plan_files(repo_root: Path) -> list[tuple[Path, str]]:
    evidence = HERE / "evidence"
    plan = [(safe_file(evidence, name), name) for name in CORE]
    manifest = read_json(evidence / "MANIFEST.json")
    for row in manifest["files"]:
        name = row["path"]
        plan.append((safe_file(evidence, name), "reference_v5/" + name))
        if name.startswith("source_v3/"):
            plan.append((safe_file(evidence, name), name))
        if name.startswith("source_followup/"):
            plan.append((safe_file(evidence, name), name))
    plan.append((evidence / "MANIFEST.json", "reference_v5/MANIFEST.json"))
    dependencies = read_json(HERE / "DEPENDENCIES.json")
    for row in dependencies["files"]:
        plan.append((safe_file(repo_root, row["repository_path"]), row["destination"]))
    plan.append((safe_file(HERE, "replay_v5.py"), "replay_v5.py"))
    names = [name for _, name in plan]
    if len(names) != len(set(names)):
        raise ValueError("Two sources map to the same prepared path")
    for _, name in plan:
        destination_path(Path("/new-workspace"), name)
    return plan


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path,
                        help="A new directory or an existing completely empty directory.")
    parser.add_argument("--repo-root", type=Path, default=HERE.parents[1])
    parser.add_argument("--student-model", type=Path)
    parser.add_argument("--teacher-model", type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="Verify files, model inputs and plan; write nothing.")
    args = parser.parse_args()
    if args.destination is None:
        parser.print_help()
        print("\nPreparation only. Supply original imported model directories when available; no model is downloaded.")
        print("See REPRODUCE.md for pinned revisions, recorded software and separate CPU/GPU commands.")
        return 0
    try:
        destination = validate_destination(args.destination)
        repo = args.repo_root.expanduser().resolve()
        checked = verify(repo_root=repo)
        models = [model_info("student", args.student_model, HERE / "evidence"),
                  model_info("teacher", args.teacher_model, HERE / "evidence")]
        for model in models:
            if model["provided"] and Path(model["directory"]).is_relative_to(destination):
                raise ValueError("Model directory must not be within the new output workspace")
        plan = plan_files(repo)
        receipt = {"schema_version": 1, "dry_run": args.dry_run,
                   "destination": str(destination), "files_to_copy": len(plan),
                   "copied_bytes": sum(source.stat().st_size for source, _ in plan),
                   "evidence_integrity": checked, "models": models,
                   "all_model_directories_supplied": all(m["provided"] for m in models),
                   "gpu_environment_checked": False,
                   "gpu_executed": False, "downloads_performed": False,
                   "fresh_process_replay_certified": False,
                   "source_package_manifest_sha256": digest(HERE / "evidence/MANIFEST.json")}
        if args.dry_run:
            print(json.dumps(receipt, ensure_ascii=False, indent=2))
            return 0
        destination.mkdir(parents=True, exist_ok=True)
        if any(destination.iterdir()):
            raise ValueError("Destination changed after preflight; refusing to write")
        for source, relative in plan:
            target = destination_path(destination, relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            # 'xb' prevents accidental replacement even in a newly prepared tree.
            with source.open("rb") as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            if digest(target) != digest(source):
                raise ValueError(f"Copy verification failed: {relative}")
        (destination / "runs").mkdir()
        (destination / "models").mkdir()
        for model in models:
            if model["provided"]:
                name = "student08b" if model["role"] == "student" else "teacher4b"
                (destination / "models" / name).symlink_to(model["directory"], target_is_directory=True)
        (destination / "models/README.md").write_text(
            "# Model directories\n\nThe original model weights are not distributed here.\n"
            "The V5 runner expects models/student08b and models/teacher4b.\n"
            "Use original imported model directories matching the revisions and shard hashes\n"
            "in ../reference_v5/source_v3/experiment.json and ../reference_v5/runs/import_receipt.json.\n"
            "The runner instantiates Qwen3_5ForCausalLM, using the text model only.\n"
            "A different model revision or repack may not have the recorded shard bytes.\n"
            "This preparation step does not download, load or alter any model.\n",
            encoding="utf-8")
        (destination / "PREPARATION_RECEIPT.json").write_text(
            json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        if not receipt["all_model_directories_supplied"]:
            print("Prepared data/code only. Supply the missing original model directories before GPU execution.")
        print("No GPU or software-environment compatibility checks were performed.")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
