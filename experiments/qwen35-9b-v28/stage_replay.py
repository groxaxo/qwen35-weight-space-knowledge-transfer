"""Give the frozen scripts a portable layout without copying the base checkpoint."""
import argparse
from pathlib import Path
import shutil

from design import ROOT, RUN, check, model_paths, read, sha
from evaluate import REGISTRATION
from probe_score import PUBLIC_SPEC


def stage(model, output):
    protocol = read(RUN / "protocol.json")
    check(sha(RUN / "protocol.json") == REGISTRATION, "registration differs")
    check(sha(RUN / "probe/spec.json") == PUBLIC_SPEC, "probe specification differs")
    for name in protocol["model"]:
        check((model / name).is_file(), f"missing base model file {name}")
    fixtures = {}
    for arm, digest in protocol["adapters"].items():
        fixture = ROOT / "checkpoints" / f"{arm}.safetensors"
        check(sha(fixture) == digest, f"adapter {arm} differs")
        fixtures[arm] = fixture

    output.mkdir(parents=True, exist_ok=False)
    experiment = output / "v28"
    files = set(protocol["files"]) | {
        "run/protocol.json", "run/probe/spec.json", "run/probe/reference.json",
        "evaluate.py", "consensus.py", "probe_source.py", "probe_worker.py", "probe_score.py",
    }
    for name in sorted(files):
        source = ROOT / name
        destination = experiment / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)

    model_link = output / "v27" / "local-model"
    model_link.parent.mkdir()
    model_link.symlink_to(model, target_is_directory=True)
    for arm, fixture in fixtures.items():
        suffix = model_paths()[arm].relative_to(ROOT.parent)
        target = output / suffix
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(fixture, target)
    print(experiment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Pinned BF16 Qwen3.5-9B snapshot")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for the inference replay")
    args = parser.parse_args()
    stage(args.model_dir.resolve(strict=True), args.output.resolve())


if __name__ == "__main__":
    main()
