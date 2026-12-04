"""Regrade the archived V20 generations and verify the published verdicts."""
from pathlib import Path

from evaluate_v20 import ARMS, BASE, frozen_rows, read, verdict

STUDY = Path(__file__).resolve().parents[1]


def main():
    count = 0
    for arm in (BASE, *ARMS):
        for path in sorted((STUDY / "run" / arm).glob("*_*.json")):
            if not path.name.startswith(("development_", "holdout_", "structural_holdout_")):
                continue
            split = path.stem.rsplit("_", 1)[0]
            report = read(path)
            rows = frozen_rows(STUDY / "curriculum", split)
            for row, record in zip(rows, report["predictions"], strict=True):
                expected = verdict(row, record["output"], record["hit_cap"], record["generated_tokens"])
                if expected != record:
                    raise ValueError(f"Archived verdict changed: {arm}/{row['id']}")
                count += 1
    if count != 1536:
        raise ValueError(f"Expected 1536 archived generations, got {count}")
    print(f"Verified {count} archived generations against the original scorer.")


if __name__ == "__main__":
    main()
