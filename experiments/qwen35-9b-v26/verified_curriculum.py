"""Generate math and reasoning tasks with machine-checkable intermediate states."""
import argparse
from fractions import Fraction
from hashlib import sha256
import json
from pathlib import Path
import random
import re


def fractions(rng, harder):
    terms = [[rng.randint(1, 23), rng.randint(2, 27)] for _ in range(3 if harder else 2)]
    for term in terms[1:]:
        term[0] *= rng.choice((-1, 1))
    scale = [rng.randint(2, 19), rng.randint(2, 19)]
    expr = " + ".join(f"({a}/{b})" for a, b in terms)
    return f"Find the exact value of ({expr}) × ({scale[0]}/{scale[1]}).", {"terms": terms, "scale": scale}


def linear_system(rng, harder):
    while True:
        a, b, c, d = (rng.randint(-12, 12) for _ in range(4))
        if all((a, b, c, d)) and a * d != b * c:
            break
    # Non-integer solutions on the structural holdout.
    if harder:
        divisor = rng.randint(2, 7)
        x, y = Fraction(rng.randint(1, 8) * divisor + 1, divisor), Fraction(rng.randint(-18, 18), divisor)
    else:
        x, y = rng.randint(-15, 15), rng.randint(-15, 15)
    u, v = str(a * x + b * y), str(c * x + d * y)
    k = rng.randint(2, 9)
    return (f"Solve ({a})x + ({b})y = {u} and ({c})x + ({d})y = {v}. Give the exact value of {k}x − y.",
            {"matrix": [a, b, c, d], "rhs": [u, v], "k": k})


def transfers(rng, harder):
    labels = list("ABCDEF" if harder else "ABCD")
    balances = {label: rng.randint(15, 70) for label in labels}
    target = rng.choice(labels)
    moves = [rng.sample(labels, 2) + [rng.randint(1, 32)] for _ in range(12 if harder else 6)]
    initial = ", ".join(f"{key}={value}" for key, value in balances.items())
    commands = ", ".join(f"{a} to {b}: {n}" for a, b, n in moves)
    prompt = (f"Initial balances are {initial}. Apply these transfers in order: {commands}. "
              f"Each transfer is capped at the source's available balance. What is the final balance of {target}?")
    return prompt, {"balances": balances, "moves": moves, "target": target}


def scheduling(rng, harder):
    labels = rng.sample(list("ABCDEFGH" if harder else "ABCDE"), 8 if harder else 5)
    tasks = {}
    for index, label in enumerate(labels):
        choices = labels[:index]
        before = sorted(rng.sample(choices, rng.randint(0, min(len(choices), 3 if harder else 2))))
        tasks[label] = {"minutes": rng.randint(1, 25), "before": before}
    rows = [f"{label}: {spec['minutes']} minutes, prerequisites {','.join(spec['before']) or 'none'}"
            for label, spec in sorted(tasks.items())]
    prompt = ("Jobs start at minute 0 and can run in parallel with unlimited workers. "
              "Each job must wait for all its prerequisites. When can every job first be complete? "
              + " | ".join(rows))
    return prompt, {"tasks": tasks}


def solve(family, spec):
    if family == "fractions":
        total = Fraction(0)
        steps = []
        for term in spec["terms"]:
            total += Fraction(*term)
            steps.append(str(total))
        return {"steps": steps, "answer": str(total * Fraction(*spec["scale"]))}
    if family == "linear_system":
        a, b, c, d = spec["matrix"]
        u, v = map(Fraction, spec["rhs"])
        det = a * d - b * c
        x, y = (d * u - b * v) / det, (a * v - c * u) / det
        return {"steps": [str(x), str(y)], "answer": str(spec["k"] * x - y)}
    if family == "transfers":
        stock = spec["balances"].copy()
        amounts = []
        for source, target, requested in spec["moves"]:
            amount = min(stock[source], requested)
            stock[source] -= amount
            stock[target] += amount
            amounts.append(str(amount))
        return {"steps": amounts, "answer": str(stock[spec["target"]])}
    if family == "scheduling":
        times = {}
        for task, job in spec["tasks"].items():
            times[task] = job["minutes"] + max((times[dep] for dep in job["before"]), default=0)
        return {"steps": {key: str(value) for key, value in sorted(times.items())},
                "answer": str(max(times.values()))}
    raise ValueError(f"Unknown family {family}")


def number(text):
    if not isinstance(text, str) or len(text) > 60 or not re.fullmatch(r"[+-]?[0-9]+(?:/[0-9]+|\.[0-9]+)?", text):
        raise ValueError("Expected a bounded numeric string")
    return Fraction(text)


def verify(family, spec, candidate):
    """Check the supplied certificate against problem invariants."""
    try:
        if not isinstance(candidate, dict) or candidate.keys() != {"steps", "answer"}:
            return False
        answer = number(candidate["answer"])
        steps = candidate["steps"]
        if family == "fractions":
            if not isinstance(steps, list) or len(steps) != len(spec["terms"]):
                return False
            previous = Fraction(0)
            for value, (n, d) in zip(steps, spec["terms"], strict=True):
                current = number(value)
                if (current - previous) * d != n:
                    return False
                previous = current
            n, d = spec["scale"]
            return answer * d == previous * n
        if family == "linear_system":
            if not isinstance(steps, list) or len(steps) != 2:
                return False
            x, y = map(number, steps)
            a, b, c, d = spec["matrix"]
            u, v = map(Fraction, spec["rhs"])
            return a * d != b * c and (a * x + b * y, c * x + d * y) == (u, v) and answer == spec["k"] * x - y
        if family == "transfers":
            if not isinstance(steps, list) or len(steps) != len(spec["moves"]):
                return False
            balances = spec["balances"].copy()
            for value, (source, target, requested) in zip(steps, spec["moves"], strict=True):
                moved = number(value)
                left = balances[source] - moved
                if moved.denominator != 1 or not (0 <= moved <= requested and left >= 0):
                    return False
                if moved < requested and left != 0:
                    return False
                balances[source] = left
                balances[target] += moved
            return answer == balances[spec["target"]]
        if family == "scheduling":
            tasks = spec["tasks"]
            if not isinstance(steps, dict) or steps.keys() != tasks.keys():
                return False
            times = {key: number(value) for key, value in steps.items()}
            for key, job in tasks.items():
                start = times[key] - job["minutes"]
                ends = [times[dep] for dep in job["before"]] + [0]
                if start not in ends or any(start < end for end in ends):
                    return False
            return answer == max(times.values())
    except (TypeError, ValueError, ZeroDivisionError):
        return False
    raise ValueError(f"Unknown family {family}")


def generate():
    families = {"math": (fractions, linear_system), "reasoning": (transfers, scheduling)}
    splits = {"train": (128, False), "development": (24, False),
              "holdout": (48, False), "structural_holdout": (48, True)}
    rows = {}
    seen = set()
    for split_index, (split, (count, harder)) in enumerate(splits.items()):
        rng = random.Random(7359120 + split_index)
        rows[split] = []
        for category, generators in families.items():
            for generator in generators:
                family = generator.__name__
                for _ in range(count):
                    for attempt in range(100):
                        prompt, spec = generator(rng, harder)
                        key = sha256(prompt.encode()).hexdigest()
                        if key not in seen:
                            break
                    else:
                        raise ValueError(f"Cannot sample a distinct prompt for {family}")
                    seen.add(key)
                    solution = solve(family, spec)
                    if not verify(family, spec, solution):
                        raise ValueError(f"Solver failed its certificate check on {key}")
                    rows[split].append({"id": key, "category": category, "family": family,
                                        "prompt": prompt, "instance": spec, "solution": solution})
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path, help="New directory for the four frozen JSONL splits")
    args = cli.parse_args()
    rows = generate()
    args.output.mkdir()
    manifest = {}
    for split, records in rows.items():
        path = args.output / f"{split}.jsonl"
        encoded = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records).encode()
        path.write_bytes(encoded)
        manifest[split] = {"examples": len(records), "sha256": sha256(encoded).hexdigest()}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
