"""Novel, free-response tasks. Each generator checks its key a second way."""
from hashlib import sha256
from itertools import combinations, permutations
from math import comb
import json
import random
import re

FRESH_SEED = 28121601
PUBLIC_SEED = 28121602
PUBLIC_REV = "9ee07bd481feebf959a6b59d61ea57bdcf30964d"
PUBLIC = {
    "boolean_expressions": "bool", "causal_judgement": "yesno", "dyck_languages": "brackets",
    "formal_fallacies": "valid", "multistep_arithmetic_two": "int", "navigate": "yesno",
    "object_counting": "int", "sports_understanding": "yesno", "web_of_lies": "yesno",
    "word_sorting": "words",
}
FORM = {
    "int": "a single signed integer, with no units", "coords": "two signed integers as x,y",
    "letters": "just the uppercase letters in order without spaces", "bool": "True or False",
    "valid": "valid or invalid", "yesno": "Yes or No", "brackets": "just the missing closing symbols",
    "words": "all the sorted words separated by spaces",
}


def require(test):
    if not test:
        raise ValueError("Solvers disagree or invalid question")


def spatial(r, style):
    x, y = r.randint(-8, 8), r.randint(-8, 8)
    h = r.randrange(4)
    pos = complex(x, y)
    direction = 1j * (-1j)**h
    moves = [(r.choice([-1, 0, 1, 2]), r.randint(2, 13)) for _ in range(r.randint(8, 11))]
    moves[0] = (r.choice([-1, 1]), moves[0][1])
    name = ("north", "east", "south", "west")[h]
    lead = [f"Start at ({x},{y}) facing {name}.",
            f"A courier faces {name} at ({x},{y})."][style]
    words, rows = {-1: "left", 0: "straight", 1: "right", 2: "about-face"}, []
    for turn, length in moves:
        h = (h+turn) % 4
        dx, dy = [(0,1), (1,0), (0,-1), (-1,0)][h]
        x += length * dx
        y += length * dy
        direction *= {0:1, -1:1j, 1:-1j, 2:-1}[turn]
        pos += direction * length
        rows.append(f"{words[turn]} {length}")
    require(pos == complex(x, y))
    question = (lead + " East increases x, north increases y. Each instruction first turns relative to "
                "the current heading (left/right 90 degrees, about-face 180, straight 0), then moves forward "
                "by the stated distance. What are the final coordinates?\n" + "; ".join(rows))
    return question, "coords", f"{x},{y}"


def sequence(r, style):
    n = 8
    seq = r.sample("ABCDEFGHJKLMNPQRST", n)
    initial = "".join(seq)
    order = list(range(n))
    moves = []
    for _ in range(r.randint(7, 9)):
        i, j = sorted(r.sample(range(n), 2))
        kind = r.randrange(3)
        if kind == 0:
            moves.append(f"swap {i+1} and {j+1}")
            seq[i], seq[j] = seq[j], seq[i]
            order = [order[j] if k == i else order[i] if k == j else order[k] for k in range(n)]
        elif kind == 1:
            moves.append(f"reverse {i+1} through {j+1}")
            seq[i:j+1] = reversed(seq[i:j+1])
            order = [order[i+j-k] if i <= k <= j else order[k] for k in range(n)]
        else:
            k = r.randint(1, 5)
            moves.append(f"rotate the entire row right {k}")
            seq = seq[-k:] + seq[:-k]
            order = [order[(p-k) % n] for p in range(n)]
    require("".join(seq) == "".join(initial[i] for i in order))
    lead = (f"Eight tiles read {initial} from left to right." if not style
            else f"The current string is {initial}.")
    return (lead + " Apply these operations in order, numbering positions from 1 on the left in the current row. "
            "Reversals include both endpoints. Rotations wrap around. Give the resulting string.\n"
            + "; ".join(moves)), "letters", "".join(seq)


def paths(r, style):
    a, b = r.randint(5, 8), r.randint(4, 7)
    blocked = sorted(r.sample([(x,y) for x in range(1,a) for y in range(1,b)], r.randint(3, 5)))
    counts = {(0,0): 1}
    for x in range(a+1):
        for y in range(b+1):
            if (x,y) != (0,0):
                counts[x,y] = (0 if (x,y) in blocked else counts.get((x-1,y),0)+counts.get((x,y-1),0))
    # Inclusion-exclusion on all monotone chains of blocked points.
    total = 0
    for size in range(len(blocked)+1):
        for subset in combinations(blocked, size):
            p = q = 0
            ways = 1
            for x, y in (*subset, (a,b)):
                if x < p or y < q:
                    ways = 0
                    break
                ways *= comb(x-p+y-q, x-p)
                p, q = x, y
            total += (-1)**size * ways
    require(total == counts[a,b] and total > 0)
    bad = ", ".join(f"({x},{y})" for x,y in blocked)
    return (["A robot is on an integer lattice.", "A token walks across grid intersections."][style]
            + f" From (0,0) to ({a},{b}) each move adds one to either x or y, leaving the other unchanged."
            + f" The points {bad} cannot be visited. How many distinct paths reach the destination?"), "int", str(total)


def trace(r, style):
    a, b = r.sample(range(2, 19), 2)
    u, v, mod, k = r.randint(2, 6), r.randint(2, 7), r.choice([17,19,23,29]), r.randint(2, 5)
    stream = [r.randint(1,9) for _ in range(r.randint(6,9))]
    code = (f"a, b = {a}, {b}\nfor n in {stream}:\n"
            f"    if (n + b) % {k} == 0:\n        a = (a + {u} * n) % {mod}\n"
            f"    else:\n        b = (a + b + n) % {mod}\n"
            f"    a, b = b, (a + {v} * b) % {mod}\nprint(100 * a + b)")
    # Direct simulation and equivalent one-step recurrence.
    x, y = a, b
    for n in stream:
        if (n+b) % k == 0:
            a = (a + u*n) % mod
        else:
            b = (a+b+n) % mod
        a, b = b, (a+v*b) % mod
        if divmod(n+y,k)[1] == 0:
            x, y = y, divmod(x+u*n+v*y, mod)[1]
        else:
            x, y = divmod(x+y+n,mod)[1], divmod((1+v)*x+v*(y+n),mod)[1]
    require((a,b) == (x,y))
    return (["What integer does this Python code print?", "Trace this Python loop and give the printed integer."][style]
            + "\n" + code), "int", str(a*100+b)


def deduction(r, style):
    letters = "ABCDEF"
    solution = r.sample(letters, 6)
    if style:
        lead = "Six runners A through F finished a race without ties. Positions start at 1 for the first finisher."
        term = "finishing"
    else:
        lead = "Six talks A through F occur in distinct slots 1 to 6."
        term = "chronological"
    constraints = []
    for i, x in enumerate(solution):
        for j in range(i+1,6):
            y = solution[j]
            constraints.append((x, y, "earlier", 0))
            constraints.append((x, y, "gap", j-i))
            if j-i > 1:
                constraints.append((x,y,"apart",0))
    r.shuffle(constraints)
    def holds(row, clue):
        x,y,kind,d = clue
        diff = row.index(y)-row.index(x)
        return diff > 0 if kind=="earlier" else abs(diff)==d if kind=="gap" else abs(diff)>1
    options = list(permutations(letters))
    chosen = []
    for clue in constraints:
        keep = [order for order in options if holds(order, clue)]
        if len(keep) < len(options):
            chosen.append(clue)
            options = keep
        if len(options)==1:
            break
    require(options==[tuple(solution)])
    r.shuffle(chosen)
    lines = []
    for x,y,kind,d in chosen:
        if kind=="earlier":
            lines.append(f"{x} is before {y}.")
        elif kind=="gap":
            lines.append(f"The absolute difference between the positions of {x} and {y} is {d}.")
        else:
            lines.append(f"{x} and {y} are not adjacent.")
    return (lead + f" Find the unique {term} order from first to last.\n" + " ".join(lines)), "letters", "".join(solution)


def rules(r, style):
    while True:
        labels = list("ABCDEFGHIJKLMN")
        order = r.sample(labels, len(labels))
        facts = set(order[:3])
        ruleset = []
        for i in range(4,len(order)):
            for _ in range(r.randint(1,2)):
                sources = sorted(r.sample(order[:i], r.randint(1,3)))
                ruleset.append((tuple(sources),order[i]))
        ruleset = list(dict.fromkeys(ruleset))
        known = set(facts)
        for left, right in ruleset:
            if all(x in known for x in left):
                known.add(right)
        r.shuffle(ruleset)
        reached = set(facts)
        rounds = 0
        while True:
            extra = {b for aa,b in ruleset if set(aa) <= reached} - reached
            if not extra:
                break
            rounds += 1
            reached.update(extra)
        require(known==reached)
        if 7<=len(known)<=11 and rounds>=3:
            break
    lead = ["A rule engine starts with only", "The only initially lit indicators are"][style]
    edges = "; ".join(" & ".join(aa)+" -> "+b for aa,b in ruleset)
    return (lead+" "+", ".join(sorted(facts))+". An arrow activates its right side when ALL labels "
            "on the left are active. Activations persist. Repeat until nothing changes. "
            "Which labels are active then? Include the initial labels, in alphabetical order.\n"+edges,
            "letters","".join(sorted(known)))


FAMILIES = (spatial, sequence, paths, trace, deduction, rules)


def fingerprint(prompt):
    return sha256(re.sub(r"\s+", " ", prompt.strip()).casefold().encode()).hexdigest()


def fresh(seed=FRESH_SEED, per_family=40):
    rng = random.Random(seed)
    rows = []
    for fn in FAMILIES:
        for i in range(per_family):
            prompt, form, answer = fn(rng, i % 2)
            rows.append(dict(id=fingerprint(prompt), question=prompt, form=form, answer=answer,
                             family=fn.__name__, style=i%2, split="fresh"))
    rng.shuffle(rows)
    require(len({r["id"] for r in rows})==len(rows))
    return rows


def public(directory):
    rng = random.Random(PUBLIC_SEED)
    rows = []
    for name, form in PUBLIC.items():
        ds = json.loads((directory/"bbh"/(name+".json")).read_text())["examples"]
        seen = set()
        for index in rng.sample(range(len(ds)), len(ds)):
            item = ds[index]
            ident = fingerprint(item["input"])
            if ident in seen:
                continue
            rows.append(dict(id=ident, question=item["input"], form=form, answer=item["target"],
                             family=name, index=index, split="bbh"))
            seen.add(ident)
            if len(seen)==20:
                break
    require(len(rows)==200 and len({r["id"] for r in rows})==len(rows))
    rng.shuffle(rows)
    return rows
