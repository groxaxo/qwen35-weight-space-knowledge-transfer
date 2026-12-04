"""Construct a fresh answer-checked math, logic, and reasoning benchmark."""

import itertools
import random
from collections import Counter
from fractions import Fraction
from math import comb

SEED = 435904026
LABELS = tuple("ABCDEFG")
PER_FAMILY = 2000


def yes(value):
    return "YES" if value else "NO"


def precedence(rng):
    labels = rng.sample(LABELS, 7)
    pairs = rng.sample(list(itertools.combinations(labels, 2)), rng.randint(6, 15))
    a, b = rng.sample(labels, 2)
    edges = ", ".join(f"{x} before {y}" for x, y in pairs)
    counterexample = any(
        order.index(b) < order.index(a) and all(order.index(x) < order.index(y) for x, y in pairs)
        for order in itertools.permutations(labels)
    )
    return f"Seven jobs have these ordering rules: {edges}. Must {a} occur before {b} in every valid schedule?", yes(not counterexample), "yes_no"


def horn_rules(rng):
    facts = rng.sample(LABELS, rng.randint(1, 4))
    rules = []
    while len(rules) < 9:
        a, b, c = rng.sample(LABELS, 3)
        rule = (min(a, b), max(a, b), c)
        if rule not in rules:
            rules.append(rule)
    target = rng.choice([label for label in LABELS if label not in facts])
    known = set(facts)
    for _ in LABELS:
        known.update(c for a, b, c in rules if a in known and b in known)
    description = "; ".join(f"{a} and {b} imply {c}" for a, b, c in rules)
    return f"Facts: {', '.join(facts)}. Rules: {description}. Using only forward chaining, is {target} derivable?", yes(target in known), "yes_no"


def boolean_circuit(rng):
    values = {key: bool(rng.randrange(2)) for key in LABELS[:3]}
    givens = ", ".join(f"{k}={int(v)}" for k, v in values.items())
    steps = []
    truth_functions = {"AND": lambda a, b: a and b, "OR": lambda a, b: a or b,
                       "XOR": lambda a, b: a != b, "NAND": lambda a, b: not (a and b)}
    for label in LABELS[3:]:
        a, b = rng.sample(list(values), 2)
        operator = rng.choice(tuple(truth_functions))
        values[label] = truth_functions[operator](values[a], values[b])
        steps.append(f"{label} = {a} {operator} {b}")
    return f"Boolean inputs: {givens}. Gates in evaluation order: {'; '.join(steps)}. What is G as an integer bit?", int(values["G"]), "number"


def clauses(rng):
    variables = LABELS[:5]
    clauses = [
        tuple((variable, bool(rng.randrange(2))) for variable in rng.sample(variables, 3))
        for _ in range(rng.randint(4, 9))
    ]
    description = " AND ".join("(" + " OR ".join(a if v else "NOT " + a for a, v in clause) + ")" for clause in clauses)
    models = (
        dict(zip(variables, bits, strict=True)) for bits in itertools.product((False, True), repeat=5)
    )
    count = sum(all(any(values[var] == sign for var, sign in clause) for clause in clauses) for values in models)
    return f"Five Boolean variables A through E can each be true or false. How many assignments satisfy {description}?", count, "number"


def statements(rng):
    people = LABELS[:5]
    statements = {
        name: (rng.choice([x for x in people if x != name]), bool(rng.getrandbits(1)))
        for name in people
    }
    count = 0
    for bits in itertools.product((False, True), repeat=len(people)):
        types = dict(zip(people, bits, strict=True))
        count += all(types[speaker] == (types[target] == honest) for speaker, (target, honest) in statements.items())
    description = "; ".join(f"{speaker} says {target} is a {'truth-teller' if honest else 'liar'}"
                            for speaker, (target, honest) in statements.items())
    return f"Each of A through E is either a truth-teller or a liar, and each person made exactly one statement: {description}. How many assignments of types are consistent?", count, "number"


def fractions(rng):
    a, b, c, d, e, f = (rng.randint(2, 29) for _ in range(6))
    sign = rng.choice((-1, 1))
    left = Fraction(a, b) + sign * Fraction(c, d)
    return f"Evaluate ({a}/{b} {'+' if sign == 1 else '−'} {c}/{d}) × ({e}/{f}).", left * Fraction(e, f), "number"


def linear_system(rng):
    while True:
        a, b, c, d = (rng.randint(-14, 14) for _ in range(4))
        if all((a, b, c, d)) and a*d != b*c:
            break
    x, y = (rng.randint(-15, 15) for _ in range(2))
    k = rng.randint(2, 8)
    return f"Real numbers x and y satisfy ({a})x + ({b})y = {a*x+b*y} and ({c})x + ({d})y = {c*x+d*y}. Find {k}x − y.", k*x-y, "number"


def combinations(rng):
    total, kinds, required = rng.randint(12, 115), rng.randint(3, 9), rng.randint(1, 8)
    total += kinds * required
    remaining = total - kinds * required
    return f"Distribute {total} identical tokens among {kinds} labeled boxes, each with at least {required} tokens. How many distributions are possible?", comb(remaining+kinds-1, kinds-1), "number"


def integral(rng):
    a, b, c = (rng.randint(-11, 11) for _ in range(3))
    while a == 0:
        a = rng.randint(-11, 11)
    lower = rng.randint(-8, 4)
    upper = lower + rng.randint(1, 8)

    def antiderivative(x):
        return Fraction(a*x**3, 3) + Fraction(b*x*x, 2) + c*x

    return f"Find the exact definite integral of ({a})x² + ({b})x + ({c}) from x={lower} to x={upper}.", antiderivative(upper) - antiderivative(lower), "number"


def probability(rng):
    r, b, g = (rng.randint(3, 31) for _ in range(3))
    total = r + b + g
    return f"A bag holds {r} red, {b} blue, and {g} green beads. Two beads are drawn without replacement. What is the probability exactly one is green?", Fraction(2*g*(r+b), total*(total-1)), "number"


def scheduling(rng):
    duration = {key: rng.randint(2, 22) for key in LABELS}
    dependencies = {key: rng.sample(LABELS[:i], rng.randrange(min(3, i)+1)) for i, key in enumerate(LABELS)}
    finish = {}
    for task, prerequisites in dependencies.items():
        finish[task] = max((finish[x] for x in prerequisites), default=0) + duration[task]
    text = "; ".join(f"{key} takes {duration[key]} minutes and "
                     + (f"requires {', '.join(requirements)}" if requirements else "has no prerequisites")
                     for key, requirements in dependencies.items())
    return f"Jobs can run in parallel with unlimited workers. A job starts only when all prerequisites are finished. Start at minute 0. {text}. What is the earliest minute all jobs can finish?", max(finish.values()), "number"


def transfers(rng):
    names = LABELS[:4]
    stock = {key: rng.randint(24, 70) for key in names}
    start = ", ".join(f"{key}={stock[key]}" for key in names)
    steps = []
    for _ in range(9):
        source, recipient = rng.sample(names, 2)
        amount = rng.randint(1, 30)
        moved = min(amount, stock[source])
        stock[source] -= moved
        stock[recipient] += moved
        steps.append(f"{source} to {recipient}: {amount}")
    target = rng.choice(names)
    return f"Account balances start at {start}. Execute transfers in order: {'; '.join(steps)}. If a source has less than requested, transfer its entire balance. How many units end in {target}?", stock[target], "number"


def routes(rng):
    vertices = LABELS[:6]
    edges = list(zip(vertices, vertices[1:], strict=False))
    edges += rng.sample([p for p in itertools.combinations(vertices, 2) if p not in edges], rng.randint(4, 8))
    weights = {tuple(sorted(edge)): rng.randint(2, 30) for edge in edges}
    table = "; ".join(f"{a}–{b}: {v}" for (a, b), v in weights.items())
    distances = {key: 100000 for key in vertices}
    distances["A"] = 0
    for _ in vertices:
        for (a, b), length in weights.items():
            distances[a] = min(distances[a], distances[b] + length)
            distances[b] = min(distances[b], distances[a] + length)
    return f"The following bidirectional roads have travel times in minutes: {table}. What is the shortest travel time from A to F?", distances["F"], "number"


def eligibility(rng):
    minimum, cap = rng.randint(21, 65), rng.randint(6, 25)
    rows = [(rng.randint(10, 90), rng.randint(0, 35), bool(rng.getrandbits(1)), bool(rng.getrandbits(1)))
            for _ in range(rng.randint(7, 10))]
    count = sum(not penalty and (expedited or (score >= minimum and days <= cap))
                for score, days, expedited, penalty in rows)
    text = "; ".join(f"({score}, {days}, {yes(expedited)}, {yes(penalty)})"
                     for score, days, expedited, penalty in rows)
    return f"An application is rejected if flagged. Otherwise it is accepted if expedited, or if its score is at least {minimum} and age is at most {cap} days. Entries are (score, age in days, expedited, flagged): {text}. How many are accepted?", count, "number"


def registers(rng):
    x, y = rng.randint(2, 35), rng.randint(2, 35)
    start = f"x={x}, y={y}"
    lines = []
    for _ in range(7):
        divisor, adjust = rng.randint(2, 8), rng.randint(1, 15)
        if rng.getrandbits(1):
            lines.append(f"if x is divisible by {divisor}, set y = y + x; otherwise set x = x + {adjust}")
            if x % divisor == 0:
                y += x
            else:
                x += adjust
        else:
            lines.append(f"if y is divisible by {divisor}, set x = x + y; otherwise set y = y + {adjust}")
            if y % divisor == 0:
                x += y
            else:
                y += adjust
    return f"Start with {start}. Apply these rules once each, in order, using the current values: {'; '.join(lines)}. What is final x + y?", x + y, "number"


FAMILIES = {
    "logic": (precedence, horn_rules, boolean_circuit, clauses, statements),
    "math": (fractions, linear_system, combinations, integral, probability),
    "reasoning": (scheduling, transfers, routes, eligibility, registers),
}


def cases():
    rng = random.Random(SEED)
    output = []
    prompts = set()
    for category, families in FAMILIES.items():
        for family in families:
            for ordinal in range(PER_FAMILY):
                for _ in range(500):
                    prompt, expected, answer_type = family(rng)
                    expected = str(expected)
                    if answer_type == "yes_no" and expected != yes(ordinal % 2 == 0):
                        continue
                    if prompt not in prompts:
                        break
                else:
                    raise RuntimeError(f"Unable to sample distinct items for {category}/{family.__name__}")
                prompts.add(prompt)
                instruction = ("Reply with only YES or NO." if answer_type == "yes_no"
                               else "Reply with only the final number, as an integer or exact fraction.")
                output.append({"id": f"{category}-{family.__name__}-{ordinal+1:04d}", "kind": category,
                               "category": category, "family": family.__name__, "prompt": f"{prompt}\n\n{instruction}",
                               "answer_type": answer_type, "expected": expected})
    assert Counter(row["category"] for row in output) == dict.fromkeys(FAMILIES, 10000)
    return output
