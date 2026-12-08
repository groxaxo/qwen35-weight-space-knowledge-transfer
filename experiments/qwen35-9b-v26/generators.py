"""Generate the four hard problem families used in the V26 pilot."""
from fractions import Fraction


def scheduling(rng):
    labels = rng.sample(list("ABCDEFGHIJKLMNOPQRSTUV"), rng.randint(15, 20))
    jobs = {}
    for index, label in enumerate(labels):
        dependencies = rng.sample(labels[:index], min(index, rng.randint(2, 4)))
        jobs[label] = {"minutes": rng.randint(11, 95), "before": sorted(dependencies)}
    shown = labels.copy()
    rng.shuffle(shown)
    rows = [f"{label}: {jobs[label]['minutes']} minutes, after "
            f"{', '.join(jobs[label]['before']) or 'no jobs'}." for label in shown]
    return ("All jobs start as soon as their prerequisites are complete, with unlimited parallel workers. "
            "The clock starts at zero. When is the entire project complete?\n" + "\n".join(rows), {"tasks": jobs})


def transfers(rng):
    accounts = list("ABCDEFGH")
    balances = {label: rng.randint(30, 160) for label in accounts}
    moves = []
    for index in range(rng.randint(20, 28)):
        source = moves[-1][1] if index % 3 == 1 else rng.choice(accounts)
        target = rng.choice([label for label in accounts if label != source])
        moves.append([source, target, rng.randint(27, 170)])
    final = rng.choice(accounts)
    rows = [f"{i}. Send up to {amount} from {source} to {target}."
            for i, (source, target, amount) in enumerate(moves, 1)]
    initial = ", ".join(f"{label}={value}" for label, value in balances.items())
    return (f"Starting balances are {initial}. Execute the transfers in order. "
            f"When funds are insufficient, send the available balance. Find the ending balance in {final}.\n"
            + "\n".join(rows), {"balances": balances, "moves": moves, "target": final})


def fractions(rng):
    terms = [[rng.choice((-1, 1)) * rng.randint(11, 79), denominator]
             for denominator in rng.sample([23, 29, 31, 37, 41, 43, 47, 53, 59, 61], rng.randint(5, 6))]
    scale = rng.sample([13, 17, 19, 67, 71, 73, 79], 2)
    expression = " + ".join(f"({a}/{b})" for a, b in terms)
    return (f"Compute the running sum of {expression}, then multiply it by ({scale[0]}/{scale[1]}). "
            "Give the exact result.", {"terms": terms, "scale": scale})


def linear_system(rng):
    while True:
        a, b = rng.sample(range(17, 68), 2)
        scale = rng.randint(2, 5)
        c, d = a * scale + rng.randint(-4, 4), b * scale + rng.randint(-4, 4)
        if 1 <= abs(a * d - b * c) <= 150:
            break
    p, q = rng.sample([11, 13, 17, 19, 23, 29], 2)
    x, y = Fraction(rng.randint(23, 200), p), Fraction(-rng.randint(23, 200), q)
    u, v = str(a * x + b * y), str(c * x + d * y)
    k = rng.randint(7, 21)
    return (f"Solve ({a})x + ({b})y = {u} and ({c})x + ({d})y = {v}. Give the exact value of {k}x − y.",
            {"matrix": [a, b, c, d], "rhs": [u, v], "k": k})
