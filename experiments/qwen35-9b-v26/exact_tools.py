"""Execute a bounded exact calculation using only arguments emitted by a model."""
from fractions import Fraction
from graphlib import TopologicalSorter
import json
import re

from verified_curriculum import number, solve, verify


DESCRIPTION = """You may answer directly or request one exact calculation. For a calculation, end your message with `Tool: ` followed by one JSON object with keys `op` and `args`. After the calculation turn, give your final answer. Use the problem text to fill in all arguments.

Available operations and argument shapes:
- `scheduling`: `{"tasks":{"A":{"minutes":5,"before":[]},"B":{"minutes":7,"before":["A"]}}}`. Computes project completion time with unlimited workers.
- `transfers`: `{"balances":{"A":7,"B":3},"moves":[["A","B",9]],"target":"B"}`. Executes capped transfers in order and returns the requested account balance.
- `fractions`: `{"terms":[[1,2],[-1,7]],"scale":[5,3]}`. Adds the listed fractions and multiplies by the scale.
- `linear_system`: `{"matrix":[2,3,7,-1],"rhs":["9/2","-3"],"k":4}`. Uses the two matrix rows as coefficients of x and y and returns k*x-y.

For a direct or final answer, end with `Final answer: ` followed by one exact number."""
TOOL_LINE = re.compile(r"(?im)^\s*\**tool\s*:\s*\**[ \t]*")


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Repeated JSON key")
    return obj


def require_keys(value, *keys):
    if not isinstance(value, dict) or value.keys() != set(keys):
        raise ValueError("Unexpected fields")


def whole(value, low=-10**9, high=10**9):
    if isinstance(value, str) and re.fullmatch(r"[+-]?\d{1,10}", value):
        value = int(value)
    if type(value) is not int or not low <= value <= high:
        raise ValueError("Expected a bounded integer")
    return value


def items(value, low, high):
    if not isinstance(value, list) or not low <= len(value) <= high:
        raise ValueError("Unexpected array size")
    return value


def labels(value):
    if not isinstance(value, dict) or not 1 <= len(value) <= 32:
        raise ValueError("Unexpected map size")
    if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,11}", key) for key in value):
        raise ValueError("Invalid name")
    return value


def fraction_pair(pair):
    n, d = items(pair, 2, 2)
    return [whole(n), whole(d, 1)]


def schedule_args(args):
    require_keys(args, "tasks")
    tasks = labels(args["tasks"])
    specs = {}
    for key, job in tasks.items():
        require_keys(job, "minutes", "before")
        before = items(job["before"], 0, 31)
        if any(not isinstance(label, str) or label not in tasks for label in before) or len(set(before)) != len(before):
            raise ValueError("Unknown or repeated prerequisite")
        specs[key] = {"minutes": whole(job["minutes"], 1), "before": sorted(before)}
    order = TopologicalSorter({key: job["before"] for key,job in specs.items()}).static_order()
    return {"tasks": {key:specs[key] for key in order}}


def transfer_args(args):
    require_keys(args, "balances", "moves", "target")
    balances = {key:whole(value, 0) for key,value in labels(args["balances"]).items()}
    moves = []
    for move in items(args["moves"], 1, 40):
        source, dest, amount = items(move, 3, 3)
        if any(not isinstance(label,str) or label not in balances for label in (source,dest)) or source == dest:
            raise ValueError("Invalid transfer accounts")
        moves.append([source,dest,whole(amount, 0)])
    target = args["target"]
    if not isinstance(target,str) or target not in balances:
        raise ValueError("Unknown final account")
    return {"balances":balances,"moves":moves,"target":target}


def fraction_args(args):
    require_keys(args, "terms", "scale")
    return {"terms":[fraction_pair(pair) for pair in items(args["terms"], 1, 16)],
            "scale":fraction_pair(args["scale"])}


def linear_args(args):
    require_keys(args, "matrix", "rhs", "k")
    matrix = [whole(value) for value in items(args["matrix"], 4, 4)]
    a,b,c,d = matrix
    if a*d == b*c:
        raise ValueError("Singular linear system")
    rhs = [str(number(str(value))) for value in items(args["rhs"], 2, 2)]
    return {"matrix":matrix,"rhs":rhs,"k":whole(args["k"])}


VALIDATORS = {"scheduling": schedule_args, "transfers": transfer_args,
              "fractions": fraction_args, "linear_system": linear_args}


def execute(text):
    markers = list(TOOL_LINE.finditer(text))
    if not markers:
        return {"status":"direct"}
    if len(markers) != 1:
        return {"status":"invalid"}
    payload = text[markers[0].end():].strip().removeprefix("```json").removeprefix("```").strip()
    if len(payload) > 7000:
        return {"status":"invalid"}
    try:
        call, _ = json.JSONDecoder(object_pairs_hook=unique_object).raw_decode(payload)
        require_keys(call, "op", "args")
        family = call["op"]
        spec = VALIDATORS[family](call["args"])
        output = solve(family, spec)
        if not verify(family, spec, output):
            raise ValueError("Invalid calculated result")
    except (KeyError, ValueError, TypeError, RecursionError, ZeroDivisionError):
        return {"status":"invalid"}
    return {"status":"executed","op":family,"args":spec,"answer":output["answer"],"steps":output["steps"]}


def equivalent(row, action):
    """Offline plan score using the registered problem and exact invariants."""
    if action["status"] != "executed" or action["op"] != row["family"]:
        return False
    actual, expected = action["args"], row["instance"]
    if actual == expected:
        return True
    if row["family"] == "fractions":
        return (sorted(Fraction(*p) for p in actual["terms"]) == sorted(Fraction(*p) for p in expected["terms"])
                and Fraction(*actual["scale"]) == Fraction(*expected["scale"]))
    if row["family"] == "linear_system":
        return actual["k"] == expected["k"] and action["steps"] == row["solution"]["steps"]
    return False
