"""One leading action, followed by the shared two-credit research policy."""

from __future__ import annotations

import json
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

from experiment import bounded, canonical, counts, digest, parse
from policy import VERSION, Fact, Question, State, decide

LABELS = "ABCDEFGH"
RULES = "ABCD"
MODES = ("early", "deferred", "never", "late")


def predictions(n: int, graph: str) -> tuple[int, ...]:
    """Parity of shortest, total, maximum edge-disjoint and longest path counts."""
    first = counts(n, graph)
    distance = [-1] * n
    ways = [0] * n
    distance[0], ways[0] = 0, 1
    for edge in parse(n, graph):
        a, b = map(int, edge)
        if distance[a] < 0:
            continue
        length = distance[a] + 1
        if length > distance[b]:
            distance[b], ways[b] = length, ways[a]
        elif length == distance[b]:
            ways[b] += ways[a]
    return tuple(value % 2 for value in (*first, ways[-1]))


def pair(text: str) -> tuple[str, str]:
    if type(text) is not str or len(text) > 16:
        raise ValueError("two graph labels required")
    parts = text.split()
    if len(parts) != 2 or any(len(k) != 1 or k not in LABELS for k in parts):
        raise ValueError("use two uppercase graph labels separated by a space")
    a, b = parts
    if a == b:
        raise ValueError("graphs must differ")
    return a, b


def design(menu: dict[str, tuple[int, ...]]) -> list[tuple[str, str, int]]:
    """Rank the 56 legal designs using only their visible prediction vectors."""
    if len(menu) != 8 or set(menu) != set(LABELS):
        raise ValueError("eight queries required")
    if any(
        len(v) != 4 or any(type(y) is not int or y not in (0, 1) for y in v)
        for v in menu.values()
    ):
        raise ValueError("four binary predictions required")
    options = [
        (a, b, len(set(zip(menu[a], menu[b], strict=True))))
        for a, b in permutations(LABELS, 2)
    ]
    return sorted(options, key=lambda x: -x[2])


def simulate(project: dict, mode: str, proposal: str) -> dict:
    if mode not in MODES:
        raise ValueError("timing")
    first, second = pair(proposal)
    table = project["predictions"]
    if len(table) != 10 or set(table) != set(LABELS + "IP"):
        raise ValueError("query table")
    if any(
        len(v) != 4 or any(type(y) is not int or y not in (0, 1) for y in v)
        for v in table.values()
    ):
        raise ValueError("prediction")

    # I is one historic observation. P is a reserved third measurement.
    # A question's answer is read only after the question has been selected.
    def receive(label):
        value = project["answers"][label]
        if type(value) is not int or value not in (0, 1):
            raise ValueError("answer")
        return (label, value)

    seen = [receive("I")]
    if type(project["copy"]) is not bool:
        raise ValueError("origin")
    if project["copy"]:
        seen.append(seen[0])
    expanded = mode == "early"
    lead = {
        "credits": 3,
        "initial": seen.copy(),
        "kind": "expand" if expanded else "observe",
    }
    if not expanded:
        lead["question"] = first
        lead["received"] = receive(first)
        seen.append(lead["received"])
    queue = [first, second] if expanded else [second, "P"]
    log = []
    for credits in (2, 1, 0):
        ids = tuple(RULES if expanded else RULES[:2])
        facts = tuple(
            Fact(label, y, tuple(table[label][: len(ids)])) for label, y in seen
        )
        questions = ()
        if credits:
            label = queue[0]
            questions = (Question(label, label, tuple(table[label][: len(ids)])),)
        state = State(ids, facts, questions, credits, not expanded)
        selected = decide(state, expansion="never", selection="first")
        if not expanded and credits == 2:
            best, other = selected.rank[:2]
            if mode == "late" or (
                mode == "deferred" and (best[1] > 0 or best[1] == other[1])
            ):
                selected = decide(state, expansion="always", selection="first")
        item = {"state": asdict(state), "decision": asdict(selected)}
        log.append(item)
        if selected.kind == "expand":
            expanded = True
        elif selected.kind == "observe":
            if selected.choice != queue.pop(0):
                raise RuntimeError("unscheduled observation")
            item["received"] = receive(selected.choice)
            seen.append(item["received"])
        else:
            return {
                "version": VERSION,
                "mode": mode,
                "pair": [first, second],
                "leading": lead,
                "steps": log,
                "winner": selected.choice,
                "expanded": expanded,
                "remaining": credits,
            }
    raise RuntimeError("missing terminal decision")


def run(root: Path, mode: str) -> bytes:
    raw = bounded(root / "query.txt", 16)
    world = bounded(root / "world.json", 16384)
    code = {
        name: digest((Path(__file__).with_name(name)).read_bytes())
        for name in ("policy.py", "experiment.py", "binary.py", "binary_check.py")
    }
    receipt = digest(canonical([mode, digest(raw), digest(world), code]))
    target = root / "report.json"
    if target.exists():
        previous = bounded(target, 65536)
        if json.loads(previous)["receipt"] != receipt:
            raise ValueError("different request after publication")
        return previous
    result = simulate(json.loads(world), mode, raw.decode("ascii"))
    output = canonical({"receipt": receipt, "code": code, **result})
    if len(output) > 65536:
        raise ValueError("report size")
    tmp = root / "report.tmp"
    tmp.write_bytes(output)
    tmp.replace(target)
    return output
