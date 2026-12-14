"""Neutral path-counting laboratory. Used unchanged in simulation and a Python Worker."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from policy import VERSION, Fact, Question, State, decide


def canonical(obj) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def parse(n: int, text: str) -> tuple[str, ...]:
    if type(n) is not int or not 4 <= n <= 6 or type(text) is not str or len(text) > 96:
        raise ValueError("graph size")
    edges = text.split()
    if not 1 <= len(edges) <= 15 or len(set(edges)) != len(edges):
        raise ValueError("edge count or duplicate")
    for edge in edges:
        if len(edge) != 2 or not "0" <= edge[0] < edge[1] < str(n):
            raise ValueError("expected two increasing vertex digits")
    return tuple(sorted(edges))


def counts(n: int, text: str) -> tuple[int, int, int]:
    """Shortest path multiplicity, all paths, maximum edge-disjoint paths."""
    edges = [tuple(map(int, e)) for e in parse(n, text)]
    ways = [[0] * n for _ in range(n)]
    ways[0][0] = 1
    for i, j in edges:
        for length in range(1, n):
            ways[j][length] += ways[i][length - 1]
    if not any(ways[-1]):
        raise ValueError("unreachable sink")
    cuts = (1 | (bits << 1) for bits in range(1 << (n - 2)))
    packing = min(
        sum(bool(mask & (1 << i)) and not (mask & (1 << j)) for i, j in edges)
        for mask in cuts
    )
    return next(x for x in ways[-1] if x), sum(ways[-1]), packing


def simulate(project: dict, mode: str, proposal: str) -> dict:
    if mode not in ("always", "fit", "proposed", "random", "separate", "never"):
        raise ValueError("mode")
    n = project["vertices"]
    query = " ".join(parse(n, proposal))
    if not set(query.split()) <= set(parse(n, project["allowed"])):
        raise ValueError("edge outside constraints")
    counts(n, query)
    initial = project["initial"]
    menu = project["menu"]
    if not 1 <= len(initial) <= 8 or not 1 <= len(menu) <= 16:
        raise ValueError("project size")
    history = list(initial)
    expanded = False
    remaining = 2
    log = []
    for _ in range(3):
        ids = ("A", "B", "C") if expanded else ("A", "B")

        def predictions(graph, pool=ids):
            return counts(n, graph)[: len(pool)]

        facts = tuple(
            Fact(x["origin"], x["value"], predictions(x["graph"]), x["weight"])
            for x in history
        )
        options = {}
        selection = "first"
        if remaining == 2:
            options["probe"] = project["probe"]
        elif remaining == 1:
            if mode == "separate":
                selection = "separate"
                options = {f"graph{i}": graph for i, graph in enumerate(menu)}
            elif mode == "proposed":
                options["proposal"] = query
            elif mode == "random":
                options["random"] = project["random"]
            elif project["independent"]:
                options["repeat"] = initial[-1]["graph"]
            else:
                options["fresh"] = project["fresh"]
        questions = tuple(
            Question(key, key, predictions(graph)) for key, graph in options.items()
        )
        state = State(ids, facts, questions, remaining, not expanded)
        expansion = mode if mode in ("fit", "never") else "always"
        decision = decide(state, expansion=expansion, selection=selection)
        event = {"state": asdict(state), "decision": asdict(decision)}
        log.append(event)
        remaining -= decision.cost
        if decision.kind == "expand":
            expanded = True
        elif decision.kind == "observe":
            key = decision.choice
            graph = options[key]
            # Only the laboratory can deliver an answer, after the choice is recorded.
            if key == "repeat":
                value = project["repeat"]
            else:
                value = project["answers"][graph]
            answer = {
                "graph": graph,
                "value": value,
                "origin": key,
                "weight": 1 if key == "probe" else 3 if key == "repeat" else 2,
            }
            event["received"] = answer
            history.append(answer)
        else:
            return {
                "version": VERSION,
                "mode": mode,
                "proposal": query,
                "events": log,
                "remaining": remaining,
                "winner": decision.choice,
                "policy": digest(Path(__file__).with_name("policy.py").read_bytes()),
                "driver": digest(Path(__file__).read_bytes()),
            }
    raise RuntimeError("expected terminal decision")


def bounded(path: Path, limit: int) -> bytes:
    with path.open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("file too large")
    return raw


def run(root: Path, mode: str) -> bytes:
    query = bounded(root / "query.txt", 96).decode("ascii")
    data = bounded(root / "world.json", 1 << 20)
    receipt = digest(canonical([mode, query, digest(data)]))
    destination = root / "report.json"
    if destination.exists():
        existing = bounded(destination, 65536)
        if json.loads(existing)["receipt"] != receipt:
            raise ValueError("already completed")
        return existing
    result = simulate(json.loads(data), mode, query)
    raw = canonical(dict(receipt=receipt, **result))
    if len(raw) > 65536:
        raise ValueError("report size")
    temp = root / "report.tmp"
    temp.write_bytes(raw)
    temp.replace(destination)
    return raw
