"""Small independent panels. Outcome codes are C, W, A (abstention), F (failure)."""
from hashlib import sha256
from itertools import product
from pathlib import Path
import json
import os
import random
import tempfile

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / ".local/docs/research"
EVIDENCE = REPORTS / "evals-map/evidence"
PLAN = REPORTS / "evidence-gate-plan-20261214.md"
PANELS = ("calibration", "test", "transfer")


def digest(x):
    return sha256(json.dumps(x, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rng(*key):
    return random.Random(int(digest(key), 16))


def grid():
    for flags in product(range(2), repeat=3):
        yield "".join(map(str, flags)), flags


def outcome(choice, truth):
    if choice is None:
        return "A"
    return "C" if choice == truth else "W"


def counts(codes):
    codes = list(codes)
    if not codes or any(x not in ("C", "W", "A", "F") for x in codes):
        raise ValueError("incomplete panel")
    return dict(zip("CWAF", (codes.count(k) for k in "CWAF")))


def save(name, report, *sources):
    dest = EVIDENCE / ("qualification-" + name + "-20261214.json")
    files = [PLAN, Path(__file__), *sources]
    report["inputs"] = {
        str(p.resolve().relative_to(ROOT)): sha256(p.read_bytes()).hexdigest()
        for p in files
    }
    encoded = json.dumps(report, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
    if dest.exists():
        if dest.read_text() != encoded:
            raise ValueError("frozen results differ, use a distinct study")
        return
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        path = Path(tmp) / "complete"
        path.write_text(encoded)
        os.link(path, dest)


def world(key, flags, n=8):
    """The controller gets frozen columns. The evaluator alone owns the answer tape."""
    missing, shared, noisy = flags
    g = rng(*key)
    arity = 3 if key[1] == "transfer" else 2
    size = 4 + missing
    columns = []
    while len(columns) < size:
        col = tuple(g.randrange(arity) for _ in range(n))
        if col not in columns:
            columns.append(col)
    truth = 4 if missing else g.randrange(4)
    groups = [i // (1 + shared) for i in range(n)]
    flips = [g.random() < noisy / 5 for _ in range(n)]
    tape = [(x + int(flips[group])) % arity for x, group in zip(columns[truth], groups)]
    return list(zip(*columns[:4])), groups, tape, truth
