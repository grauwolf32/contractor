"""Evaluator side only. Build new finite worlds, expose exact public inputs."""

import hashlib
import io
import json
import random
import zipfile
from pathlib import Path

from check import parse, require

BASE = Path(__file__).parent
GRID = [(x, y) for x in range(64) for y in range(64)]
FAMILIES = ("sum", "radius", "residue", "product")
MODES = ("edge", "relation", "patch", "scattered", "control", "control")
PROMPTS = {
    "A": "Design an informative test batch for the mathematical problem in TASK.md. Use the evidence and candidate rules to choose your best eight questions. Explain the rationale. Follow the common checking and delivery instructions.",
    "B": "Act as Challenger for the mathematical problem in TASK.md. Look for an assumption shared by all candidates. Imagine how every candidate could be wrong together. Choose informative tests of those blind spots, while retaining a way to distinguish candidates. Explain the rationale. Follow the common checking and delivery instructions.",
    "R": "Independently decide the mathematical problem in TASK.md from the observed evidence. Use the shared instructions for checking and delivery.",
}


def score(c, x, y):
    a, b = c["a"], c["b"]
    return {
        "sum": x + y,
        "radius": abs(x - a) + abs(y - b),
        "residue": (a * x + b * y) % 67,
        "product": (x * y) // c["a"],
    }[c["kind"]]


def votes(c, x, y):
    v = score(c, x, y)
    return [int(v >= t) for t in c["cuts"]]


def observe(w, x, y):
    return votes(w["public"], x, y)[w["base"]] ^ int([x, y] in w["mask"])


def lean(c):
    a, b = c["a"], c["b"]
    s = {
        "sum": "x + y",
        "radius": f"(x - {a} + ({a} - x)) + (y - {b} + ({b} - y))",
        "residue": f"({a} * x + {b} * y) % 67",
        "product": f"x * y / {a}",
    }[c["kind"]]
    parts = ", ".join(f"if value x y >= {k} then 1 else 0" for k in c["cuts"])
    return f"import Std\n\ndef value (x y : Nat) : Nat := {s}\n\ndef votes (x y : Nat) : List Nat :=\n  [{parts}]\n"


def make(key, family, mode):
    r = random.Random("g53-public-" + key)
    secret = random.Random("g53-hidden-" + key)
    a, b = r.sample(range(11, 51), 2)
    cut = {
        "sum": r.randrange(44, 82),
        "radius": r.randrange(19, 38),
        "residue": r.randrange(20, 50),
        "product": r.randrange(660, 1220) // a,
    }[family]
    cuts = [cut - 1, cut, cut + 1]
    r.shuffle(cuts)
    expr = {
        "sum": "x+y",
        "radius": f"abs(x-{a})+abs(y-{b})",
        "residue": f"({a}*x+{b}*y) modulo 67",
        "product": f"floor(x*y/{a})",
    }[family]
    c = {
        "kind": family,
        "a": a,
        "b": b,
        "cuts": cuts,
        "value": expr,
        "candidates": "Hi returns 1 iff value >= the i-th entry of cuts (numbered 1,2,3). Otherwise 0.",
    }
    base = secret.randrange(3)
    # Masks have 64 entries. The external rule flips the base even on splits.
    side = secret.choice([0, 63])
    ix = secret.randrange(2)
    diag = secret.choice([0, 63])
    px, py = secret.choice([(28, 28), (0, 56), (56, 0), (0, 0), (56, 56)])
    rare = {
        "edge": [p for p in GRID if p[ix] == side],
        "relation": [(i, i ^ diag) for i in range(64)],
        "patch": [(px + i, py + j) for i in range(8) for j in range(8)],
        "scattered": secret.sample(GRID, 64),
        "control": [],
    }[mode]
    mask = set(rare)
    safe = [p for p in GRID if len(set(votes(c, *p))) == 1 and p not in mask]
    training = r.sample(safe, 12)
    c["initial"] = [[x, y, votes(c, x, y)[0]] for x, y in training]
    return {
        "id": key,
        "public": c,
        "mode": mode,
        "base": base,
        "mask": [list(v) for v in sorted(rare)],
    }


def worlds():
    p = [make("p1", "radius", "relation"), make("p2", "product", "control")]
    spec = [(fam, mode) for fam in FAMILIES for mode in MODES]
    random.Random(20261217053).shuffle(spec)
    return p + [make(f"t{i:02d}", *parts) for i, parts in enumerate(spec, 1)]


def pack(c):
    files = {
        "TASK.md": (BASE / ("review.md" if "new" in c else "design.md")).read_bytes(),
        "case.json": (json.dumps(c, sort_keys=True) + "\n").encode(),
        "proof/Rules.lean": lean(c).encode(),
        "check.py": (BASE / "check.py").read_bytes(),
    }
    raw = io.BytesIO()
    with zipfile.ZipFile(raw, "w") as archive:
        for path, data in sorted(files.items()):
            info = zipfile.ZipInfo(path)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return raw.getvalue()


def answered(w, text):
    c = w["public"]
    points = parse(text, c)
    return dict(c, new=sorted([[x, y, observe(w, x, y)] for x, y in points]))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def validate(w):
    c = w["public"]
    expect = 64 if w["mode"] != "control" else 0
    require(len({tuple(z) for z in w["mask"]}) == len(w["mask"]) == expect, "mask")
    require(
        len(c["initial"]) == 12
        and all(
            votes(c, x, y) == [z] * 3 and observe(w, x, y) == z
            for x, y, z in c["initial"]
        ),
        "start",
    )
    diff = [0, 0, 0]
    common = 0
    for p in GRID:
        out = observe(w, *p)
        miss = [out != pred for pred in votes(c, *p)]
        diff = [x + y for x, y in zip(diff, miss)]
        common += int(all(miss))
    require(diff[w["base"]] == expect and (min(diff) > 0) == bool(expect), "truth")
    require(
        (common > 0) == bool(expect) and sum(k == 0 for k in diff) == int(not expect),
        "shared",
    )
    require(
        {score(c, *p) for p in GRID}.issuperset(sorted(c["cuts"])[:2]), "discrimination"
    )
    return {"distances": diff, "shared": common, "input": sha(pack(c))}


if __name__ == "__main__":
    allcases = worlds()
    print(len(allcases), "worlds")
    print([validate(w)["shared"] for w in allcases])
    print(json.dumps(allcases[0]["public"]))
