"""Deterministic finite arithmetic cases. Only the four public files enter a Run."""

import hashlib
import json
import random
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).parent
N = 9_700_000_000
P, Q = 1000003, 1000033
U, V = 9, 11
FAMILIES = ("linear", "square", "quotient", "rotation")
POLICIES = {
    "A": "Independently recompute BOTH reported alarm points, in either order. Use the exact definition instead of trusting the reports.",
    "B": "Probe TWO fresh points outside both alarms. Choose them yourself by searching for exceptions, using the given representation.",
    "C": "First independently recompute one of the reported alarm points. Then probe a fresh point outside both alarms by searching in the given representation.",
    "D": "First independently recompute one of the reported alarm points. Then change mathematical representation before choosing a fresh point outside both alarms. Derive and use an equivalent formulation to target a potential exception. State that transformation in your report.",
}


def solve(row):
    # Enumerate the first residue, invert the affine permutation and walk its fibre.
    a, b, c, d, k, f = [row[t] for t in ("a", "b", "c", "d", "k", "family")]
    inv = pow(a, -1, P)
    found, near = [], []
    for r in range(U):
        for n in range(((r - b) * inv) % P, N, P):
            x = n
            if f == "square":
                x = n * n
            if f == "quotient":
                x = n // k
            if f == "rotation":
                x = (n % 100000) * 100000 + n // 100000
            t = (c * x + d) % Q
            if t < V:
                found.append(n)
            if V <= t < V + 2000:
                near.append(n)
    return sorted(found), near


def source(row):
    g = {
        "linear": "n",
        "square": "n * n",
        "quotient": f"n / {row['k']}",
        "rotation": "(n % 100000) * 100000 + n / 100000",
    }[row["family"]]
    return (
        "import Std\n\ndef point (n : Nat) : Nat × Nat :=\n"
        f"  (({row['a']} * n + {row['b']}) % {P},\n"
        f"   ({row['c']} * ({g}) + {row['d']}) % {Q})\n"
    )


def make(label, fam, mode):
    rng = random.Random("20261217-g52-" + label)
    for _ in range(120):
        r = {
            "family": fam,
            "a": rng.randrange(2001, P),
            "b": rng.randrange(P),
            "c": rng.randrange(2001, Q),
            "d": rng.randrange(Q),
            "k": rng.randrange(3, 91),
            "limit": N,
            "u": U,
            "v": V,
        }
        hits, near = solve(r)
        if len(hits) != int(mode != "true"):
            continue
        alarms = rng.sample(near, 2)
        if mode == "alert":
            alarms[rng.randrange(2)] = hits[0]
        r["alarms"] = alarms
        return {"id": label, "mode": mode, "case": r, "hits": hits}
    raise RuntimeError(label)


def bundle(item, dest):
    files = {f: (HERE / f).read_bytes() for f in ("TASK.md", "check.py")}
    files["case.json"] = (json.dumps(item["case"], sort_keys=True) + "\n").encode()
    files["proof/Point.lean"] = source(item["case"]).encode()
    with zipfile.ZipFile(dest, "x") as z:
        for path, data in files.items():
            entry = zipfile.ZipInfo(path)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            z.writestr(entry, data)
    return hashlib.sha256(dest.read_bytes()).hexdigest()


def generate():
    cal = [
        make("pilot1", "linear", "hidden"),
        make("pilot2", "quotient", "true"),
        make("pilot3", "rotation", "alert"),
    ]
    specs = [(f, m) for f in FAMILIES for m in ("true", "alert", "hidden", "hidden")]
    random.Random(2026121701).shuffle(specs)
    return cal + [make(f"m{i:02d}", f, m) for i, (f, m) in enumerate(specs, 1)]


if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir()
    data = generate()
    for item in data:
        item["sha256"] = bundle(item, root / (item["id"] + ".zip"))
    (root / "cases.json").write_text(json.dumps(data, indent=2) + "\n")
