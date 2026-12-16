"""Private oracle and public projections. Never loads or runs submitted programs."""

import hashlib
import io
import json
import random
import zipfile
from pathlib import Path

from check import SIDE, read_answer, require, validate

ROOT = Path(__file__).parent
GRID = [(x, y) for x in range(SIDE) for y in range(SIDE)]
ROLES = {
    "S": "Infer your own explanations from observations. Propose the first tests.",
    "A": "Reconsider the explanations using the new evidence. Choose your best next tests.",
    "B": "Act as Challenger. Look for an assumption all remaining rules share. Consider a competing explanation that violates it. Test for common errors as well as differences between rules.",
    "R": "Independently select a rule from the observed evidence, or abstain.",
}


def make():
    # The hidden predicates exist exclusively in the evaluator.
    rows = [
        ("p1", "pilot", lambda x, y: x + y >= 15, None),
        ("p2", "pilot", lambda x, y: x > y, lambda x, y: x == 0),
        ("u01", "linear", lambda x, y: 2 * x + y >= 23, None),
        ("u02", "parity", lambda x, y: (x + y) % 2 == 0, lambda x, y: x == y),
        ("u03", "region", lambda x, y: abs(x - y) <= 4, lambda x, y: x == 15),
        ("u04", "logic", lambda x, y: (x > 7) == (y > 7), lambda x, y: y == 0),
        ("u05", "linear", lambda x, y: x + 2 * y >= 21, lambda x, y: x + y == 15),
        ("u06", "parity", lambda x, y: (x + 2 * y) % 3 == 0, None),
        ("u07", "region", lambda x, y: abs(x - 7) + abs(y - 8) <= 6, None),
        (
            "u08",
            "logic",
            lambda x, y: (x < 5) or (y > 11),
            lambda x, y: x < 4 and y < 4,
        ),
        ("u09", "linear", lambda x, y: y + 2 >= x, lambda x, y: x == 0),
        ("u10", "parity", lambda x, y: x % 2 != y % 2, lambda x, y: y == 15),
        (
            "u11",
            "region",
            lambda x, y: 4 <= x <= 11 and 3 <= y <= 12,
            lambda x, y: x == y,
        ),
        ("u12", "logic", lambda x, y: (x >= 8) != (y >= 8), None),
    ]
    out = []
    for k, family, base, exception in rows:
        mask = [p for p in GRID if exception and exception(*p)]
        rng = random.Random("g54-hidden-v1-" + k)
        truth = "".join(str(int(bool(base(*p)) ^ (p in mask))) for p in GRID)
        initial = rng.sample([p for p in GRID if p not in mask], 32)
        out.append(
            {
                "id": k,
                "family": family,
                "mask": [list(p) for p in mask],
                "truth": truth,
                "initial": [
                    [x, y, int(truth[SIDE * x + y])] for x, y in sorted(initial)
                ],
            }
        )
    return out


def digest(data):
    return hashlib.sha256(data).hexdigest()


def initial(w):
    return {"turn": "first", "observations": w["initial"]}


def pack(state):
    files = {
        "case.json": (json.dumps(state, sort_keys=True) + "\n").encode(),
        "TASK.md": (
            ROOT / ("review.md" if state["turn"] == "final" else "design.md")
        ).read_bytes(),
        "proof/Domain.lean": (ROOT / "Domain.lean").read_bytes(),
        "check.py": (ROOT / "check.py").read_bytes(),
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, value in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            z.writestr(info, value)
    return out.getvalue()


def transition(w, state, frozen):
    validate(state, frozen)
    old = state.get("pool", [])
    points = sorted(frozen["questions"])
    # Freeze all columns before observing any answer.
    pool = [
        {"description": r["description"], "bits": r["bits"]}
        for r in old + frozen["rules"]
    ]
    forecasts = [[int(r["bits"][x * SIDE + y]) for r in pool] for x, y in points]
    observed = [[x, y, int(w["truth"][x * SIDE + y])] for x, y in points]
    history = state["observations"] + observed
    final = state["turn"] == "second"

    def row(r, i):
        return dict(
            r,
            id=f"H{i + 1}",
            errors=[
                [x, y, z] for x, y, z in history if int(r["bits"][x * SIDE + y]) != z
            ],
        )

    if final:
        history = sorted(history)
        pool.sort(key=lambda r: digest(r["bits"].encode()))
    following = {
        "turn": "final" if final else "second",
        "observations": history,
        "pool": [row(r, i) for i, r in enumerate(pool)],
    }
    return following, {"forecasts": forecasts, "observed": observed}


def decode(raw, state):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = ["Domain.lean", "README.md"]
        if state["turn"] != "final":
            names += ["solution.py", "forecasts.json"]
        require(
            sorted(z.namelist()) == sorted(names)
            and all(f.file_size <= 20000 for f in z.infolist()),
            "folder",
        )
        require(z.read("Domain.lean") == (ROOT / "Domain.lean").read_bytes(), "domain")
        text = z.read("README.md").decode()
        verdict = read_answer(state, text)
        if verdict:
            return {"text": text, "decision": verdict}
        proposals = json.loads(z.read("forecasts.json"))
        validate(state, proposals)
        return {
            "text": text,
            "submission": proposals,
            "sourceDigest": digest(z.read("solution.py")),
        }


if __name__ == "__main__":
    print(json.dumps(make(), indent=2))
