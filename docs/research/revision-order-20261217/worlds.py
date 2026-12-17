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
    "V": "This is your one revision opportunity. Preserve prior rules. Add up to two distinct explanations to address errors, omissions or untested assumptions if useful. Pick two fresh informative tests.",
    "Q": "Questions only. Keep the existing rules, set rules = [] in solution.py. Pick two fresh informative tests. Separate surviving candidates where possible. If none or one survive, probe a shared assumption or a possible exception.",
    "R": "Independently select a rule from the observed evidence, or abstain.",
}


def make():
    # The hidden predicates exist exclusively in the evaluator.
    rows = [
        ("p1", "pilot", lambda x, y: 2 * x >= y + 5, None),
        ("p2", "pilot", lambda x, y: x + y >= 16, lambda x, y: y == 15),
        ("n01", "count", lambda x, y: (x + 2 * y) % 4 == 1, None),
        ("n02", "order", lambda x, y: x >= y + 3, lambda x, y: x + y == 15),
        ("n03", "blocks", lambda x, y: (x // 4) == (y // 4), lambda x, y: x == 0),
        ("n04", "distance", lambda x, y: max(abs(x - 8), abs(y - 6)) <= 5, None),
        ("n05", "count", lambda x, y: (x + y) % 3 == 1, lambda x, y: x == y),
        ("n06", "order", lambda x, y: 3 * x + y >= 31, None),
        (
            "n07",
            "blocks",
            lambda x, y: (x < 8) and (y >= 6),
            lambda x, y: x >= 12 and y < 4,
        ),
        ("n08", "distance", lambda x, y: abs(2 * x - y) <= 5, lambda x, y: y == 0),
        (
            "n09",
            "count",
            lambda x, y: (x % 2 == 0) or (y % 2 == 0),
            lambda x, y: x == 15,
        ),
        ("n10", "order", lambda x, y: x + y < 18, lambda x, y: x < 4 and y >= 12),
        ("n11", "blocks", lambda x, y: (x // 5) == (y // 5), None),
        (
            "n12",
            "distance",
            lambda x, y: abs(x - 9) + abs(y - 7) <= 7,
            lambda x, y: x == y,
        ),
    ]
    out = []
    for k, family, base, exception in rows:
        mask = [p for p in GRID if exception and exception(*p)]
        rng = random.Random("g55-heldout-" + k)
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


def transition(w, state, frozen, role):
    validate(state, frozen)
    require(role in ({"S"} if state["turn"] == "first" else {"V", "Q"}), "role")
    require(role != "Q" or not frozen["rules"], "unauthorized revision")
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
    turn = {"first": "step1", "step1": "step2", "step2": "final"}[state["turn"]]
    final = turn == "final"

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
        "turn": turn,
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
