"""Offline role and observation controls. No model code is executed."""

import io
import json
import zipfile

from check import require
from worlds import GRID, ROOT, initial, make, pack, transition


def verify():
    cases = make()
    require(cases == json.loads((ROOT / "cases.json").read_bytes()), "fixture")
    old = json.loads((ROOT.parent / "induction-20261217" / "cases.json").read_bytes())
    seen = {w["truth"] for w in old}
    for w in cases:
        require(w["truth"] not in seen, "duplicate rule")
        seen.add(w["truth"])
        s = initial(w)
        require(
            len({(x, y) for x, y, _ in s["observations"] if [x, y] not in w["mask"]})
            == 32,
            "initial",
        )
        with zipfile.ZipFile(io.BytesIO(pack(s))) as z:
            require(
                set(z.namelist())
                == {"case.json", "proof/Domain.lean", "TASK.md", "check.py"},
                "projection",
            )
            require(
                json.loads(z.read("case.json")) == s
                and set(s) == {"observations", "turn"},
                "hidden",
            )
            require(
                all(w["truth"].encode() not in z.read(n) for n in z.namelist()), "leak"
            )
    w = cases[1]
    points = [
        list(p)
        for p in GRID
        if list(p) not in w["mask"] and list(p) not in [f[:2] for f in w["initial"]]
    ]
    rule = {
        "bits": "".join(str(int(x + y >= 16)) for x, y in GRID),
        "description": "sum at least sixteen",
    }
    exact = {"bits": w["truth"], "description": "invert the top boundary"}
    s, _ = transition(w, initial(w), {"rules": [rule], "questions": points[:4]}, "S")
    require(not s["pool"][0]["errors"], "plausible")

    def invalid(batch):
        try:
            transition(w, s, batch, "Q")
        except ValueError:
            return
        raise RuntimeError("bad questions accepted")

    invalid({"rules": [exact], "questions": points[4:6]})
    invalid({"rules": [], "questions": points[:2]})
    for a, b in (("Q", "V"), ("V", "Q")):
        t, _ = transition(
            w, s, {"rules": [exact] if a == "V" else [], "questions": w["mask"][:2]}, a
        )
        end, _ = transition(
            w, t, {"rules": [exact] if b == "V" else [], "questions": w["mask"][2:4]}, b
        )
        require(
            len(end["observations"]) == 40
            and sorted(len(r["errors"]) for r in end["pool"]) == [0, 4],
            "paired update",
        )
    print("G55 two orders and hidden truth controls OK")


if __name__ == "__main__":
    verify()
