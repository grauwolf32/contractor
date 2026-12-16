"""Small deterministic controls, no submitted source execution."""

import io
import json
import zipfile

from check import read_answer, require, validate
from worlds import GRID, ROOT, initial, make, pack, transition


def rejects(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return
    raise RuntimeError("invalid input accepted")


def verify():
    cases = make()
    require(cases == json.loads((ROOT / "cases.json").read_bytes()), "case freeze")
    require(len(cases) == 14 and sum(bool(c["mask"]) for c in cases[2:]) == 8, "split")
    for w in cases:
        state = initial(w)
        require(len(w["mask"]) in (0, 16), "exception size")
        require(set(state) == {"turn", "observations"}, "initial projection")
        require(
            len(
                {(x, y) for x, y, _ in state["observations"] if [x, y] not in w["mask"]}
            )
            == 32,
            "sample",
        )
        with zipfile.ZipFile(io.BytesIO(pack(state))) as f:
            require(
                set(f.namelist())
                == {"TASK.md", "case.json", "proof/Domain.lean", "check.py"},
                "allowlist",
            )
            require(json.loads(f.read("case.json")) == state, "no hidden fields")
            require(
                all(w["truth"].encode() not in f.read(n) for n in f.namelist()),
                "hidden labels",
            )
    w = cases[1]
    state = initial(w)
    base = {
        "description": "x greater than y",
        "bits": "".join(str(int(x > y)) for x, y in GRID),
    }
    first = {"rules": [base], "questions": w["mask"][:4]}
    rejects(validate, state, dict(first, rules=[base, base]))
    rejects(validate, state, dict(first, questions=4 * [[0, 0]]))
    second, record = transition(w, state, first)
    require(
        record["forecasts"] == [[0]] * 4
        and record["observed"] == [[0, i, 1] for i in range(4)],
        "out of pool",
    )
    rejects(validate, second, dict(first, rules=[]))
    revision = {
        "rules": [{"description": "boundary correction", "bits": w["truth"]}],
        "questions": w["mask"][4:8],
    }
    end, record = transition(w, second, revision)
    require(
        record["forecasts"] == [[0, 1]] * 4
        and sorted(len(r["errors"]) for r in end["pool"]) == [0, 8],
        "preserve both",
    )
    require(read_answer(end, "OPEN\nI cannot choose.") == "OPEN", "abstain")
    rejects(read_answer, end, "H7\nUnknown hypothesis.")
    print("G54 projections and two-round controls OK")


if __name__ == "__main__":
    verify()
