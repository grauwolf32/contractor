"""Generate trusted, closed Lean statements from numeric results, never from Worker code."""

import json
import re
from pathlib import Path

from make_cases import source

root = Path(__file__).parent
rows = {c["id"]: c for c in json.loads((root / "cases.json").read_bytes())}
records = json.loads((root / "runs.json").read_bytes())
print("import Std")
for i, r in enumerate(records):
    case = rows[r["id"]]["case"]
    print(f"namespace Test{i}")
    print(source(case).split("\n", 1)[1])
    for p in r["points"]:
        n = p["n"]
        x, y = p["pair"]
        if not all(type(v) is int and 0 <= v < 10**11 for v in (x, y, n)):
            raise ValueError("Invalid input")
        print(f"example : point {n} = ({x}, {y}) := by decide")
    result = re.fullmatch(r"FALSE ([0-9]{1,12})", r.get("answer", "").split("\n")[0])
    if result:
        n = int(result[1])
        print(
            f"example : {n} < 9700000000 ∧ (point {n}).1 < 9 ∧ (point {n}).2 < 11 := by decide"
        )
    print(f"end Test{i}")
