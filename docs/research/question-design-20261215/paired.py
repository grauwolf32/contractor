"""Report changes on the same devices across the two live GLM panels."""

import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from choices import ARMS, require
from score import ROOT


def read(root: Path, name: str):
    return json.loads((root / (name + ".json")).read_bytes())


def closed(root):
    paths = read(root, "results")["paths"]
    by_id = {(p["case"], p["arm"]): p for p in paths if p["condition"] == "closed"}
    require(len(by_id) == 96, "closed assignments")
    return by_id


def compare():
    high = ROOT / "high"
    before, after = closed(ROOT), closed(high)
    require(before.keys() == after.keys(), "same devices")
    require(read(ROOT, "lock")["panel"] == read(high, "lock")["panel"], "panel")
    result = {}
    for arm in ARMS:
        pairs = [(before[k], after[k]) for k in before if k[1] == arm]
        require(len(pairs) == 24, "per-arm denominator")
        require(all(a["truth"] == b["truth"] for a, b in pairs), "same truth")
        fixed = [
            (a, b)
            for a, b in pairs
            if a["review"] and b["review"] and a["input"] == b["input"]
        ]
        changes = Counter((a["status"], b["status"]) for a, b in pairs)
        result[arm] = {
            "gains": [a["case"] for a, b in pairs if b["correct"] and not a["correct"]],
            "losses": [
                a["case"] for a, b in pairs if a["correct"] and not b["correct"]
            ],
            "unchangedInput": len(fixed),
            "differentOutcomeOnSameInput": [
                a["case"] for a, b in fixed if a["status"] != b["status"]
            ],
            "transitions": {a + ">" + b: n for (a, b), n in changes.items()},
            "tokenDelta": sum(b["tokens"] - a["tokens"] for a, b in pairs),
        }
    for root in (ROOT, high):
        strong = read(root, "strong")
        raw = read(root, "evidence")
        runs = raw["pilot"] + raw["runs"] + raw["extra"]
        outputs = [(r["key"], output) for r in raw["runs"] for _, output in r["counts"]]
        require(len(strong) == 24, "strong coverage")
        closed_rows = closed(root)
        result["G40" if root == ROOT else "G40B"] = {
            "strongMissing": [x["case"] for x in strong if "review" not in x],
            "strongRight": sum(x.get("right", False) for x in strong),
            "strongWrong": sum(x.get("wrong", False) for x in strong),
            "strongTokensObserved": sum(x.get("tokens", 0) for x in strong),
            "strongSameAsGLM": sum(
                x["index"] == closed_rows[x["case"], "FL"]["index"] for x in strong
            ),
            "selfRead": [
                r["key"] for r in raw["runs"] if "read_artifact" in r["tools"]
            ],
            "aboveOldOutput": [k for k, n in outputs if n > 32768],
            "maxOutput": max(n for k, n in outputs),
            "maxSpent": max(r["tokens"] for r in closed_rows.values()),
            "tokens": sum(r["tokens"] for r in runs),
            "usd": str(sum(Decimal(str(r["usd"])) for r in runs)),
            "physical": len(runs),
            "ok": sum(r["native"] == "succeeded" for r in runs),
        }
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), sort_keys=True, indent=2))
