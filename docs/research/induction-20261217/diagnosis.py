"""Exploratory analysis after the first answers. Does selection still have a choice?"""

import json
from collections import Counter

from check import SIDE, require
from worlds import ROOT, make


def consistent(rules, facts):
    return sum(
        all(int(r["bits"][x * SIDE + y]) == z for x, y, z in facts) for r in rules
    )


def diagnose(results, runs):
    worlds = {w["id"]: w for w in make()}
    index = {
        (r["id"], r["arm"]): r["delivered"]["submission"]["rules"]
        for r in runs
        if r["phase"] != "R" and r.get("delivered")
    }
    breakdown = []
    for p in results["paths"]:
        k = p["id"]
        if not k.startswith("u") or not p["revised"]:
            continue
        w = worlds[k]
        before = index[k, "S"]
        pool = before + index[k, p["arm"]]
        facts = w["initial"] + p["first"]["observed"]
        final = facts + p["second"]["observed"]
        n0 = consistent(before, facts)
        n1 = consistent(pool, facts)
        n2 = consistent(pool, final)
        require(n2 == p["consistent"] and n0 <= n1 and n2 <= n1, "compatible counts")
        group = (
            "present" if p["initialTruth"] else ("refuted" if not n0 else "plausible")
        )
        reason = (
            "missing"
            if p["decision"] == "MISSING"
            else "correct"
            if p["correct"]
            else "selection"
            if p["present"]
            else "no_fit_before_second"
            if not n1
            else "no_fit_after_second"
            if not n2
            else "false_fit"
        )
        breakdown.append(
            {
                "id": k,
                "arm": p["arm"],
                "group": group,
                "consistentBefore": n0,
                "consistentAfterRevision": n1,
                "consistentAfterAnswers": n2,
                "reason": reason,
                "decision": p["decision"],
                "recovered": p["recovered"],
            }
        )
    groups = {}
    for arm in "AB":
        for key in ("all", "present", "refuted", "plausible"):
            rows = [
                r
                for r in breakdown
                if r["arm"] == arm and (key == "all" or r["group"] == key)
            ]
            groups[arm + "_" + key] = {
                "n": len(rows),
                "found": sum(r["recovered"] for r in rows),
                "outcomes": dict(Counter(r["reason"] for r in rows)),
            }
    return {"groups": groups, "paths": breakdown}


if __name__ == "__main__":
    print(
        json.dumps(
            diagnose(
                *[
                    json.loads((ROOT / name).read_bytes())
                    for name in ("results.json", "runs.json")
                ]
            ),
            indent=2,
        )
    )
