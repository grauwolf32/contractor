"""Cross-check paired outcomes, inputs, cost and timing without running model code."""

import json
import tempfile
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from statistics import median

from make_cases import bundle, generate
from score import point
from verify import require

root = Path(__file__).parent


def read(name):
    return json.loads((root / name).read_bytes())


def audit():
    data = read("runs.json")
    totals = read("results.json")["summary"]["main"]
    claims = read("cases.json")
    lookup = {r["id"]: r for r in claims}
    with tempfile.TemporaryDirectory() as work:
        for i in generate():
            h = bundle(i, Path(work) / (i["id"] + ".zip"))
            require(dict(i, sha256=h) == lookup[i["id"]], "input changed")
    amounts = read("costs.json")
    timed = []
    for r in data:
        k = r["id"] + r["arm"]
        bill = amounts[k]
        seen = bill["matches"]
        require(
            r["coverage"] == "complete"
            and r["calls"] == int(r["priced"]) == bill["total"],
            k,
        )
        require(len(seen) == bill["total"] and all(z[4] == "success" for z in seen), k)
        require(sum(Decimal(v[3]) for v in seen) == Decimal(r["costUSD"]), k)
        require(
            sum(v[0] + v[1] for v in seen)
            == r["spent"]
            == r["inputTokens"] + r["outputTokens"],
            k,
        )
        require(not r["overrun"] and r["spent"] <= 1200000, k)
        require(r["traceFiles"] > 0, k)
        timed.extend(
            [
                (datetime.fromisoformat(r["created"]), 1),
                (datetime.fromisoformat(r["finished"]), -1),
            ]
        )
    active = 0
    peak = 0
    for _, delta in sorted(timed):
        active += delta
        peak = max(peak, active)
    require(active == 0 and peak <= 8, "concurrency")
    print("Observed peak", peak)
    extras = read("additional-lean.json")
    run_map = {r["run"]: r for r in data}
    for e in extras:
        run = run_map[e["run"]]
        claim = lookup[run["id"]]
        require((e["id"], e["arm"]) == (run["id"], run["arm"]), "extra binding")
        require(
            [point(claim["case"], n) for n in e["points"]] == e["pairs"], "extra pair"
        )
        require(bool(set(e["points"]) & set(claim["hits"])) == e["hit"], "extra hit")
    extra_hits = {e["run"] for e in extras if e["hit"]}
    for arm, summary in totals.items():
        rows = [r for r in data if r["arm"] == arm and r["id"].startswith("m")]
        require(len(rows) == 16, arm)
        union = 0
        correct = 0
        direct = 0
        valid = 0
        reported = 0
        before = 0
        for r in rows:
            c = lookup[r["id"]]
            true = c["hits"]
            mark = r.get("answer", "").split("\n")[0]
            supported = r["native"] == "succeeded" and r.get("unchanged", False)
            reported += int(supported and mark.startswith("FALSE "))
            exact = supported and mark == ("FALSE " + str(true[0]) if true else "TRUE")
            correct += exact
            valid += int(exact and bool(true))
            found = [j for j, p in enumerate(r["points"]) if p["n"] in true]
            direct += bool(found)
            union += bool(found) or r["run"] in extra_hits
            earlier = r["observationsBeforePrintedWitness"]
            before += int(bool(found) and earlier is not None and earlier <= found[0])
        require(
            (correct, valid, reported, direct)
            == (
                summary["correct"],
                summary["validWitness"],
                summary["validWitness"] + summary["invalidWitness"],
                summary["leanHit"],
            ),
            arm,
        )
        print(
            arm,
            "solved",
            correct,
            "any Lean",
            union,
            "direct",
            direct,
            "already printed before Lean hit",
            before,
            "calls",
            sum(r["calls"] for r in rows),
            "median",
            median(r["spent"] for r in rows),
        )
    print("Verified", len(data), "Runs,", sum(r["calls"] for r in data), "calls")


if __name__ == "__main__":
    audit()
