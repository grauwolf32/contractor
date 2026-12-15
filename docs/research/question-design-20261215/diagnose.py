"""Preserve G40 admission. Separately compute the reserve test and delivery-only views."""

import json
from decimal import Decimal
from statistics import mean

from choices import (
    ARMS,
    LIMIT,
    digest,
    first_split,
    quality,
    require,
    snapshot,
    valid_menu,
)
from panel import SEEDS, panel, reading, row, visible
from reserve import additional
from score import ROOT, effects, metrics


def analyse(evidence, results):
    logs = {x["key"]: x for x in evidence["runs"]}
    prefix = {k: x for k, x in logs.items() if x["role"] != "review"}
    cases = panel()
    extra = additional(cases, prefix)
    rows = [dict(x) for x in results["paths"] if x["condition"] == "closed"]
    audit = []
    require(
        {x["case"] for x in evidence["extra"]} == {v["case"] for v in extra.values()},
        "supplement",
    )
    for x in evidence["extra"]:
        i = x["case"]
        c = cases[i]
        d = extra[i + "-GC"]
        q = d["question"]
        answer = reading(c, q["input"])
        state = snapshot(visible(c), q, answer, True)
        require("sha256:" + x["inputHash"] == digest(state), "supplement input")
        (rec,) = [r for r in rows if r["case"] == i and r["arm"] == "GC"]
        require(
            rec["status"] == "generation" and rec["nodes"] == [i + "-make"],
            "unique reserve",
        )
        total = rec["tokens"] + x["tokens"]
        candidate = None
        if total > LIMIT:
            status = "over-budget"
        elif x["native"] != "succeeded":
            status = "delivery"
        else:
            require(x["output"]["state"]["digest"] == digest(state), "receipt")
            candidate = x["output"]["candidate"]
            status = (
                ("right" if candidate == c["truth"] else "wrong")
                if candidate
                else "abstain"
            )
        singles, pairs = quality(q)
        all_q = logs[i + "-make"]["output"]["questions"]
        rec.update(
            tokens=total,
            review=x["key"],
            nodes=rec["nodes"] + [x["key"]],
            status=status,
            choice=candidate,
            correct=status == "right",
            wrong=status == "wrong",
            index=d["index"],
            input=q["input"],
            pairs=pairs,
            singles=singles,
            best=quality(q) == max(quality(row(c, x)) for x in all_q),
            uniqueTrue=q["predictions"].count(answer) == 1,
            rate=25 * singles,
            recall=100 * (status == "right"),
        )
        audit.append(rec)
    generated = []
    for i, c in sorted(cases.items()):
        g = prefix[i + "-make"]
        if not valid_menu(g["output"], [list(x) for x in SEEDS]):
            continue
        m = [row(c, x) for x in g["output"]["questions"]]
        idx = first_split(m)
        generated.append(
            {
                "case": i,
                "tokens": g["tokens"],
                "top": max(map(quality, m)),
                "code": quality(m[idx]) if idx is not None else [0, 0],
                "mean": mean(quality(x)[0] for x in m),
            }
        )
    original = [x for x in results["paths"] if x["condition"] == "closed"]
    common = [
        i
        for i in cases
        if all(x["review"] is not None for x in original if x["case"] == i)
    ]
    subset = [x for x in original if x["case"] in common]
    paid = evidence["pilot"] + evidence["runs"] + evidence["extra"]
    require(
        len(paid) == len({x["run"] for x in paid}) == evidence["runCounts"]["runs"],
        "all physical",
    )
    require(
        all(
            sum(a + b for a, b in x["counts"]) == x["tokens"]
            and x["coverage"] == "complete"
            for x in paid
        ),
        "bills",
    )
    return {
        "generated": generated,
        "extra": audit,
        "gc": metrics([x for x in rows if x["arm"] == "GC"]),
        "completePairs": common,
        "complete": {a: metrics([x for x in subset if x["arm"] == a]) for a in ARMS},
        "effects": {k: effects(rows, k) for k in ("rate", "recall", "tokens")},
        "physical": {
            "n": len(paid),
            "tokens": sum(x["tokens"] for x in paid),
            "usd": str(sum(Decimal(x["usd"]) for x in paid)),
        },
    }


if __name__ == "__main__":
    print(
        json.dumps(
            analyse(
                json.loads((ROOT / "evidence.json").read_bytes()),
                json.loads((ROOT / "results.json").read_bytes()),
            ),
            indent=2,
            sort_keys=True,
        )
    )
