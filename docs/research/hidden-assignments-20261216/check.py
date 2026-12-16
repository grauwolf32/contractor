"""Reconcile native G48 readers and replay the decision without model access."""

import json
import sys
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from statistics import median

from cases import HERE, dump, require
from verify import answer, gate, parse, solve

sys.path.insert(0, str(HERE.parent / "long-reading-20261216"))
from design import BUDGET, source
from score import assess, short


def read(name):
    return json.loads((HERE / name).read_bytes())


def check_run(r, doc, pin):
    who = pin["model"]
    require(
        r["workflow"] == "research-g43-a@1"
        and r["workerModels"] == r["tracedModels"] == [who],
        "binding",
    )
    digest = sha256(source(doc).encode()).hexdigest()
    require(r["inputs"] == {"source": digest}, "source")
    m = r["audit"]
    calls = m["model"]
    require(
        r["calls"] == len(calls) == r["priced"] == sum(t["calls"] for t in r["stages"])
        and r["currency"] == "USD"
        and r["coverage"] == "complete",
        "bill",
    )
    require(
        sum(c["input"] + c["output"] for c in calls)
        == int(r["budget"]["spent"])
        == r["tokens"]
        <= r["budget"]["maxTotalTokens"]
        == BUDGET
        and not r["budget"]["overrun"],
        "budget",
    )
    require(
        r["traceFiles"] > 0
        and any(u["complete"] and u["digest"] == digest for u in m["visibleReads"]),
        "read",
    )
    if r["native"] == "succeeded":
        require(
            r["stages"][-1]["publication"]["sha256"]
            == sha256(r["output"].encode()).hexdigest(),
            "publication",
        )


def evaluate(row, key, text):
    truth = key["answer"]
    first = short((text or "").strip())
    status = (
        "invalid"
        if not first
        else ("hit" if (first[1] or "").lower() == (truth or "").lower() else "error")
    )
    s = assess(text, {"target": truth, "records": [], "pivot": None})
    cited = set(s["refs"])
    missing = cited - (set(parse(row)[2]) | {"R001"})
    sufficient = (
        s["correct"] and not missing and answer(row, solve(row, only=cited)) == truth
    )
    return {
        "expected": truth,
        "kind": key["kind"],
        "first": (text or "").strip().split("\n")[0],
        "decision": status,
        "strict": s["status"],
        "solved": s["exact"],
        "tp": s["correct"],
        "fp": s["wrong"],
        "open": s["open"],
        "badRefs": sorted(missing),
        "sufficientForName": sufficient,
    }


def summarize(runs, items):
    counts = Counter(x["decision"] for x in items.values())
    tp = sum(x["tp"] for x in items.values())
    fp = sum(x["fp"] for x in items.values())
    possible = sum(x["expected"] is not None for x in items.values())
    return {
        "items": items,
        "admissionCounts": dict(counts),
        "tp": tp,
        "fp": fp,
        "invalid": sum(x["strict"] == "invalid" for x in items.values()),
        "falseOpen": sum(
            x["strict"] == "OPEN" and x["expected"] is not None for x in items.values()
        ),
        "solved": sum(x["solved"] for x in items.values()),
        "solvedOpen": sum(x["open"] for x in items.values()),
        "recall": tp / possible,
        "precision": tp / (tp + fp) if tp + fp else None,
        "sufficient": sum(x["sufficientForName"] for x in items.values()),
        "native": dict(Counter(x["native"] for x in runs)),
        "secondsMedian": median(x["seconds"] for x in runs),
        "usd": str(sum(Decimal(x["cost"]) for x in runs)),
        **{
            k: sum(r[k] for r in runs)
            for k in ("tokens", "calls", "traceFiles", "priced")
        },
    }


def main(data):
    pin = data["pin"]
    require(
        pin["provider"] == "pearl-research/fp4"
        and pin["routeProbe"]["provider"] == "Pearl Research"
        and pin["concurrency"] == 8,
        "provider",
    )
    allrows = data["runs"]
    order = [z for x in data["orders"].values() for z in x]
    require(
        sorted(order) == sorted(allrows)
        and len({x["project"] for x in allrows.values()})
        == len({x["run"] for x in allrows.values()})
        == 24,
        "assignments",
    )
    out = {}
    for level in ("standard", "harder"):
        docs = read(level + "-docs.json")
        keys = read(level + "-keys.json")
        items = {}
        runs = []
        for i in range(1, 13):
            case = f"c{i:02}"
            z = level[:2] + case + "-A"
            r = allrows[z]
            runs.append(r)
            check_run(r, docs[case], pin)
            items[z] = evaluate(docs[case], keys[case], r["output"])
        s = summarize(runs, items)
        c = Counter(s["admissionCounts"])
        move = gate(c["error"], c["hit"])
        if level != "standard" and move != "test":
            move = "stop"
        claim = data["admission"][level]
        require(
            move == claim["move"] == ("harder" if level == "standard" else "stop")
            and claim["items"] == {z: x["decision"] for z, x in items.items()},
            "admission",
        )
        out[level] = {**s, "move": move}
    return out


if __name__ == "__main__":
    print(dump(main(read("results.json"))), end="")
