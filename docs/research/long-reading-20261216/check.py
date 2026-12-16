"""Reproduce the G43 metrics from committed receipts and redacted model/tool events."""

import json
import re
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from statistics import median

from design import ARMS, BUDGET, FINAL, HERE, source, workflow
from panel import validate as check
from score import assess, fixtures, short


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def digest(text):
    return sha256(text.encode()).hexdigest()


def expected_order():
    docs = [f"d{i}" + "ab"[(j + i // 2) % 2] for j in range(2) for i in range(1, 9)]
    return [
        doc + "-" + ARMS[(ix + j) % 4] for ix, doc in enumerate(docs) for j in range(4)
    ]


def verify_runs(data, trace, cases):
    formal = data["formal"]
    pin = data["pin"]
    check(
        formal["order"] == expected_order()
        and formal["concurrency"] == 8
        and pin["concurrency"] == 4,
        "plan",
    )
    panel = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    check(formal["materials"] == digest(panel), "source panel")
    allcases = cases | load("calibration")
    runs = data["runs"]
    check(
        set(runs) == set(trace) == {d + "-" + a for d in allcases for a in ARMS},
        "full matrix",
    )
    check(len({r["run"] for r in runs.values()}) == 68, "assignment")
    check(len({r["project"] for r in runs.values()}) == 17, "projects")
    for a in ARMS:
        manifest = workflow(a)
        ref = pin["workflows"][a]
        check(manifest["metadata"] == ref["ref"], "workflow")
        stages = manifest["spec"]["stages"]
        check(
            sum(s["tokenGrant"]["agents"]["worker"] for s in stages.values())
            == ref["budget"]["maxTotalTokens"]
            == BUDGET,
            "funding",
        )
        check(stages["finish"]["objective"].endswith(FINAL), "common publication")
    for z, r in runs.items():
        doc, arm = z.split("-")
        base = runs[doc + "-A"]
        check(
            (r["project"], r["projectInputs"])
            == (base["project"], base["projectInputs"]),
            z + " source pin",
        )
        check(r["workflow"] == "research-g43-" + arm.lower() + "@1", z + " version")
        check(r["inputs"] == {"source": digest(source(allcases[doc]))}, z + " input")
        steps = r["stages"]
        b = r["budget"]
        check(
            b["maxTotalTokens"] == BUDGET and not b["overrun"] and not b["uncertain"],
            z + " budget",
        )
        check(
            r["tokens"]
            == int(b["spent"])
            == sum(s["inputTokens"] + s["outputTokens"] for s in steps),
            z + " meter",
        )
        calls = trace[z]["model"]
        check(
            len(calls) == r["calls"]
            and sum(m["input"] + m["output"] for m in calls) == r["tokens"],
            z + " model usage",
        )
        ev = trace[z]["events"]
        check(
            "ask_human" not in ev
            and r["traceFiles"] > 0
            and ev.count("model") == r["calls"] == sum(s["calls"] for s in steps),
            z + " events",
        )
        check(
            r["priced"] == r["calls"]
            and r["coverage"] == "complete"
            and r["currency"] == "USD",
            z + " price",
        )
        if r["native"] != "succeeded":
            check(r["output"] is None, z + " no final")
            continue
        names = list(workflow(arm)["spec"]["stages"])
        check(
            [s["stage"] for s in steps] == names
            and len({s["id"] for s in steps}) == len(names),
            z + " paths",
        )
        check(steps[-1]["publication"]["sha256"] == digest(r["output"]), z + " output")
        if arm in ("I", "C"):
            check(
                r["distinctAllocations"] == 4 and set(r["notes"]) == {"left", "right"},
                z + " fork",
            )
            for s in steps[1:3]:
                p = s["publication"]
                check(
                    p["ref"]["namespace"] == s["stage"]
                    and p["sha256"] == digest(r["notes"][s["stage"]]),
                    z + " note",
                )
            check(not trace[z]["visibleReads"], z + " private tool contents")
            check(
                steps[0]["tools"] in (["read_input"], ["read_artifact"])
                and steps[-1]["tools"].count("read_artifact") >= 2,
                z + " handoff",
            )
        else:
            for v in trace[z]["visibleReads"]:
                if v["complete"]:
                    check(
                        v["digest"] == r["inputs"]["source"] and not v["truncated"],
                        z + " read",
                    )


def evidence_ids(s):
    return set(re.findall(r"\bR\d{3}\b", s or ""))


def matches(line, key):
    if not line:
        return False
    if line[0] == "OPEN":
        return key["target"] is None
    return key["target"] is not None and line[1].casefold() == key["target"].casefold()


def summarize(run, key, trace):
    text = run["output"] or ""
    v = assess(text, key)
    trimmed = assess("\n".join(line for line in text.splitlines() if line.strip()), key)
    head = short(text)
    stages = run["stages"]
    c = Counter(
        n=1,
        solvable=int(key["target"] is not None),
        tokens=run["tokens"],
        usd=Decimal(run["cost"]),
        files=run["traceFiles"],
        failedCalls=sum(m["state"] != "succeeded" for m in trace["model"]),
        failedTokens=sum(
            m["input"] + m["output"]
            for m in trace["model"]
            if m["state"] != "succeeded"
        ),
        calls=run["calls"],
        priced=run["priced"],
        cached=int(run["cache"]["cachedInputTokens"]),
    )
    c.update(
        input=sum(s["inputTokens"] for s in stages),
        output=sum(s["outputTokens"] for s in stages),
        rejected=sum(len(s["rejected"]) for s in stages),
    )
    c.update(
        succeeded=int(run["native"] == "succeeded"),
        valid=int(v["status"] != "invalid"),
        published=int(v["status"] == "ANSWER"),
        abstained=int(v["status"] == "OPEN"),
        pivot=int(v["pivot"]),
        allRecords=int(v["allRecords"]),
        extra=int(bool(set(v["refs"]) - set(key["records"]))),
        lost=len(set(key["records"]) - set(v["refs"])),
        totalRefs=len(key["records"]),
    )
    c.update(
        correct=int(v["correct"]),
        wrong=int(v["wrong"]),
        rightOpen=int(v["open"]),
        exact=int(v["exact"]),
        refInText=int(key["pivot"] in evidence_ids(text)),
        allInText=int(set(key["records"]) <= evidence_ids(text)),
        withPivot=int(v["exact"] and v["pivot"]),
        withAll=int(v["exact"] and v["allRecords"]),
        whitespace=int(trimmed["exact"]),
        heading=int(matches(head, key)),
    )
    c.update(
        blankCorrect=int(trimmed["correct"]),
        blankWrong=int(trimmed["wrong"]),
        blankOpen=int(trimmed["open"]),
        blankValid=int(trimmed["status"] != "invalid"),
        blankAll=int(trimmed["allRecords"]),
    )
    if run["notes"] and set(run["notes"]) == {"left", "right"}:
        left, right = (run["notes"][k] for k in ("left", "right"))
        a, b = short(left), short(right)
        l, r = matches(a, key), matches(b, key)
        known = bool(a and b)
        added = evidence_ids(right).intersection(key["records"]) - evidence_ids(left)
        c.update(
            known=int(known),
            same=int(known and a == b),
            leftHit=int(l),
            rightHit=int(r),
            rightOnly=int(r and not l),
            rightRescue=int(known and r and not l),
            leftOnly=int(l and not r),
            both=int(l and r),
            neither=int(not l and not r),
            newRefs=int(bool(added)),
            newPivot=int(key["pivot"] in added),
            adopted=int(r and not l and v["exact"]),
            lostLeft=int(l and not v["exact"]),
        )
    else:
        ev = trace["events"]
        reads = [i for i, t in enumerate(ev) if t in ("read_input", "read_artifact")]
        full = sum(m["complete"] for m in trace["visibleReads"])
        c.update(
            fullOnce=int(full == 1),
            fullTwice=int(
                full == 2 and len(reads) == 2 and "model" in ev[reads[0] + 1 : reads[1]]
            ),
        )
    return c


def total(rows):
    c = Counter()
    for r in rows:
        c.update(r)
    return c


def pairwise(rows, keys, left, right, score="exact"):
    diffs = {
        k: rows[k + "-" + right][score] - rows[k + "-" + left][score] for k in keys
    }
    gain = [k for k, d in diffs.items() if d > 0]
    loss = [k for k, d in diffs.items() if d < 0]
    omit = [sum(v for k, v in diffs.items() if k[:-1] != f"d{i}") for i in range(1, 9)]
    return gain, loss, (min(omit), max(omit))


def report():
    pilot = fixtures()
    cases, keys, trace, d = map(load, ("materials", "keys", "trace", "results"))
    verify_runs(d, trace, cases)
    runs = d["runs"]
    print(
        "Pilot",
        dict(
            total(
                summarize(r, pilot, trace[z])
                for z, r in runs.items()
                if z.startswith("p0-")
            )
        ),
    )
    rows = {
        z: summarize(runs[z], keys[z.split("-")[0]], trace[z]) for z in expected_order()
    }
    for arm in ARMS:
        zz = [k + "-" + arm for k in keys]
        c = total(rows[z] for z in zz)
        print(arm, dict(c))
        for score in ("exact", "whitespace", "heading", "withAll"):
            print(
                score,
                "pairs",
                sum(
                    all(rows[f"d{i}{v}-{arm}"][score] for v in "ab")
                    for i in range(1, 9)
                ),
            )
        print("median seconds", median(runs[z]["seconds"] for z in zz))
    print("Total", dict(total(rows.values())))
    for l, r in (
        ("A", "S"),
        ("A", "I"),
        ("A", "C"),
        ("S", "I"),
        ("S", "C"),
        ("I", "C"),
    ):
        print(
            l,
            r,
            [
                (s, pairwise(rows, keys, l, r, s))
                for s in ("exact", "whitespace", "heading")
            ],
        )
    for k, key in keys.items():
        print(
            k,
            key["target"],
            [
                (
                    arm,
                    short(runs[k + "-" + arm]["output"]),
                    rows[k + "-" + arm]["exact"],
                    rows[k + "-" + arm]["lost"],
                )
                for arm in ARMS
            ],
        )


if __name__ == "__main__":
    report()
