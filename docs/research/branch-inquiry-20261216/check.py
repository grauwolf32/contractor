"""Reconcile G42 inputs, native results, human annotations and paired contrasts."""

import json
import re
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from statistics import median

from design import ARMS, BUDGET, HERE, source, workflow
from oracle import check, verify

TARGET = {
    "d1": "Reed",
    "d2": None,
    "d3": "Maple",
    "d4": "Ash",
    "d5": None,
    "d6": "11:00",
    "d7": None,
    "d8": "Lin",
}


def read(name):
    return json.loads((HERE / name).read_bytes())


def digest(text):
    return sha256(text.encode()).hexdigest()


def inspect_run(key, run, case, pins):
    _case_id, arm = key.split("-")
    pin = pins[arm]
    check(
        run["workflow"] == pin["ref"]["name"] + "@" + pin["ref"]["version"],
        "workflow pin",
    )
    if arm == "L":
        check(run["workflow"] == "research-open-llm@3", "control")
    else:
        generated = workflow(arm)
        check(generated["metadata"] == pin["ref"], "manifest version")
        check(
            sum(
                stage["tokenGrant"]["agents"]["worker"]
                for stage in generated["spec"]["stages"].values()
            )
            == BUDGET,
            "grant",
        )
    check(
        run["inputs"]
        == {
            k: digest(v)
            for k, v in (case if arm == "L" else {"source": source(case)}).items()
        },
        "input bytes",
    )
    check(
        run["traceFiles"] > 0
        and run["calls"] == sum(s["calls"] for s in run["stages"]),
        "calls",
    )
    check(
        run["coverage"] == "complete"
        and run["calls"] == run["priced"]
        and run["currency"] == "USD",
        "cost",
    )
    b = run["budget"]
    check(
        b["maxTotalTokens"] == BUDGET and not b["uncertain"] and not b["overrun"],
        "limit",
    )
    check(
        sum(s["inputTokens"] + s["outputTokens"] for s in run["stages"])
        == run["tokens"]
        == int(b["spent"]),
        "spend",
    )
    check(
        all(set(t["tools"]).isdisjoint({"ask_human"}) for t in run["stages"]),
        "no owner input",
    )
    if run["native"] != "succeeded":
        check(run["output"] is None, "failed delivery")
        return
    if arm == "L":
        check(
            all(q in case["material"] for q in run["output"]["quotes"]),
            "control excerpt",
        )
        return
    expected = ["capture", "left", "right", "finish"]
    steps = run["stages"]
    check(
        [s["stage"] for s in steps] == expected and len({s["id"] for s in steps}) == 4,
        "fork steps",
    )
    check(
        run["distinctAllocations"] == 4 and all(s["allocations"] == 1 for s in steps),
        "allocation isolation",
    )
    check(
        steps[0]["calls"] == 1
        and steps[0]["tools"] in (["read_input"], ["read_artifact"]),
        "source read",
    )
    for s in steps[1:3]:
        side = s["stage"]
        check(
            s["publication"]["ref"]["namespace"] == side
            and s["publication"]["sha256"] == digest(run["notes"][side]),
            "note",
        )
        check(s["tools"] == ["write_text_artifact"], "branch publication")
    check(steps[-1]["publication"]["sha256"] == digest(run["output"]), "report")
    check(all(s["messages"] == 0 for s in steps[:3]), "checkpoint privacy")
    check(
        steps[-1]["messages"] == (steps[-1]["calls"] if arm[1] == "F" else 0),
        "receiver mode",
    )
    check(steps[-1]["tools"].count("read_artifact") >= 2, "read pair")


def inspect_control(key, run, case, history):
    turns = history["turns"]
    out = run["output"]
    check(1 <= len(turns) <= 3, key + " turns")
    check(bool(history["stop"]) == (len(turns) < 3), key + " stop")
    issued = []
    eligible = set()
    for i, t in enumerate(turns, 1):
        check(t["turn"] == i and 1 <= t["choice"] <= len(t["proposals"]), key + " menu")
        check(
            t["quote"] is None or t["quote"] in case["material"], key + " observation"
        )
        for prediction in t["predictions"]:
            h = prediction["hypothesis"]
            check(h in t["hypotheses"] and prediction["expected"], key + " forecast")
            if h not in issued:
                issued.append(h)
            if t["quote"] and i in out["citations"]:
                eligible.add(h)
    check(
        out["quotes"] == [turns[i - 1]["quote"] for i in out["citations"]],
        key + " citations",
    )
    if out["winner"]:
        check(out["conclusion"] in eligible, key + " eligibility")
        check(
            out["winner"] == f"H{issued.index(out['conclusion']) + 1}",
            key + " original wording",
        )
    else:
        check(out["conclusion"] is None, key + " abstention")
    if key == "d6-L":
        check(
            not issued
            and turns[0]["quote"]
            and "11:00" in history["stop"]
            and "11:00" in out["reason"],
            "early stop",
        )


def labels(key, run, ann, material):
    doc, arm = key.split("-")
    target = TARGET[doc]
    c = Counter(
        n=1,
        solvable=int(target is not None),
        calls=run["calls"],
        tokens=run["tokens"],
        usd=Decimal(run["cost"]),
        rejected=sum(len(t["rejected"]) for t in run["stages"]),
    )
    if run["native"] != "succeeded":
        c["loss"] = 1
        return c
    o = run["output"]
    if arm == "L":
        pub = o["decision"] == "sufficient"
        check(pub == bool(o["winner"]), "native winner")
        final = (o["conclusion"] or "") + " " + o["reason"]
        excerpts = o["quotes"]
    else:
        start = o.lstrip(" #*_").upper()
        check(start.startswith(("ANSWER", "OPEN")), key + " prefix")
        pub = start.startswith("ANSWER")
        final = o
        excerpts = [a or b for a, b in re.findall(r'“([^”]+)”|"([^"]+)"', o)]
        candidates = ann["sets"][key]
        left, right = [set(row.split()) for row in candidates]
        check(left and right, key + " annotation")
        c.update(
            distinct=len(left | right),
            new=len(right - left),
            different=int(left != right),
            distance=len(left ^ right),
            novel=int(bool(right - left)),
        )
        c.update(
            goalCopies=sum(material["goal"] in txt for txt in run["notes"].values())
        )
    # Exact matching is an auxiliary diagnostic. It cannot certify logical sufficiency.
    c["literal"] = int(
        any(len(t.split()) >= 4 and t in material["material"] for t in excerpts)
    )
    label = ann["answers"][doc][ARMS.index(arm)]
    check(label in ("+", "-", "?", "!"), key + " label")
    check(pub == (label in ("+", "-")), key + " publication")
    if label == "+":
        check(target and target.lower() in final.lower(), key + " correct answer")
    if label == "?":
        check(target is None, key + " justified abstention")
    c.update(
        published=int(pub),
        correct=int(label == "+"),
        bad=int(label == "-"),
        refusal=int(not pub),
        rightOpen=int(label == "?"),
        exact=int(label in ("+", "?")),
    )
    return c


def aggregate(rows):
    c = Counter()
    for row in rows:
        c.update(row)
    return c


def main():
    verify()
    d = read("results.json")
    cases = read("materials.json")
    pilot = read("calibration.json")
    check(
        digest(
            json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        )
        == d["formal"]["materials"],
        "input panel",
    )
    ann = read("annotations.json")
    order = [
        i + "-" + ARMS[(ix + j) % len(ARMS)]
        for ix, i in enumerate(cases)
        for j in range(len(ARMS))
    ]
    check(order == d["formal"]["order"] and d["formal"]["concurrency"] == 8, "dispatch")
    runs = d["runs"]
    check(
        set(runs) == set(order) | {"p0-" + k for k in ARMS}
        and len({r["run"] for r in runs.values()}) == 45,
        "assignments",
    )
    check(len({r["project"] for r in runs.values()}) == 9, "projects")
    controls = read("control.json")
    check(set(controls) == {z for z in runs if z.endswith("-L")}, "control histories")
    check(tuple(ann["arms"]) == ARMS and set(ann["answers"]) == set(cases), "rubric")
    check(set(ann["sets"]) == set(order) - set(controls), "pair coverage")
    for z, run in runs.items():
        doc, arm = z.split("-")
        base = runs[doc + "-IR"]
        check(run["project"] == base["project"], "paired projects")
        if arm != "L":
            check(run["projectInputs"] == base["projectInputs"], "source revision")
        inspect_run(z, run, (pilot | cases)[doc], d["pin"]["workflows"])
        if arm == "L":
            inspect_control(z, run, (pilot | cases)[doc], controls[z])
    print(
        "Trace files",
        sum(r["traceFiles"] for r in runs.values()),
        "priced calls",
        sum(r["priced"] for r in runs.values()),
    )
    rows = {z: labels(z, runs[z], ann, cases[z.split("-")[0]]) for z in order}
    print(
        "Calibration",
        sum(r["tokens"] for z, r in runs.items() if z.startswith("p0-")),
        sum(Decimal(r["cost"]) for z, r in runs.items() if z.startswith("p0-")),
    )
    for k in ARMS:
        members = [z for z in order if z.endswith("-" + k)]
        print(
            k,
            dict(aggregate(rows[z] for z in members)),
            "median seconds",
            median(runs[z]["seconds"] for z in members),
        )
    print("Overall", dict(aggregate(rows.values())))
    for factor, group in [
        ("same", ("IR", "IF")),
        ("challenge", ("CR", "CF")),
        ("resume", ("IR", "CR")),
        ("fresh", ("IF", "CF")),
    ]:
        c = aggregate(row for z, row in rows.items() if z.split("-")[1] in group)
        print(
            factor,
            {
                name: c[name]
                for name in ("n", "exact", "tokens", "different", "distance", "novel")
            },
        )
    for l, r in [
        ("IR", "CR"),
        ("IF", "CF"),
        ("IR", "IF"),
        ("CR", "CF"),
        *(("L", a) for a in ARMS[:-1]),
    ]:
        deltas = [
            rows[i + "-" + r]["exact"] - rows[i + "-" + l]["exact"] for i in cases
        ]
        print(
            l,
            "to",
            r,
            "wins",
            deltas.count(1),
            "losses",
            deltas.count(-1),
            "leave one out",
            sorted({sum(deltas) - x for x in deltas}),
        )
    for z in order:
        if not rows[z]["exact"] or not rows[z]["literal"] or rows[z]["new"]:
            print(
                z,
                "exact",
                rows[z]["exact"],
                "literal",
                rows[z]["literal"],
                "added",
                rows[z]["new"],
            )


if __name__ == "__main__":
    main()
