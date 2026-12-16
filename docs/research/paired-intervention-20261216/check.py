"""Offline replay of G44 pins, blinded reads, accounting and paired outcomes."""

import json
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from statistics import median

import oracle
from cases import check, pilot
from design import ARMS, BUDGET, CHECKS, GRANT, HERE, PUBLISH, source, workflow
from hard import extra
from panel import panel
from replay import puzzle, third
from score import aggregate, answer, grade, hit, transition


def load(name):
    return json.loads((HERE / (name + ".json")).read_bytes())


def digest(text):
    return sha256(text.encode()).hexdigest()


def fixtures():
    prior = load("../long-reading-20261216/results")["runs"]
    controls = {
        "incorrect input state": ("d1b-C", "right", ["72/3=24", "Thorn"]),
        "wrong transformation": ("d3b-S", None, ["17, L 18", "L sole lowest"]),
        "mislabeled uncertainty": ("d6b-I", None, ["ANSWER | -", "neither studio"]),
        "missing observation": ("d2b-A", None, ["OPEN | -", "missing fact"]),
        "correct leader": ("d3b-A", None, ["ANSWER | Lake", "L 52"]),
    }
    for kind, (key, note, fragments) in controls.items():
        row = prior[key]
        text = row["notes"][note] if note else row["output"]
        check(all(fragment in text for fragment in fragments), kind)
    key = {"target": "AB"}
    right = "ANSWER | AB\nsource"
    wrong = "ANSWER | BA\nsource"
    unclear = "OPEN | -\nnot fixed"
    for text, expected in [
        (right, "RIGHT"),
        (wrong, "WRONG"),
        (unclear, "REFUSED"),
        (None, "LOST"),
        ("ANSWER | -\nreason", "INVALID"),
        ("ANSWER | AB", "INVALID"),
    ]:
        check(grade(text, key) == expected, "fixture " + expected)
    keys = {"x": key, "y": key, "z": {"target": None}}
    old = {"x": right, "y": wrong, "z": unclear}
    new = {"x": wrong, "y": right, "z": wrong}
    check(
        transition(old, new, keys) == Counter(harmed=2, rescued=1, changed=3),
        "paired transitions",
    )
    check(
        aggregate(new, keys)["published"] == 3
        and aggregate(old, keys)["RESOLVED_OPEN"] == 1,
        "denominators",
    )


def panels():
    rows, keys = {}, {}
    focus, targets = {}, {}
    for i, n in enumerate([42, 48, 54, 60, 66]):
        focus[f"t{i}"], targets[f"t{i}"] = puzzle(420 + i, "points", n)
    docs, formal, order = panel()
    check(order == load("order"), "priority")
    for name, (d, k) in [
        ("calibration", pilot()),
        ("extra", extra()),
        ("third", third()),
        ("focus", (focus, targets)),
        ("materials", (docs, formal)),
    ]:
        if name == "extra":
            for key in k.values():
                oracle.verify(key)
        check(
            load(name) == d and load(name + "-keys") == json.loads(json.dumps(k)), name
        )
        check(not set(rows) & set(d), "development overlap")
        rows.update(d)
        keys.update(k)
    check(len({source(x) for x in rows.values()}) == len(rows) == 39, "unique projects")
    check(
        all(set(row) == {"goal", "material"} for row in rows.values()), "exposed fields"
    )
    check(sum(k["target"] is None for k in formal.values()) == 4, "ambiguous")
    return rows, keys, formal


def verify_runs(data, rows, supplement=False):
    runs = data["runs"]
    pin = data["pin"]
    frozen = data["formal"]
    materials = json.dumps(
        load("weighted" if supplement else "materials"),
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    check(
        frozen["materials"] == digest(materials)
        and frozen["concurrency"] == 8
        and frozen["order"] == load("weighted-order" if supplement else "order")
        and frozen["arms"] == list(ARMS),
        "frozen",
    )
    expected = (
        set(frozen["order"])
        | {i + "-B" for i in rows}
        | {i + "-" + a for i in ["q3", "r5"] if i in rows for a in CHECKS}
    )
    blocked = {
        d + "-" + a
        for d in rows
        if d.startswith(("d", "w")) and not runs[d + "-B"]["output"]
        for a in CHECKS
    }
    check(blocked == set(data["blocked"]) and set(runs) == expected - blocked, "matrix")
    check(len({x["run"] for x in runs.values()}) == len(runs), "distinct assignments")
    check(len({x["project"] for x in runs.values()}) == len(rows), "project count")
    manifest = {}
    for arm in ARMS:
        wf = workflow(arm)
        spec = wf["spec"]
        manifest[arm] = spec["stages"]
        ref = pin["workflows"][arm]
        check(
            ref["ref"] == wf["metadata"]
            and ref["budget"] == {"verificationReserve": 0, **spec["tokenBudget"]},
            arm + " pin",
        )
        check(
            all(
                s["tokenGrant"]["agents"]["worker"] == GRANT
                and s["objective"].endswith(PUBLISH)
                for s in spec["stages"].values()
            ),
            arm + " common terms",
        )
        check(
            sum(s["tokenGrant"]["agents"]["worker"] for s in spec["stages"].values())
            == ref["budget"]["maxTotalTokens"],
            arm + " budget",
        )
    check(GRANT * 3 == BUDGET == 983040, "shared budget")
    check(
        all(manifest[a]["decide"] == manifest["S"]["decide"] for a in CHECKS),
        "common judge",
    )
    check(
        "draft" not in manifest["I"]["verify"]["context"]["artifacts"], "blind config"
    )
    stages = set()
    stats = Counter()
    for z, r in runs.items():
        d, a = z.split("-")
        base = runs[d + "-B"]
        check(
            base["project"] == r["project"]
            and r["projectInputs"]["source"] == base["projectInputs"]["source"],
            z + " source pin",
        )
        inputs = {"source": digest(source(rows[d]))}
        if a != "B":
            inputs["draft"] = digest(base["output"])
            check(
                r["projectInputs"] == runs[d + "-S"]["projectInputs"],
                z + " shared revisions",
            )
        check(
            r["inputs"] == inputs
            and set(inputs) == set(r["projectInputs"]) == set(r["runInputs"]),
            z + " input bytes",
        )
        check(r["workflow"] == "research-g44-" + a.lower() + "@1", z + " workflow")
        b = r["budget"]
        check(
            b["maxTotalTokens"] == pin["workflows"][a]["budget"]["maxTotalTokens"]
            and r["tokens"] <= b["maxTotalTokens"]
            and not b["uncertain"],
            z + " budget",
        )
        steps = r["stages"]
        over = any(s["inputTokens"] + s["outputTokens"] > GRANT for s in steps)
        check(over == b["overrun"], z + " overrun signal")
        if over:
            check(
                r["native"] == "failed"
                and r["output"] is None
                and "worker_budget_exhausted" in steps[-1]["diagnostics"],
                z + " fail closed",
            )
        check(
            [s["stage"] for s in steps] == list(manifest[a])[: len(steps)],
            z + " stages",
        )
        check(
            r["tokens"]
            == int(b["spent"])
            == sum(s["inputTokens"] + s["outputTokens"] for s in steps),
            z + " usage",
        )
        check(
            r["calls"] == r["priced"] == sum(s["calls"] for s in steps)
            and r["coverage"] == "complete"
            and r["currency"] == "USD"
            and r["traceFiles"] > 0,
            z + " coverage",
        )
        refs = r["runInputs"].copy()
        for s in steps:
            n = s["stage"]
            check(s["id"] not in stages, z + " repeated stage")
            stages.add(s["id"])
            events = s["events"]
            calls = [e for e in events if e["event"] == "model"]
            check(
                len(calls) == s["calls"]
                and sum(e["input"] for e in calls) == s["inputTokens"]
                and sum(e["output"] for e in calls) == s["outputTokens"],
                z + " call usage",
            )
            if s["inputTokens"] + s["outputTokens"] > GRANT:
                check(
                    over
                    and s["state"] == "failed"
                    and sum(e["input"] + e["output"] for e in calls[:-1]) <= GRANT,
                    z + " last charged call",
                )
            allowed = set(manifest[a][n]["context"]["artifacts"])
            seen = set()
            writes = []
            text = r["review"] if n == "verify" else r["output"]
            for e in events:
                if e["event"] == "write_text_artifact" and e["state"] == "succeeded":
                    payload = e.get("text", text)
                    check(
                        e["sha256"] == digest(payload)
                        and e["answer"] == answer(payload),
                        z + " revision",
                    )
                    writes.append(e)
                if (
                    e["event"] not in ("read_artifact", "read_input")
                    or e["state"] != "succeeded"
                ):
                    continue
                kind = e.get("kind")
                if a == "I" and n == "verify":
                    check(
                        kind == "source"
                        or any(
                            w["ref"] == e.get("ref") and w["sha256"] == e.get("sha256")
                            for w in writes
                        ),
                        z + " blind access",
                    )
                if kind in inputs:
                    check(
                        kind in allowed
                        and inputs[kind] == e["sha256"]
                        and refs[kind] == e["ref"]
                        and not e["truncated"],
                        z + " read",
                    )
                    seen.add(kind)
                else:
                    check(
                        any(
                            e.get("ref") == w["ref"] and e.get("sha256") == w["sha256"]
                            for w in writes
                        ),
                        z + " unexpected read",
                    )
                    stats["own reads"] += 1
            if d.startswith(("d", "w")):
                stats["full" if allowed == seen else "missing"] += 1
                stats["blind"] += int(a == "I" and n == "verify" and seen == {"source"})
            if text is not None:
                check(
                    writes and writes[-1]["ref"] == s["publication"]["ref"],
                    z + " final revision",
                )
                check(s["publication"]["sha256"] == digest(text), z + " publication")
                if n == "verify":
                    inputs["review"] = digest(text)
                    refs["review"] = s["publication"]["ref"]
    print("read audit", dict(stats))
    rec = data["receiver"]
    check(
        rec["runs"] == len(runs)
        and rec["files"] == sum(r["traceFiles"] for r in runs.values())
        and not rec["gapRecorded"],
        "trace receiver",
    )


def path(runs, d, a, mid=False):
    base = runs[d + "-B"]
    if a == "B":
        return base["output"], base["tokens"]
    r = runs.get(d + "-" + a)
    if not r:
        return None, base["tokens"]
    if mid:
        spent = sum(
            s["inputTokens"] + s["outputTokens"]
            for s in r["stages"]
            if s["stage"] == "verify"
        )
        return r["review"], base["tokens"] + spent
    return r["output"], base["tokens"] + r["tokens"]


def group(runs, keys):
    scores = {}
    for a in ARMS:
        for mid in [False] if a == "B" else [True, False]:
            name = a + "v" if mid else a
            outputs = {d: path(runs, d, a, mid)[0] for d in keys}
            tokens = [path(runs, d, a, mid)[1] for d in keys]
            stat = aggregate(outputs, keys)
            if a == "B":
                base = outputs
            if mid:
                review = outputs
            scores[name] = {
                "counts": dict(stat),
                "tokens": sum(tokens),
                "median": median(tokens),
                "mean": round(sum(tokens) / len(keys), 1),
                "fromBase": dict(transition(base, outputs, keys)),
                "recall": stat["RIGHT"] / stat["answerable"],
                "precision": stat["RIGHT"] / stat["published"]
                if stat["published"]
                else None,
            }
            if not mid and a != "B":
                scores[name]["fromReview"] = dict(transition(review, outputs, keys))
    return scores


def recommend(scores):
    viable = [
        a
        for a in ARMS
        if scores[a]["recall"] > 0.8 and (scores[a]["precision"] or 0) > 0.93
    ]
    if not viable:
        return "none"
    return max(
        viable,
        key=lambda a: (
            scores[a]["recall"],
            scores[a]["precision"],
            -scores[a]["tokens"],
        ),
    )


def accounting(group):
    return {
        "runs": len(group),
        "native": dict(Counter(r["native"] for r in group)),
        "tokens": sum(r["tokens"] for r in group),
        "calls": sum(r["calls"] for r in group),
        "files": sum(r["traceFiles"] for r in group),
        "usd": str(sum(Decimal(r["cost"]) for r in group)),
    }


def summary(runs, keys):
    out = {}
    for name in ("all", "fixed", "conditional"):
        subset = {k: v for k, v in keys.items() if name == "all" or v["family"] == name}
        scores = group(runs, subset)
        out[name] = {"scores": scores, "choice": recommend(scores)}
    out["exclude"] = {}
    for d in keys:
        stats = group(runs, {k: v for k, v in keys.items() if k != d})
        out["exclude"][d] = {
            "choice": recommend(stats),
            "gain": {
                a: stats[a]["counts"]["exact"] - stats["B"]["counts"]["exact"]
                for a in CHECKS
            },
        }
    out["physical"] = {
        "pilot": accounting(
            [r for z, r in runs.items() if not z.startswith(("d", "w"))]
        ),
        "formal": accounting([r for z, r in runs.items() if z.startswith(("d", "w"))]),
    }
    out["ledger"] = {}
    for d, key in keys.items():
        row = {"truth": key["target"] or "OPEN"}
        for a in ARMS:
            for mid in [False] if a == "B" else [True, False]:
                text, tokens = path(runs, d, a, mid)
                row[a + ("v" if mid else "")] = {
                    "answer": answer(text),
                    "grade": grade(text, key),
                    "accepted": hit(text, key),
                    "tokens": tokens,
                }
        out["ledger"][d] = row
    return out


if __name__ == "__main__":
    fixtures()
    rows, keys, formal = panels()
    data = load("results")
    verify_runs(data, rows)
    result = summary(data["runs"], formal)
    check(result == load("metrics"), "metric drift")
    print(result["physical"])
    for a, s in result["all"]["scores"].items():
        print(a, s["counts"], s["fromBase"], s["tokens"])
    print("full paths meeting quality goals, chosen by plan", result["all"]["choice"])

    from weighted import weighted

    new, targets, order = weighted()
    check(
        new == load("weighted")
        and json.loads(json.dumps(targets)) == load("weighted-keys")
        and order == load("weighted-order"),
        "supplement pins",
    )
    check(
        not {source(x) for x in new.values()} & {source(x) for x in rows.values()},
        "panel overlap",
    )
    check(
        sum(v["B"]["grade"] in ("WRONG", "REFUSED") for v in result["ledger"].values())
        < 4,
        "extension eligibility",
    )
    more = load("weighted-results")
    check(more["pin"] == data["pin"], "same grant and model")
    for field in ("run", "project"):
        check(
            not {x[field] for x in more["runs"].values()}
            & {x[field] for x in data["runs"].values()},
            "new " + field,
        )
    verify_runs(more, new, True)
    result = summary(more["runs"], targets)
    check(result == load("weighted-metrics"), "weighted drift")
    print(result["physical"]["formal"])
    for a, s in result["all"]["scores"].items():
        print(a, s["counts"], s["fromBase"], s["tokens"])
    print("G44B choice", result["all"]["choice"])
