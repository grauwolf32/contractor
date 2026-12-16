"""Reconcile the frozen G41F pilot. Text labels apply to these six histories only."""

import json
from collections import Counter
from decimal import Decimal
from itertools import permutations
from math import factorial

from cases import HERE, ORDER, cases, check, digest


def score(question):
    sizes = [len(g["members"]) for g in question["groups"]]
    return sum(a * b for j, a in enumerate(sizes) for b in sizes[:j]), sum(sizes)


def selection(key, menu, turn, counts):
    text = menu["menu"]
    pool, qs = text["hypotheses"], text["questions"]
    check(len(qs) in (2, 3) and menu["orders"] == factorial(len(qs)), "permutations")
    scores = list(map(score, qs))
    best = max(scores)
    tied = scores.count(best) > 1
    counts.update(
        menus=1,
        ties=int(tied),
        empty=int(not pool),
        questions=len(qs),
        forecasts=sum(len(q["groups"]) for q in qs),
        known=sum(p[1] for p in scores),
        positions=len(pool) * len(qs),
        orders=menu["orders"],
        selected=len(turn["plan"]["predictions"]),
        disagree=int(menu["actual"] != menu["server"]),
    )
    for perm in permutations(qs):
        chosen = min(q["question"].encode() for q in perm if score(q) == best)
        check(chosen == qs[menu["server"] - 1]["question"].encode(), "selection")
    if key.endswith("H"):
        check(menu["actual"] == menu["server"], "server mismatch")
    for q in qs:
        members = [i for g in q["groups"] for i in g["members"]]
        check(
            len(members) == len(set(members))
            and all(1 <= i <= len(pool) for i in members),
            "forecast groups",
        )
    q = qs[menu["actual"] - 1]
    expected = {i: g["expected"] for g in q["groups"] for i in g["members"]}
    plan = turn["plan"]
    check(q["question"] == plan["question"] and text["state"] == plan["state"], "plan")
    check(
        plan["predictions"]
        == [
            {"hypothesis": pool[i - 1], "expected": expected[i]}
            for i in sorted(expected)
        ],
        "selected forecasts",
    )
    return "*" if tied else "."


def coverage(quotes):
    # The certified row alone does not connect C-47 to its seal.
    predicates = {
        "R": "use bay M unless",
        "P": "C-47 is the atlas, seal S-92",
        "E": "S-92    14:57     15:03",
        "K": "bay K serves the Fern Room",
    }
    return "".join(k for k, s in predicates.items() if any(s in q for q in quotes))


def verify(key, x, material, counts):
    case, arm = key.split("-")
    check(x["native"] == "succeeded" and x["coverage"] == "complete", key)
    check(x["workflow"] == f"research-open-{'hybrid' if arm == 'H' else 'llm'}@3", key)
    check(
        x["copiedSHA256"] == {k: digest(v) for k, v in material.items()}, "copied bytes"
    )
    b = x["budget"]
    check(
        b["maxTotalTokens"] == 983040
        and b["verificationReserve"] == 98304
        and not (b["overrun"] or b["uncertain"] or x["uncertain"]),
        "budget",
    )
    steps = x["stages"]
    check(
        x["traceok"]
        and x["calls"]
        == x["priced"]
        == x["traceCalls"]
        == sum(s["calls"] for s in steps),
        "call meter",
    )
    check(
        x["tokens"]
        == x["traceTokens"]
        == x["meter"]
        == int(b["spent"])
        == x["inputTokens"] + x["outputTokens"]
        == sum(s["tokens"] for s in steps),
        "tokens",
    )
    check(
        x["calls"] == x["matched"] + x["gatewayAmbiguous"]
        and x["matched"] == x["routeMatches"]["relace/fp4"],
        "price joins",
    )
    for s in steps:
        check(s["status"] == "succeeded", "delivery")
        if not s["calls"]:
            check(arm == "H" and s["name"].endswith("_select"), "server only")
            continue
        check(
            s["writes"] == 1
            and not s["skills"]
            and not s["instructionsWithSkillName"]
            and not any("skill" in t for t in s["toolsOffered"]),
            "worker",
        )
        check(
            s["tokens"] <= s["grant"]
            and s["throughWriteTokens"] + s["afterTokens"] == s["tokens"],
            "stage cost",
        )
        if s["name"].endswith(("_ask", "_last")):
            check(s["afterCalls"] == 0, "continuation")
        counts.update(
            writes=s["writes"], errors=len(s["rejected"]), followup=s["afterTokens"]
        )
        if s["name"].endswith("_select"):
            counts.update(selection=s["tokens"], selectionCalls=s["calls"])
    out = x["output"]
    hist = x["history"]
    check(len(hist) == len(x["menus"]) == 3, "turns")
    marks = ""
    quotes = []
    for t, m in zip(hist, x["menus"], strict=True):
        marks += selection(key, m, t, counts)
        ob = t["observation"]
        quote = ob["quote"] or ""
        check(quote in material["material"] and len(quote) <= 1024, "excerpt")
        check(ob["source"] == x["inputs"]["material"], "source revision")
        quotes.append(quote)
    check(out["citations"] == [e["turn"] for e in out["evidence"]], "citations")
    for e in out["evidence"]:
        row = hist[e["turn"] - 1]
        check(
            e["quote"]
            and all(
                e[field] == row["observation"][field]
                for field in ("quote", "source", "interpretation", "decision")
            ),
            "quote",
        )
        check(
            [{k: p[k] for k in ("hypothesis", "expected")} for p in e["predictions"]]
            == row["plan"]["predictions"],
            "forecast binding",
        )
    published = out["decision"] == "sufficient"
    check(published == bool(out["winner"]) == bool(out["conclusion"]), "status")
    if published:
        check(
            any(
                p["id"] == out["winner"] and p["hypothesis"] == out["conclusion"]
                for e in out["evidence"]
                for p in e["predictions"]
            ),
            "winner",
        )
    cited = coverage([e["quote"] for e in out["evidence"]])
    all_links = coverage(quotes)
    answer = out["conclusion"] or ""
    if case == "v2":
        check(
            "S-92" in out["reason"]
            and "lost" in out["reason"]
            and (not published or "unresolved" in answer),
            "missing entry",
        )
        counts.update(abstained=int(not published))
    else:
        room, other = ("Copper", "Fern") if case == "v1" else ("Fern", "Copper")
        check(
            published and room + " Room" in answer and other + " Room" not in answer,
            "room",
        )
        counts.update(correct=1, full=int(cited == "RPEK"))
    counts.update(
        published=int(published),
        tokens=x["tokens"],
        calls=x["calls"],
        matched=x["matched"],
        batches=x["traceFiles"],
        usd=Decimal(x["usd"]),
    )
    print(
        key,
        out["decision"],
        out["winner"],
        "cited",
        cited,
        "all",
        all_links,
        "ties",
        marks,
    )


def main():
    data = json.loads((HERE / "results.json").read_text())
    arms = data["arms"]
    check(
        list(arms) == data["order"] == ORDER
        and len({x["run"] for x in arms.values()}) == 6,
        "assignments",
    )
    check(len({x["project"] for x in arms.values()}) == 3, "projects")
    inputs = cases()
    totals = {"H": Counter(), "L": Counter()}
    for key, x in arms.items():
        check(
            all(
                arms[key[:3] + "H"][k] == arms[key[:3] + "L"][k]
                for k in ("project", "projectInputs", "copiedSHA256")
            ),
            "pair",
        )
        verify(key, x, inputs[key[:2]], totals[key[-1]])
    all_runs = totals["H"] + totals["L"]
    check(
        all_runs["tokens"] == 549922
        and all_runs["calls"] == 206
        and all_runs["usd"] == Decimal("0.031712220"),
        "published cost",
    )
    check(
        all_runs["correct"] == 4
        and all_runs["published"] == 5
        and all_runs["full"] == 3
        and all_runs["abstained"] == 1,
        "published metrics",
    )
    check(
        all_runs["ties"] == 10
        and all_runs["disagree"] == 4
        and all_runs["orders"] == 104
        and all_runs["selectionCalls"] == 27,
        "choice",
    )
    for label, c in [*totals.items(), ("all", all_runs)]:
        print(label, dict(c))


if __name__ == "__main__":
    main()
