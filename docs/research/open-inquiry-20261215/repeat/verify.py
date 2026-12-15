"""Reconcile the G41B archive and replay actual menus without a model."""

import hashlib
import itertools
import json
import subprocess
from collections import Counter
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARMS = {
    "D": "research-open@2",
    "H": "research-open-hybrid@2",
    "L": "research-open-llm@2",
}
HASH = "7a8414602180c6487d0e81d71eb2f68cbce1455b11912e885ab4e9fa67208a30"


def read(path):
    return json.loads(path.read_bytes())


def packed(x):
    return json.dumps(
        x, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def check(condition, name):
    if not condition:
        raise ValueError(name)


def counts(cases, data, arm):
    c = Counter()
    usd = Decimal(0)
    for key, case in cases.items():
        c["assigned"] += 1
        c["answerable"] += int(case["answer"] is not None)
        v = data[key][arm]
        c[v["grade"]] += 1
        if not v.get("run"):
            continue
        usd += Decimal(v["usd"])
        c.update({n: v[n] for n in ("tokens", "calls", "traceFiles")})
        if v["output"]:
            c["published"] += int(v["output"]["decision"] == "sufficient")
            c["reviewed"] += 1
            if case["answer"] is None:
                c["correctAbstentions"] += int(v["grade"] == "abstain")
            elif v["grade"] == "abstain":
                hist = v["history"]
                if not any(t["plan"]["predictions"] for t in hist):
                    c["noForecast"] += 1
                elif not any(
                    t["plan"]["predictions"] and t["observation"].get("quote")
                    for t in hist
                ):
                    c["noJointTurn"] += 1
                else:
                    c["otherAbstention"] += 1
    check(c["correct"] + c["weak"] + c["wrong"] == c["published"], "publication")
    return dict(
        c,
        usd=str(usd),
        passed=bool(
            5 * c["correct"] > 4 * c["answerable"]
            and 100 * c["correct"] > 93 * c["published"]
        ),
    )


def forecast(menu, q):
    obs = {n: g["expected"] for g in q["groups"] for n in g["members"]}
    return [
        {"hypothesis": h, "expected": obs[i]}
        for i, h in enumerate(menu["hypotheses"], 1)
        if i in obs
    ]


def rank(q):
    sizes = [len(g["members"]) for g in q["groups"]]
    return (sum(x * y for x, y in itertools.combinations(sizes, 2)), sum(sizes))


def review(v, x):
    if v["native"] != "succeeded":
        check(
            v["output"] is None and v["grade"] in ("failed", "cancelled"),
            "technical loss",
        )
        return
    out = v["output"]
    check(
        v["stages"][-1]["reviewConfirmed"] and len(v["history"]) in (1, 2, 3),
        "delivery",
    )
    check(out["goal"] == x["goal"], "goal")
    check(out["history"]["namespace"] == f"r{len(v['history'])}_assess", "history")
    check(out["citations"] == [e["turn"] for e in out["evidence"]], "citations")
    ids = {}
    cited = set()
    for i, t in enumerate(v["history"], 1):
        ps = []
        for f in t["plan"]["predictions"]:
            ident = ids.setdefault(f["hypothesis"].strip(), f"H{len(ids) + 1}")
            ps.append(dict(f, id=ident))
        obs = t["observation"]
        check(obs["source"] == v["inputs"]["material"], "source revision")
        check(not obs.get("quote") or obs["quote"] in x["material"], "quote")
        for e in out["evidence"]:
            if e["turn"] != i:
                continue
            check(obs["quote"] and all(e[k] == obs[k] for k in obs), "source evidence")
            check(
                e["predictions"] == ps and e["question"] == t["plan"]["question"],
                "plan",
            )
            cited.update(p["id"] for p in ps)
    if out["decision"] == "sufficient":
        check(
            v["grade"] in ("correct", "weak", "wrong") and out["winner"] in cited,
            "issued",
        )
        check(ids[out["conclusion"].strip()] == out["winner"], "winner")
        check(x["answer"] is not None or v["grade"] == "wrong", "unsupported")
    else:
        check(
            out["decision"] == "insufficient" and v["grade"] == "abstain", "abstention"
        )
        check(out["conclusion"] is None and out["winner"] is None, "no promotion")


def reconcile(study, cases, *, route_check=False):
    runs = set()
    projects = set()
    stream, expected = [], []
    for key, x in cases.items():
        row = study[key]
        check(set(row) == (set(ARMS) if key == "pilot" else {"H", "L"}), key)
        shared = set()
        for arm, v in row.items():
            if v["grade"] == "unsent":
                check("run" not in v, "unsent")
                continue
            shared.add((v["project"], packed(v["projectInputs"])))
            check(
                set(v["inputs"]) == set(v["projectInputs"]) == {"goal", "material"},
                "slots",
            )
            for name in ("goal", "material"):
                check(
                    hashlib.sha256(x[name].encode()).hexdigest()
                    == v["copiedSHA256"][name],
                    "copied bytes",
                )
            check(v["workflow"] == ARMS[arm] and v["run"] not in runs, "identity")
            runs.add(v["run"])
            check(v["traceok"] and v["calls"] == v["traceCalls"], "traces")
            check(v["tokens"] == v["traceTokens"] == v["meter"], "meter")
            if route_check and key == "relace":
                check(v["native"] == v["grade"] == "cancelled", "operator stop")
                check(v["uncertain"] and v["coverage"] == "partial", "partial")
                check(v["calls"] == v["priced"] + 1 and v["overrun"], "overrun")
                check(v["stages"][-1]["tokens"] > 65536, "designer over grant")
            else:
                check(not v["uncertain"] and v["coverage"] == "complete", "coverage")
                check(v["calls"] == v["priced"], "priced")
                check(v["meter"] <= 983040, "budget")
            for n in ("tokens", "calls"):
                check(v[n] == sum(s[n] for s in v["stages"]), "stage totals")
            review(v, x)
            for m in v["menus"]:
                menu = m["menu"]
                questions = menu["questions"]
                top = min(
                    questions, key=lambda q: (*(-n for n in rank(q)), q["question"])
                )
                check(questions.index(top) + 1 == m["server"], "server ranking")
                check(
                    arm != "D" and (arm != "H" or m["actual"] in (None, m["server"])),
                    "selector",
                )
                if v["output"]:
                    t = v["history"][m["turn"] - 1]
                    plan = t["plan"]
                    real = questions[m["actual"] - 1]
                    check(
                        plan["state"] == menu["state"]
                        and plan["question"] == real["question"],
                        "chosen",
                    )
                    check(
                        plan["predictions"] == forecast(menu, real), "chosen forecasts"
                    )
                    check(
                        t["observation"]["decision"]["namespace"]
                        == f"r{m['turn']}_select",
                        "observed",
                    )
                orders = list(itertools.permutations(questions))
                check(len(orders) == m["orders"], "orders")
                for qs in orders:
                    stream.append(packed(dict(menu, questions=qs)))
                    expected.append(
                        {
                            "kind": "ask",
                            "state": menu["state"],
                            "question": top["question"],
                            "predictions": forecast(menu, top),
                        }
                    )
        check(len(shared) <= 1, "same project and revisions")
        if shared:
            project = shared.pop()[0]
            check(project not in projects, "separate project")
            projects.add(project)
    if stream:
        r = subprocess.run(
            ["go", "run", str(HERE.parent / "replay.go")],
            cwd=ROOT,
            input=b"\n".join(stream) + b"\n",
            stdout=subprocess.PIPE,
            check=True,
        )
        check(
            [json.loads(line) for line in r.stdout.splitlines()] == expected, "replay"
        )
    print(
        len(projects),
        "projects,",
        len(runs),
        "runs,",
        len(stream),
        "menu orders checked",
    )


def routes():
    data = read(HERE / "calibration.json")
    glm = "glm-5.3-flash"
    deepseek = "deepseek-v4.1-flash-1214"
    check(data["cases"]["wafer"] == data["cases"]["relace"], "same calibration")
    check(set(data["panel"]) == {"wafer", "relace"}, "pilot cells")
    check(len(data["profiles"][glm]) == 5, "role count")
    check(data["profiles"][glm] == data["profiles"][deepseek], "role parity")
    for route, group in data["panel"].items():
        model, tag, origin = (
            (glm, "wafer/nvfp4", "server")
            if route == "wafer"
            else (deepseek, "relace/fp4", "project")
        )
        for v in group.values():
            check(v["selection"]["source"] == origin, "profile source")
            check(set(v["selection"]["profiles"]) == {model}, "profile")
            check("/" + model + "@" in v["alias"], "worker alias")
            check(
                v["routeMatches"] == {tag: v["priced"]} and v["matched"] == v["priced"],
                "tariff matches",
            )
            check(v["inputTokens"] + v["outputTokens"] == v["tokens"], "usage")
            stages = {s["name"]: s for s in v["stages"]}
            for write in v["writes"]:
                stage = stages[write["stage"]]
                check(
                    write["success"] == stage["accepted"].count(write["tool"]), "writes"
                )
                check(
                    write["calls"] == stage["calls"] > write["afterCalls"], "call split"
                )
                check(
                    write["throughWriteTokens"] + write["afterTokens"]
                    == stage["tokens"],
                    "usage split",
                )
            if route == "wafer":
                check("East Gallery" in v["output"]["conclusion"], "venue")
                check(
                    any(
                        "approved East Gallery" in e["quote"]
                        for e in v["output"]["evidence"]
                    ),
                    "approval",
                )
            else:
                check(v["writes"][-1]["success"] > 1, "repeated decision")
    reconcile(
        data["panel"],
        {k: dict(v, answer="East Gallery") for k, v in data["cases"].items()},
        route_check=True,
    )
    return data


def main():
    pilot = routes()
    data = read(HERE / "evidence.json")
    check(pilot["revision"] == data["revision"], "same release")
    for key in ("goal", "material"):
        check(pilot["cases"]["wafer"][key] == data["calibration"][key], "same inputs")
    cases = read(HERE.parent / "holdout.json")
    check(hashlib.sha256(packed(cases)).hexdigest() == HASH, "changed cases")
    check(
        len(cases) == 15 and sum(v["answer"] is not None for v in cases.values()) == 12,
        "matrix",
    )
    check(set(data["panel"]) == set(cases), "denominators")
    reconcile(
        dict(data["panel"], pilot=data["pilot"]), dict(cases, pilot=data["calibration"])
    )
    check(set(data["retired"]) == {"a1", "a2", "a3", "b1"}, "Direct cut")
    for key, v in data["retired"].items():
        check(
            v["workflow"] == ARMS["D"]
            and v["project"] == data["panel"][key]["H"]["project"],
            "retired project",
        )
        check(
            v["tokens"] == v["meter"] == v["traceTokens"]
            and v["calls"] == v["traceCalls"] == v["priced"],
            "retired usage",
        )
    for arm in "HL":
        c = counts(cases, data["panel"], arm)
        check(c == data["totals"][arm], arm)
        print(arm, c)


if __name__ == "__main__":
    main()
