"""Independent checks for G40 lengths, grids, choices, paired labels and paid work."""

import ast
import json
import operator
from collections import Counter
from decimal import Decimal
from hashlib import sha256
from itertools import product
from pathlib import Path

from panel import POOL

ROOT = Path(__file__).parent
KEYS = ["amber@1", "jade@1", "opal@1", "ruby@1"]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def compute(expr, xyz):
    # Interpret only the authored expressions printed in the panel.
    if isinstance(expr, ast.Name):
        return xyz["abc".index(expr.id)]
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.BinOp):
        op = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.BitXor: operator.xor,
            ast.FloorDiv: operator.floordiv,
            ast.Mod: operator.mod,
        }[type(expr.op)]
        return op(compute(expr.left, xyz), compute(expr.right, xyz))
    if isinstance(expr, ast.IfExp):
        test = expr.test
        check(
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Gt),
            "comparison",
        )
        use = compute(test.left, xyz) > compute(test.comparators[0], xyz)
        return compute(expr.body if use else expr.orelse, xyz)
    if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
        return {"abs": abs, "max": max, "min": min}[expr.func.id](
            *(compute(v, xyz) for v in expr.args)
        )
    raise ValueError("unrecognized expression")


def main(root=None):
    root = root or ROOT
    lock, evidence, scores = [
        json.loads((root / name).read_bytes())
        for name in ("lock.json", "evidence.json", "results.json")
    ]
    for name in ("panel.py", "choices.py", "PLAN.md"):
        check(
            sha256(
                ((root if name == "PLAN.md" else ROOT) / name).read_bytes()
            ).hexdigest()
            == lock["hashes"][name],
            "freeze",
        )
    devices = lock["panel"]
    grant = lock["limit"] // 3
    check(grant in (32768, 98304), "grant size")
    check(
        len(devices) == 24
        and Counter(c["truth"] for c in devices.values()) == dict.fromkeys(KEYS, 6),
        "balance",
    )
    grid = list(product(range(6), repeat=3))
    oracle = {}
    for f, options in POOL.items():
        check(
            Counter(c["truth"] for c in devices.values() if c["family"] == f)
            == dict.fromkeys(KEYS, 1),
            "family",
        )
        for j, (rule, fn) in enumerate(options):
            tree = ast.parse(rule, mode="eval").body
            values = {x: compute(tree, x) for x in grid}
            check(all(fn(*x) == values[x] for x in grid), "forecast " + rule)
            oracle[f, j] = values
    all_runs = evidence["pilot"] + evidence["runs"]
    check(len({x["run"] for x in all_runs}) == len(all_runs), "physical runs")
    logs = {r["key"]: r for r in evidence["runs"]}
    for item in all_runs:
        check(
            item["tokens"] == sum(a + b for a, b in item["counts"])
            and len(item["counts"]) == item["calls"],
            "usage",
        )
        check(
            item["coverage"] == "complete"
            and item["priced"] >= item["calls"]
            and item["trace"]
            and item["files"],
            "telemetry",
        )
        check(item["overGrant"] == (item["tokens"] > grant), "grant")
    for group, rows in [("physical", evidence["runs"]), ("pilot", evidence["pilot"])]:
        cost = scores["summary"]["execution"][group]
        check(
            cost["tokens"] == sum(x["tokens"] for x in rows)
            and Decimal(cost["dollars"]) == sum(Decimal(x["usd"]) for x in rows),
            "receipt",
        )
    expected = set()
    for i, c in devices.items():
        f = c["family"]
        hyp = [oracle[f, j] for j in c["versions"]]
        check(
            len({tuple(z.values()) for z in [*hyp, oracle[f, c["outside"]]]}) == 5,
            "omitted version",
        )
        check(
            all(
                len({z[x] for z in [*hyp, oracle[f, c["outside"]]]}) == 1
                for x in [(0, 0, 0), (3, 3, 3)]
            ),
            "facts",
        )
        for arm in ("FC", "FL", "GC", "GL"):
            prefix = []
            menu = c["fixed"]
            if arm[0] == "G":
                prefix.append(i + "-make")
                gen = logs[prefix[-1]]
                menu = (gen["output"] or {}).get("questions", [])
                if (
                    gen["native"] != "succeeded"
                    or gen["tokens"] > grant
                    or len(menu) != 4
                    or any(
                        tuple(x) not in grid or tuple(x) in [(0, 0, 0), (3, 3, 3)]
                        for x in menu
                    )
                    or len(set(map(tuple, menu))) != 4
                ):
                    menu = []
            index = None
            if menu and arm[1] == "L":
                prefix.append(i + "-" + arm[0].lower())
                choose = logs[prefix[-1]]
                val = (choose["output"] or {}).get("choice")
                if (
                    choose["native"] == "succeeded"
                    and type(val) is int
                    and 1 <= val <= 4
                ):
                    index = val - 1
            elif menu:
                index = next(
                    (
                        k
                        for k, x in enumerate(menu)
                        if len({z[tuple(x)] for z in hyp}) > 1
                    ),
                    None,
                )
            if sum(logs[k]["tokens"] for k in prefix) > grant * 2:
                index = None
            for cond in ["closed", "open", "missing"] if c["stress"] else ["closed"]:
                expected.add((i, arm, cond))
                (rec,) = [
                    a
                    for a in scores["paths"]
                    if (a["case"], a["arm"], a["condition"]) == (i, arm, cond)
                ]
                check(index == rec["index"], "selection")
                spent = prefix.copy()
                guess = ""
                if index is not None:
                    x = tuple(menu[index])
                    groups = Counter(h[x] for h in hyp)
                    check(
                        rec["input"] == list(x)
                        and rec["singles"] == sum(n == 1 for n in groups.values()),
                        "utility",
                    )
                    check(
                        rec["pairs"]
                        == 6 - sum(n * (n - 1) // 2 for n in groups.values()),
                        "split",
                    )
                    link = evidence["mapping"][i + "-" + arm + "-" + cond]
                    spent.append(link)
                    run = logs[link]
                    if run["native"] == "succeeded" and rec["tokens"] <= grant * 3:
                        guess = run["output"]["candidate"]
                    check(
                        rec["uniqueTrue"]
                        == (
                            cond != "missing" and groups[oracle[f, c["target"]][x]] == 1
                        ),
                        "unique",
                    )
                check(
                    spent == rec["nodes"]
                    and rec["tokens"] == sum(logs[k]["tokens"] for k in spent),
                    "path",
                )
                truth = (
                    None
                    if cond == "missing"
                    else KEYS[c["versions"].index(c["target"])]
                )
                check(
                    rec["truth"] == truth
                    and rec["correct"] == (guess == truth)
                    and rec["wrong"] == bool(guess and guess != truth),
                    "verdict",
                )
    check(len(expected) == len(scores["paths"]) == 120, "paths")
    print(
        "Verified",
        len(all_runs),
        "receipts,",
        len(expected),
        "paths,",
        len(oracle) * len(grid),
        "forecasts",
    )


if __name__ == "__main__":
    main()
