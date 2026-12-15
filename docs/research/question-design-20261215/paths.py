"""Reconstruct the decisions first. Only the observation step reads the device label."""

from choices import (
    ARMS,
    LIMIT,
    digest,
    first_split,
    require,
    selected,
    snapshot,
    valid_menu,
)
from panel import SEEDS, reading, row, visible


def paths(cases, logs, limit=LIMIT):
    require(limit in (98304, 294912), "unregistered budget")
    grant = limit // 3
    decisions = {}
    for i, c in sorted(cases.items()):
        g = logs[i + "-make"]
        ok = (
            g["native"] == "succeeded"
            and valid_menu(g["output"], [list(x) for x in SEEDS])
            and g["tokens"] <= grant
        )
        menus = {"F": [row(c, x) for x in c["fixed"]]}
        if ok:
            menus["G"] = [row(c, x) for x in g["output"]["questions"]]
        for arm in ARMS:
            basis, selector = arm
            m = menus.get(basis)
            runs = [i + "-make"] if basis == "G" else []
            idx = None
            reason = ""
            if m is None:
                reason = "generation"
            elif selector == "C":
                idx = first_split(m)
                if idx is None:
                    reason = "no-split"
            else:
                k = i + "-" + basis.lower()
                runs.append(k)
                pick = logs[k]
                if pick["native"] == "succeeded":
                    idx = selected(pick["output"])
                if idx is None:
                    reason = "selection"
            if sum(logs[k]["tokens"] for k in runs) > limit - grant:
                reason = "reserve"
                idx = None
            decisions[i + "-" + arm] = {
                "menu": m,
                "arm": arm,
                "case": i,
                "prefix": runs,
                "index": idx,
                "question": m[idx] if idx is not None else None,
                "skip": reason,
            }
    return decisions


def observe(cases, decisions):
    jobs, mapping, seen = {}, {}, {}
    for tag, d in decisions.items():
        i = d["case"]
        c = cases[i]
        chosen = d["question"]
        for condition in ["closed", "open", "missing"] if c["stress"] else ["closed"]:
            key = tag + "-" + condition
            if chosen is None:
                mapping[key] = None
                continue
            device = {**c, "target": c["outside"]} if condition == "missing" else c
            y = reading(device, chosen["input"])
            s = snapshot(visible(c), chosen, y, closed=condition == "closed")
            h = (i, digest(s))
            if h not in seen:
                job = i + "-r" + str(len(jobs) + 1)
                jobs[job] = [i, "review", s]
                seen[h] = job
            mapping[key] = seen[h]
    require(len(mapping) == 120 and len(jobs) <= 120, "review schedule")
    return jobs, mapping
