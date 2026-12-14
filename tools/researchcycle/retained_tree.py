"""G21. Project the accepted registry into distinct, testable order rules."""

from itertools import product

BRANCHES = ("amount", "membership")
CORE = ("ge", "gt", "member", "and", "strict", "or")
EXTRA = ("rebate", "rebateplus")


def predict(label, k, row):
    a, m = row
    if label == "member":
        return int(m)
    if label == "never":
        return 0
    if label.startswith("cuts/"):
        _, ordinary, member = label.split("/")
        return int(a >= int(member if m else ordinary))
    if label not in CORE + EXTRA + ("ors",):
        raise ValueError(label)
    cut = k + int(label in ("gt", "strict", "ors", "rebateplus"))
    if label in ("and", "strict") and not m:
        return 0
    if label in ("or", "ors") and m:
        return 1
    if label in EXTRA and m:
        cut = k - 1
    return int(a >= cut)


def delivery(evidence):
    stages = {b: "missing" for b in BRANCHES}
    seen = set()
    tree = evidence["tree"]
    root = evidence["root"]
    if tree[root]["parent"] is not None or tree[root]["producer"] is not None:
        raise ValueError("invalid root")
    for run in evidence["runs"]:
        b = run["branch"]
        if b not in stages or b in seen:
            raise ValueError("unexpected branch")
        seen.add(b)
        if run["state"] != "succeeded" or run["disposition"] != "accepted-result":
            stages[b] = "failed"
            continue
        nodes = [n for n, x in tree.items() if x["producer"] == run["id"]]
        stages[b] = "delivered" if nodes else "empty"
        for n in nodes:
            cur = n
            visited = set()
            while cur != root:
                if cur not in nodes or cur in visited or tree[cur]["branch"] != b:
                    raise ValueError("missing, stale or foreign ancestor")
                visited.add(cur)
                cur = tree[cur]["parent"]
    for n, x in tree.items():
        if n != root and not any(
            x["producer"] == r["id"] and stages[r["branch"]] == "delivered"
            for r in evidence["runs"]
        ):
            raise ValueError("unaccounted output")
    return stages


def prepare(doc, evidence, labels, hide=None, parents=False):
    stages = delivery(evidence)
    tree = evidence["tree"]
    if set(labels) != set(tree) - {evidence["root"]}:
        raise ValueError("incomplete transcription")
    if hide is not None and stages[hide] == "delivered":
        stages[hide] = "masked"
    internal = {z["parent"] for z in tree.values()}
    pool = {}
    for key, name in labels.items():
        if not name or (key in internal and not parents):
            continue
        if stages[tree[key]["branch"]] != "delivered":
            continue
        if any(predict(name, doc["k"], (x, m)) != y for x, m, y in doc["examples"]):
            continue
        vector = tuple(predict(name, doc["k"], r) for r in doc["points"])
        pool.setdefault(vector, []).append(key)
    return pool, stages


def select(pool, indices):
    """Select the most even split among the surviving behavioral classes."""

    def value(j):
        total = sum(v[j] for v in pool)
        return total * (len(pool) - total)

    return max(indices, key=value)


def run(doc, prepared, target, strategy, limit=4, exhaust=False):
    if strategy not in ("leaves", "parents", "guard", "restore") or not 1 <= limit <= 4:
        raise ValueError("strategy or limit")
    pool, status = prepared["leaves" if strategy == "leaves" else "parents"]
    missing = any(v in ("masked", "missing", "failed") for v in status.values())
    cost = int(strategy == "restore" and "masked" in status.values())
    if cost:
        pool, status = prepared["recovered"]
    blocked = strategy == "guard" and missing
    remaining = list(pool)
    indices = [doc["points"].index(r) for r in doc["questions"]]
    history = []
    while not blocked and remaining and indices and cost + len(history) < limit:
        if len(remaining) == 1 and history and not exhaust:
            break
        j = select(remaining, indices)
        indices.remove(j)
        y = target[j]
        history.append((j, y))
        remaining = [v for v in remaining if v[j] == y]
    choice = remaining[0] if len(remaining) == 1 and history else None
    return {
        "covered": target in pool,
        "hit": target == choice,
        "wrong": choice is not None and target != choice,
        "omit": choice is None,
        "actions": cost + len(history),
        "recovered": cost,
        "history": history,
        "pool": len(pool),
        "choice": pool.get(choice, []),
    }


def scenarios(doc, evidence, labels, transfer=False):
    targets = {}
    for name in CORE + (EXTRA if transfer else ()):
        if all(predict(name, doc["k"], (a, m)) == y for a, m, y in doc["examples"]):
            targets[name] = tuple(predict(name, doc["k"], z) for z in doc["points"])
    full = prepare(doc, evidence, labels, parents=True)
    for hide in (None, *BRANCHES):
        prepared = {
            "leaves": prepare(doc, evidence, labels, hide),
            "parents": prepare(doc, evidence, labels, hide, True),
            "recovered": full,
        }
        for (rule, target), exhaust in product(targets.items(), (False, True)):
            row = {
                arm: run(doc, prepared, target, arm, exhaust=exhaust)
                for arm in ("leaves", "parents", "guard", "restore")
            }
            yield {
                "doc": doc["id"],
                "hide": hide,
                "rule": rule,
                "exhaust": exhaust,
                "status": prepared["parents"][1],
                **row,
            }
