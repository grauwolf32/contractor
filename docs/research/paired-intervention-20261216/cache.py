"""Reconcile per-call provider cache read counters with the demo cost API."""

from collections import Counter, defaultdict

from cases import check
from check import load


def audit():
    series = load("cache")
    groups = defaultdict(list)
    used = set()
    for name, prefix in [("G43", "../long-reading-20261216/"), ("G44", "")]:
        runs = load(prefix + "results")["runs"]
        for z, r in runs.items():
            if not z.startswith("d"):
                continue
            all_calls = []
            for stage in r["stages"]:
                key = name + "-" + z + "-" + stage["stage"]
                used.add(key)
                calls = series[key]
                check(
                    sum(t for t, _ in calls) == stage["inputTokens"]
                    and len(calls) == stage["calls"],
                    key,
                )
                check(all(0 <= c <= t for t, c in calls), key)
                all_calls.extend(calls)
                if name == "G43" and stage["stage"] in ("left", "right"):
                    groups["fork first"].append(calls[0])
                    groups[stage["stage"] + " first"].append(calls[0])
                    groups["fork second"].append(calls[1])
                    groups["fork all"].extend(calls)
                if name == "G44" and stage["stage"] == "verify":
                    groups["verify first"].append(calls[0])
                    seen = 0
                    for e in stage["events"]:
                        seen += int(e["event"] == "model")
                        if e.get("kind") == "source":
                            break
                    check(seen == 1 and e.get("kind") == "source", key + " read source")
                    groups["verify with source"].append(calls[seen])
                    groups["verify all"].extend(calls)
            snapshot = r["cache"]
            for field, value in [
                ("calls", len(all_calls)),
                ("hits", sum(c > 0 for _, c in all_calls)),
                ("inputTokens", sum(t for t, _ in all_calls)),
                ("cachedInputTokens", sum(c for _, c in all_calls)),
            ]:
                check(
                    snapshot["coverage"] == "complete"
                    and int(snapshot[field]) == value,
                    z + " " + field,
                )
    check(used == set(series), "trace coverage")
    for group, rows in groups.items():
        total, cached = map(sum, zip(*rows, strict=True))
        print(
            group,
            sum(c > 0 for _, c in rows),
            len(rows),
            cached,
            total,
            round(100 * cached / total, 2),
        )
    print("first fork call histogram", Counter(c for _, c in groups["fork first"]))


if __name__ == "__main__":
    audit()
