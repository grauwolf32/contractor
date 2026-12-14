"""Bounded question choice for a finite set of four-bit policy predictions."""

from hierarchy import project


def state(pool):
    if not pool:
        return "empty"
    if len(pool) == 1:
        return "single"
    return "tie"


def decide(pool, seen, menu, left, *, expanded):
    """Choose from known labels and frozen predictions only, without an oracle."""
    if not 0 <= left <= 4 or len(menu) > 6 or len(pool) > 9:
        raise ValueError("outside the G26 experiment")
    if len(menu) != len(set(menu)) or set(seen).intersection(menu):
        raise ValueError("question already asked")
    if any(not 0 <= j < 16 for j in (*seen, *menu)):
        raise ValueError("unknown input")
    if not left or not menu or not pool:
        return None, "stop"
    if any(len(v) != 16 or set(v) - set("01") for v in pool):
        raise ValueError("invalid predictions")

    def split(j):
        n = sum(v[j] == "1" for v in pool)
        return n * (len(pool) - n)

    q = max(menu, key=split)
    if split(q):
        return q, "split"
    if not expanded:
        return menu[0], "ordered"

    def distance(j):
        return min(
            ((j ^ k).bit_count() for k, y in seen.items() if y == int(pool[0][j])),
            default=5,
        )

    return max(menu, key=distance), "challenge"


def assess(vectors, facts, menu, observe, *, expanded, record=None):
    """Record the selected question before revealing its answer."""
    if len(menu) != 6 or len(facts) != 8 or len(set(menu) | set(facts)) != 14:
        raise ValueError("expected eight facts and six other legal questions")
    seen = dict(facts)
    free = list(menu if expanded else menu[:4])
    initial = project(vectors, list(seen.items()))["pool"]
    pool = initial.copy()
    steps = []
    for remaining in (4, 3, 2, 1):
        q, reason = decide(pool, seen, free, remaining, expanded=expanded)
        if q is None:
            break
        decision = {
            "before": list(pool),
            "q": q,
            "reason": reason,
            "available": list(free),
            "forecast": [int(v[q]) for v in pool],
        }
        if record:
            record(len(steps), decision)
        y = observe(q)
        if type(y) is not int or y not in (0, 1):
            raise ValueError("invalid observation")
        seen[q] = y
        free.remove(q)
        pool = [v for v in pool if int(v[q]) == y]
        steps.append(dict(decision, observed=y))
    return {
        "pool": initial,
        "steps": steps,
        "remaining": pool,
        "winner": pool[0] if len(pool) == 1 else None,
    }
