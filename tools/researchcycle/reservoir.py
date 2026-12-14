"""Bounded Boolean version spaces for the neutral G28 experiment."""

from functools import lru_cache


@lru_cache(maxsize=4)
def layers(n, limit):
    if n not in (4, 5) or not 1 <= limit <= 5:
        raise ValueError("outside the synthetic grammar")
    mask = (1 << (1 << n)) - 1
    atoms = set()
    for b in range(n):
        column = sum(((j >> b) & 1) << j for j in range(1 << n))
        atoms.update((column, mask ^ column))
    depth = [frozenset(), frozenset(atoms)]
    seen = atoms | {0, mask}
    for size in range(2, limit + 1):
        values = set()
        for a in range(1, size // 2 + 1):
            for x in depth[a]:
                for y in depth[size - a]:
                    values.update((x & y, x | y, x ^ y))
        values.difference_update(seen)
        seen.update(values)
        depth.append(frozenset(values))
    return tuple(depth)


def shortlist(kind, alive, anchor, near):
    if kind == "all":
        return alive
    old = [anchor] if anchor in alive else []
    rest = [v for v in alive if v != anchor]
    if kind in ("simple", "refill"):
        return old + rest[:3]
    if kind == "local":
        return old + [v for v in near if v in rest][:3]
    if kind == "mix":
        if not rest:
            return old
        best = next(v for v in near if v in rest)
        return old + [best] + [v for v in rest if v != best][:2]
    raise ValueError(kind)


def winner(pool, cost, strict=False):
    if not pool:
        return None
    if strict:
        return pool[0] if len(pool) == 1 else None
    best = min(cost[v] for v in pool)
    top = [v for v in pool if cost[v] == best]
    return top[0] if len(top) == 1 else None


def play(ordered, anchor, cost, menu, budget, observe, *, kind, query, record=None):
    """Only the observer sees the label before a selection has been recorded."""
    if len(set(menu)) != len(menu) or not 1 <= budget <= len(menu) <= 12:
        raise ValueError("invalid menu")
    if query not in ("fixed", "split", "weighted"):
        raise ValueError(query)
    near = (
        sorted(ordered, key=lambda x: (x ^ anchor).bit_count())
        if kind in ("mix", "local")
        else []
    )
    reserve = list(ordered)
    pool = shortlist(kind, reserve, anchor, near)
    initial = tuple(pool)
    free = list(menu)
    questions = []
    effort = 0
    for _ in range(budget):
        if query == "fixed" or len(pool) < 2:
            q = free[0]
        else:
            weights = [4 ** (4 - cost[v]) if query == "weighted" else 1 for v in pool]
            mass = sum(weights)

            def score(k, weights=weights, pool=pool, mass=mass):
                ones = sum(
                    w for w, v in zip(weights, pool, strict=True) if v & (1 << k)
                )
                return ones * (mass - ones)

            effort += len(free) * len(pool)
            q = max(free, key=score)
        if record:
            record(q, tuple(pool))
        y = observe(q)
        if type(y) is not int or y not in (0, 1):
            raise ValueError("invalid label")
        questions.append(q)
        free.remove(q)
        if kind == "refill":
            reserve = [x for x in reserve if (x >> q) & 1 == y]
            pool = shortlist(kind, reserve, anchor, near)
        else:
            pool = [x for x in pool if (x >> q) & 1 == y]
    return initial, tuple(pool), tuple(questions), effort
