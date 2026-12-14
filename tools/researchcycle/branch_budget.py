"""G20. A bounded two-branch decision on visible forecasts and common answers."""

from dataclasses import dataclass
from math import isclose, prod
from random import Random


@dataclass(frozen=True)
class Record:
    origin: int
    vector: tuple[int, ...]


@dataclass(frozen=True)
class Project:
    advice: float
    noise: float
    rows: tuple[Record, ...]
    readings: tuple[int, ...]
    target: int
    shuffled: tuple[int, ...]


def project(number, panel, advice, noise):
    """The driver owns hidden target, future outcomes, and unrevealed rules."""
    if panel not in ("fit", "main", "transfer", "copies"):
        raise ValueError("panel")
    mode = "transfer" if panel == "copies" else panel
    seed = f"g20.{mode}.{number}.{advice}.{noise}"
    rng = Random(seed)
    top = 0 if rng.random() < advice else 4
    second = 0 if rng.random() < 0.75 else 2
    target = top + second + rng.randrange(2) if rng.random() >= 0.1 else -1
    group = (0, *sorted(rng.sample(range(1, 8), 3)))
    bits = tuple(tuple((c >> n) & 1 for c in range(8)) for n in (2, 1, 0))
    menus = list(bits)
    if mode == "transfer":
        # Thresholded interactions and exceptions, not XOR questions.
        for _ in range(9):
            chosen = rng.sample(range(8), rng.choice([2, 3, 5, 6]))
            menus.append(tuple(int(j in chosen) for j in range(8)))
    else:
        for mask in rng.sample(range(1, 8), 7) + rng.sample(range(1, 8), 2):
            menus.append(tuple((c & mask).bit_count() % 2 for c in range(8)))
    rows = [Record(j, item) for j, item in enumerate(menus)]
    external = tuple(rng.randrange(2) for _ in rows)
    while any(external[:10] == tuple(v[j] for v in menus[:10]) for j in range(8)):
        external = tuple(rng.randrange(2) for _ in rows)
    readings = [
        int((a.vector[target] if target >= 0 else external[j]) ^ (rng.random() < noise))
        for j, a in enumerate(rows)
    ]
    if panel == "copies":
        rows[-2:] = rows[:2]
        readings[-2:] = readings[:2]
    return Project(advice, noise, tuple(rows), tuple(readings), target, group)


def branches(shuffled):
    return {"family": (0, 1, 2, 3), "mixed": (0, 1, 4, 5), "random": shuffled}


def priors(p):
    if not 0 < p < 1:
        raise ValueError("advice")
    return tuple(
        0.9 * (p if i < 4 else 1 - p) * (0.25 if i & 2 else 0.75) / 2 for i in range(8)
    )


def initial(ids, p, noise, observed):
    if len(observed) != 2 or not 0 < noise < 0.5 or len(set(ids)) != len(ids):
        raise ValueError("invalid initial evidence")
    w = [
        a
        * prod(
            (1 - noise if (i >> (2 - k)) & 1 == y else noise)
            for k, y in enumerate(observed)
        )
        for i, a in enumerate(priors(p))
    ]
    return [w[i] for i in ids], sum(a for i, a in enumerate(w) if i not in ids), 0.025


def split(rows, seen, weights):
    """Use only the revealed columns. A copied origin cannot vote twice."""
    total = sum(weights)

    def gain(j):
        mass = sum(a for a, bit in zip(weights, rows[j].vector, strict=True) if bit)
        return mass * (total - mass)

    options = [j for j, r in enumerate(rows) if r.origin not in seen]
    if not options:
        return None
    values = [gain(j) for j in options]
    best = max(values)
    return next(j for j, v in zip(options, values, strict=True) if isclose(v, best))


def forecast(ids, weights, residual, outside):
    peak = max(weights)
    leaders = [i for i, w in zip(ids, weights, strict=True) if isclose(w, peak)]
    return (
        leaders[0] if len(leaders) == 1 else None,
        peak / (sum(weights) + residual + outside),
    )


def play(world, ids, limit):
    """Environment discloses two common responses, then only paid answers."""
    if limit < 2:
        raise ValueError("two initial observations required")
    rows = [Record(x.origin, tuple(x.vector[j] for j in ids)) for x in world.rows]
    history = [(j, world.readings[j]) for j in (0, 1)]
    weights, closed, outside = initial(
        ids, world.advice, world.noise, world.readings[:2]
    )
    seen = {0, 1}
    result = {}
    while True:
        result[len(history)] = (
            *forecast(ids, weights, closed, outside),
            tuple(history),
        )
        if len(history) == limit:
            break
        j = split(rows, seen, weights)
        if j is None:
            break
        y = world.readings[j]
        seen.add(rows[j].origin)
        history.append((j, y))
        closed *= 0.5
        outside *= 0.5
        weights = [
            w * (1 - world.noise if z == y else world.noise)
            for w, z in zip(weights, rows[j].vector, strict=True)
        ]
    return result


def conflict(ids, answers):
    return 2 * answers[0] + answers[1] not in {i >> 1 for i in ids}


def evaluate(move, target, cutoff):
    choice, confidence, _ = move
    if choice is None or confidence + 1e-12 < cutoff:
        return 0
    return 1 if choice == target else -1
