"""G24. Conditional evidence mass over distinct predictions at a branch."""

from functools import lru_cache

from depth_choice import BOOK, RULES, distribution, mask, narrow


def relation(rule):
    return (rule >> 5) ^ (rule & 1)


@lru_cache(maxsize=32)
def marginal(mode, visible):
    weights = [0] * 1024
    for errors, mass in enumerate(distribution(6, mode)):
        weights[errors & visible] += mass
    return tuple(weights)


def rank(signal, live, level, reverse, mode, soft=None):
    """The likelihood is joint over sources, marginalized over all unseen answers."""
    visible = mask(level, 6, reverse)
    likelihood = marginal(mode, visible)
    scores = {}
    for rule in set(live):
        prefix = rule >> (6 - level)
        weight = likelihood[(signal ^ BOOK[rule]) & visible]
        if soft is not None and soft == relation(rule):
            weight *= 9
        scores[prefix] = scores.get(prefix, 0) + weight
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


def select(signal, live, level, reverse, width, mode, soft=None):
    scores = rank(signal, live, level, reverse, mode, soft)
    total = sum(x for _, x in scores)
    kept = set()
    mass = 0
    for key, score in scores:
        kept.add(key)
        mass += score
        if len(kept) == (width or 4) or (not width and 100 * mass >= 95 * total):
            break
    return tuple(rule for rule in live if rule >> (6 - level) in kept)


def search(signal, reverse, width, mode, fact=None, soft=None, restore=False):
    if (
        mode not in ("fit", "base", "shared", "separate")
        or width not in (0, 1, 4)
        or not 0 <= signal < 1024
        or fact not in (0, 1, None)
        or soft not in (0, 1, None)
        or (fact is not None and soft is not None)
        or (mode == "fit" and (not width or soft is not None))
    ):
        raise ValueError("experiment")
    available = tuple(r for r in RULES if fact is None or relation(r) == fact)
    live = available
    work = active = returned = 0
    for level in range(1, 6):
        group = available if restore else live
        work += len(group)
        if mode == "fit":
            selected = narrow(signal, group, level, 6, width, reverse)
        else:
            selected = select(signal, group, level, reverse, width, mode, soft)
        returned += int(not set(selected).issubset(live))
        active += len({r >> (6 - level) for r in selected})
        live = selected
    errors = [(BOOK[r] ^ signal).bit_count() for r in live]
    best = min(errors)
    answer = live[errors.index(best)] if errors.count(best) == 1 else None
    return answer, live, work + len(live), active, returned
