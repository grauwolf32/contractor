"""G23. Equal information at the leaves, with and without early pruning."""

from math import prod
from typing import NamedTuple

COLUMNS = (3, 5, 6, 9, 10, 12)
RULES = range(64)


def encode(rule):
    parity = 0
    for bit, column in enumerate(COLUMNS):
        if rule & (32 >> bit):
            parity ^= column
    return (rule << 4) | parity


BOOK = tuple(map(encode, RULES))
INDEX = {
    word ^ delta: rule
    for rule, word in enumerate(BOOK)
    for delta in (0, *(1 << i for i in range(10)))
}


def distribution(noise, mode):
    """Integer likelihoods by error vector. Match each marginal in the two stress tests."""
    if noise not in (0, 2, 6, 10, 18) or mode not in ("base", "shared", "separate"):
        raise ValueError("channel")
    shift = BOOK[32]

    def weight(x):
        return noise ** x.bit_count() * (100 - noise) ** (10 - x.bit_count())

    out = []
    for x in range(1024):
        if mode == "base":
            out.append(weight(x))
        elif mode == "shared":
            out.append(9 * weight(x) + weight(x ^ shift))
        else:
            rates = (
                100 + 8 * noise if shift & (1 << j) else 10 * noise for j in range(10)
            )
            out.append(
                prod(p if x & (1 << j) else 1000 - p for j, p in enumerate(rates))
            )
    return tuple(out)


class Result(NamedTuple):
    raw: int | None
    guarded: int | None
    recovered: int | None
    trigger: bool
    comparisons: int
    survivors: tuple[int, ...]


def mask(level, depth, reverse):
    count = 4 * level // depth
    return 1008 | (((1 << count) - 1) << (4 - count if reverse else 0))


def narrow(response, live, level, depth, width, reverse):
    known = mask(level, depth, reverse)
    suffix = 6 - 6 * level // depth
    best = {}
    for rule in live:
        key = rule >> suffix
        dist = ((BOOK[rule] ^ response) & known).bit_count()
        best[key] = min(best.get(key, 11), dist)
    saved = set(sorted(best, key=lambda key: (best[key], key))[:width])
    return tuple(r for r in live if r >> suffix in saved)


def choose(response, depth, width, reverse=False):
    if not 0 <= response < 1024 or depth not in (1, 2, 3, 6) or width not in (1, 4, 64):
        raise ValueError("experiment")
    live = tuple(RULES)
    work = 0
    for level in range(1, depth):
        work += len(live)
        live = narrow(response, live, level, depth, width, reverse)
    scores = [(BOOK[rule] ^ response).bit_count() for rule in live]
    rank = min(scores)
    raw = live[scores.index(rank)] if scores.count(rank) == 1 else None
    guarded = raw if rank <= 1 else None
    recovered = INDEX.get(response) if guarded is None else guarded
    return Result(raw, guarded, recovered, guarded is None, work + len(live), live)
