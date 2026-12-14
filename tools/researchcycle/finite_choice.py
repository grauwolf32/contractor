"""Bayesian finite experiment G22. All values use one integer denominator."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations, product
from math import prod
from typing import NamedTuple

BASE = ("0011", "0100", "0111", "0001", "1101")
SHIFT = ("0011", "0110", "0101", "1001", "0010")
FIELDS = "MYRNQXZ"
UNIT = 10_000 * 2 * 100**7
ROOTS = tuple((m, y, -1, -1, -1, -1, -1) for m, y in product((0, 1), repeat=2))


class Value(NamedTuple):
    hit: int = 0
    error: int = 0
    spent: int = 0


def merge(values, charge=0):
    a = b = 0
    for v in values:
        a += v.hit
        b += v.error
        charge += v.spent
    return Value(a, b, charge)


def see(history, action, bit):
    i = FIELDS.index(action)
    if bit not in (0, 1) or i < 2 or history[i] != -1:
        raise ValueError("invalid or repeated measurement")
    return history[:i] + (bit,) + history[i + 1 :]


def price(history, action):
    return 2 if action in "XZ" and history[5:] == (-1, -1) else 1


def likelihood(actual, bit, rate):
    if actual == -1:
        return 100
    return 100 - rate if actual == bit else rate


@dataclass(frozen=True)
class Channel:
    prior: int
    noise: int
    memory: int
    copied: bool = False
    shifted: bool = False

    def __post_init__(self):
        if not (
            0 < self.prior < 100 and 0 <= self.memory < 50 and 0 <= self.noise < 50
        ):
            raise ValueError("invalid rate")

    def weights(self, history):
        m, y, r, n, q, x, z = history
        if (
            m not in (0, 1)
            or y not in (0, 1)
            or any(t not in (-1, 0, 1) for t in history)
        ):
            raise ValueError("history")
        p = self.prior
        priors = (54 * (100 - p), 36 * (100 - p), 54 * p, 36 * p, 1000)
        matrix = SHIFT if self.shifted else BASE
        result = []
        for h, prior in enumerate(priors):
            # For U the two F reports share a latent fair bit. An independent
            # second source can be wrong even if the original was correct.
            latent = (0, 1) if h == 4 else (int(matrix[0][h]),) * 2
            first = sum(
                likelihood(raw, truth, self.noise)
                * likelihood(m, raw, self.memory)
                * likelihood(
                    n, raw if self.copied else truth, 0 if self.copied else self.noise
                )
                for truth in latent
                for raw in (0, 1)
                if r in (-1, raw)
            )
            other = prod(
                (100 if a < 0 else 50)
                if h == 4
                else likelihood(a, int(column[h]), self.noise)
                for a, column in zip((y, q, x, z), matrix[1:], strict=True)
            )
            result.append(prior * first * other)
        return tuple(result)


class Solver:
    """Observe X or Z to enable the second branch. Opening alone cannot publish."""

    def __init__(self, channel, gain=7, loss=93):
        if gain <= 0 or loss < 0:
            raise ValueError("utility")
        self.gain, self.loss = gain, loss
        self.mass = lru_cache(maxsize=2187)(channel.weights)
        self.solve = lru_cache(maxsize=8192)(self._solve)

    def key(self, v):
        return (self.gain * v.hit - self.loss * v.error, v.hit, -v.spent)

    def terminal(self, state):
        weights = self.mass(state)
        allowed = weights[:2] if state[5:] == (-1, -1) else weights[:4]
        best = max(allowed)
        choice = Value(best, sum(weights) - best)
        if allowed.count(best) != 1 or self.key(choice)[0] <= 0:
            return Value()
        return choice

    def after(self, state, budget, action, locked=False):
        fee = price(state, action)
        if fee > budget or (locked and action in "XZ"):
            raise ValueError("unavailable")
        return merge(
            (
                self.solve(see(state, action, bit), budget - fee, locked)[0]
                for bit in (0, 1)
            ),
            fee * sum(self.mass(state)),
        )

    def options(self, state, budget, locked=False):
        options = {"stop": self.terminal(state)}
        for j, action in enumerate(FIELDS[2:], 2):
            if (
                state[j] != -1
                or (locked and action in "XZ")
                or price(state, action) > budget
            ):
                continue
            options[action] = self.after(state, budget, action, locked)
        return options

    def _solve(self, state, budget, locked=False):
        if budget < 0 or budget > 6:
            raise ValueError("budget")
        options = self.options(state, budget, locked)
        winner = max(options, key=lambda a: self.key(options[a]))
        return options[winner], winner

    def fixed(self, budget):
        scores = {}
        for length in range(6):
            for subset in combinations(FIELDS[2:], length):
                cost = len(subset) + bool(set(subset).intersection("XZ"))
                if cost > budget:
                    continue
                leaves = []
                for root in ROOTS:
                    for bits in product((0, 1), repeat=length):
                        state = root
                        for q, bit in zip(subset, bits, strict=True):
                            state = see(state, q, bit)
                        leaves.append(self.terminal(state))
                scores["".join(subset)] = merge(leaves, cost * UNIT)
        key = max(scores, key=lambda k: self.key(scores[k]))
        return key, scores[key]

    def compare(self, budget):
        if not 2 <= budget <= 6:
            raise ValueError("need a reserved question")
        states = {}
        for r in ROOTS:
            ops = self.options(r, budget)
            ops["O"] = max((ops.pop("X"), ops.pop("Z")), key=self.key)
            best, action = self.solve(r, budget)
            ops["exact"] = best
            ops["locked"] = self.solve(r, budget, True)[0]
            ops["conflict"] = ops["O" if r[0] else "Q"]
            states[str(r[0]) + str(r[1])] = (sum(self.mass(r)), action, ops)
        agg = {k: merge(v[2][k] for v in states.values()) for k in ops}
        fixed, agg["fixed"] = self.fixed(budget)
        return states, agg, fixed
