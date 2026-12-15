"""Generate G39 panels. Only forecasts, current answers and declared lineage go to policies."""

from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations

import numpy as np

PANELS = {
    # original inputs, alphabet, rules, partial scope
    "C1": (5, 2, 4, False),
    "C2": (6, 3, 4, True),
    "T1": (7, 2, 4, False),
    "T2": (8, 2, 5, True),
    "T3": (7, 3, 5, False),
    "T4": (9, 3, 4, True),
}
CAL = ("C1", "C2")
TEST = ("T1", "T2", "T3", "T4")
POOLS = 48
EXTRA = 4


def check(ok, label):
    if not ok:
        raise ValueError(label)


def stream(name, purpose):
    return np.random.Generator(
        np.random.PCG64([391215, int(name[1]), int(name.startswith("T")), purpose])
    )


def fingerprint(*arrays):
    h = sha256()
    for x in arrays:
        h.update(str((x.shape, x.dtype.str)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def signature(x, n, k):
    # Invariant under rule and check permutations and per-check relabeling.
    # Equality need not imply isomorphism. Different keys prove disjointness.
    def profile(rows):
        return tuple(
            sorted(
                int(np.sum(rows[:, i] != rows[:, j])) for i, j in combinations(range(x.shape[1]), 2)
            )
        )

    return (n, k, x.shape[1], profile(x[:n]), profile(x[n:]))


def pools(name):
    n, k, m, partial = PANELS[name]
    rng = stream(name, 0)
    full = []
    for group in range(1, 4):
        for _ in range(POOLS // 3):
            for _attempt in range(5000):
                x = rng.integers(k, size=(n + EXTRA, m), dtype=np.int16)
                if group < 3:
                    x[:n, 1] = x[:n, 0]
                    j = rng.choice(n, group, replace=False)
                    x[j, 1] = (x[j, 0] + rng.integers(1, k, group)) % k
                if min(signature(x, n, k)[3]) >= group:
                    full.append(x[:, rng.permutation(m)])
                    break
            else:
                raise RuntimeError("no separated pool")
    full = np.stack(full)
    public = full.copy()
    if partial:
        mask = rng.random(public.shape)
        public[mask < 0.15] = -1  # unknown
        public[mask < 0.05] = -2  # outside
    return full, public


@dataclass(frozen=True)
class World:
    forecasts: np.ndarray
    observed: np.ndarray
    lineage: np.ndarray  # -1 unknown, 0 distinct, 1 same
    k: int
    # The following fields are private to the simulator.
    truth: np.ndarray
    copied: np.ndarray
    answers: np.ndarray
    pool: np.ndarray


def draw(name, p=10, c=50, r=50, b=50):
    n, k, m, _ = PANELS[name]
    full, public = pools(name)
    rng = stream(name, 1)
    pool, parent, _, mode = np.indices((POOLS, m, 8, 4)).reshape(4, -1)
    missing = mode == 3
    truth = np.where(missing, -1, parent)
    rule = full[pool, :, parent].copy()
    # Enumerate admissible one-point exceptions; exclude collisions with the pool.
    # Use one random index per episode independent of the noise and visibility tapes.
    u = rng.random(len(pool))
    for i in np.flatnonzero(missing):
        row = rule[i]
        base = full[pool[i], :n].T
        candidates = []
        for j in range(n):
            for val in range(k):
                if val == row[j]:
                    continue
                alt = row[:n].copy()
                alt[j] = val
                if not (base == alt).all(axis=1).any():
                    candidates.append((j, val))
        j, val = candidates[int(u[i] * len(candidates))]
        row[j] = val
    different = (rng.integers(100, size=(len(pool), EXTRA)) < b) & missing[:, None]
    rule[:, n:] = (rule[:, n:] + different * rng.integers(1, k, size=different.shape)) % k

    def noisy(x):
        return (x + (rng.integers(100, size=x.shape) < p) * rng.integers(1, k, size=x.shape)) % k

    observed = noisy(rule[:, :n])
    fresh = noisy(rule)
    copied = rng.integers(100, size=len(pool)) < c
    revealed = rng.integers(100, size=len(pool)) < r
    fresh[copied, :n] = observed[copied]
    return World(
        public[pool], observed, np.where(revealed, copied, -1), k, truth, copied, fresh, pool
    )
