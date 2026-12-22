"""Seeded X39 project design. Only immutable experiment inputs are built here."""

import functools
import hashlib
import itertools

import numpy as np

from panels import require

DEVELOP = ("paths29", "weigh29", "span29", "score29")
TRANSFER = ("islands39", "parity39", "valley39", "toll39")


def rule(family, v):
    a, b, c, d, e, f = v[:6]
    if family == "paths29":
        return np.where(a == e, b + d + v[8] >= 2, c + f + v[6] + v[7] == 2).astype(
            int
        ), 2
    if family == "weigh29":
        return (np.arange(1, 6) @ v[::2] + 2 * (v[1:8:2] != v[:8:2]).sum(0)) % 7, 7
    if family == "span29":
        return (v[:3].max(0) + v[3:].min(0) + a >= 4).astype(int), 2
    if family == "score29":
        return (abs(a - e) + 2 * np.maximum(b, d) + f * c + d) % 8, 8
    if family == "islands39":
        return (a + (v[1:] > v[:-1]).sum(0) >= 3).astype(int), 2
    if family == "parity39":
        return (
            (a + b + c) % 2 + 2 * ((d + e + f) % 2) + 4 * ((v[6] + v[7] + a * v[8]) % 2)
        ) % 7, 7
    if family == "valley39":
        return ((np.minimum(a + d, b + e) + c > 2) & (f != a)).astype(int), 2
    if family == "toll39":
        return (abs(a - c) + 2 * abs(b - e) + 3 * abs(d - f) + a * f + d) % 8, 8
    raise ValueError(family)


@functools.lru_cache(maxsize=2)
def geometry(base):
    digits = 9 if base == 2 else 6
    x = np.array(list(itertools.product(range(base), repeat=digits)), dtype=int)
    i, j = np.triu_indices(digits, 1)
    pairs = x[:, i] * base + x[:, j] + np.arange(len(i)) * base * base
    return x, pairs


def catalog(family, rng, near):
    base = 2 if family in DEVELOP[:2] + TRANSFER[:2] else 3
    x, _ = geometry(base)
    width = x.shape[1]
    distance = (7 if near else 2) if base == 2 else (4 if near else 1)
    dimensions = 4 if base == 2 else 3
    seen, pairs, sides, shifts = set(), [], [], []
    for _ in range(2200):
        v = x.T[rng.permutation(width)]
        main, m = rule(family, v)

        def clause(size, v=v):
            coords = rng.permutation(width)[:size]
            return (v[coords] == rng.integers(base, size=size)[:, None]).all(0)

        change, exception = clause(distance), clause(dimensions)
        flip, side = int(rng.integers(2)), int(rng.integers(2))
        alternative = np.where(change, (main + 1 + (v[1] + v[3]) % (m - 1)) % m, main)
        public = (main, alternative)[:: 1 - 2 * flip]
        shift = 1 + (2 * v[-1] + v[2]) % (m - 1)
        hidden = np.where(exception, (public[side] + shift) % m, public[side])
        rows = np.array([*public, hidden], dtype="u1")
        keys = {r.tobytes() for r in rows}
        if len(keys) != 3 or keys & seen or np.any(np.ptp(rows, axis=1) == 0):
            continue
        seen.update(keys)
        pairs.append(rows)
        shifts.append(shift)
        sides.append(side)
        if len(pairs) == 16:
            break
    require(len(pairs) == 16, "degenerate catalog")
    table = np.stack(pairs)
    public = table[:, :2].reshape(32, -1)
    root = table[np.arange(16), sides]
    local = table[:, 2]
    packed = np.vstack([public, local])
    # The four exception mechanisms share parents, coverage and direction of change.
    salt = hashlib.sha256(packed.tobytes() + b"X29").digest()
    g = np.random.default_rng(int.from_bytes(salt[:8], "big"))
    affected = len(x) // base**dimensions
    boundary, relation, random = np.zeros((3, 16, len(x)), dtype=bool)
    for k in range(16):
        level = g.choice([3, 4, 5, 6] if base == 2 else [5, 6, 7])
        boundary[
            k, g.choice(np.flatnonzero(x.sum(1) == level), affected, replace=False)
        ] = True
        axes = g.permutation(width)[: 2 * dimensions]
        target = g.integers(base, size=dimensions)
        relation[k] = ((x[:, axes[::2]] - x[:, axes[1::2]]) % base == target).all(1)
        random[k, g.choice(len(x), affected, replace=False)] = True
    variants = []
    for mask in (local != root, boundary, relation, random):
        extra = np.where(mask, (root + shifts) % m, root).astype("u1")
        full = np.vstack([public, extra])
        require(
            len({row.tobytes() for row in full}) == 48
            and np.all(np.ptp(full, axis=1) > 0)
            and np.all(mask.sum(1) == affected),
            "invalid variant",
        )
        variants.append(full)
    return np.stack(variants), base, m


def inputs(base, seed, first, held):
    x, pairs = geometry(base)
    rng = np.random.default_rng(seed + 78000000)
    free = np.ones((128, len(x)), dtype=bool)
    idx = np.arange(128)
    free[idx[:, None], first] = False
    free[idx[:, None], held] = False
    menu = np.stack([rng.permutation(np.flatnonzero(row))[:128] for row in free])
    seen = np.zeros((128, int(pairs.max()) + 1), bool)
    seen[idx[:, None, None], pairs[first]] = True
    options = pairs[menu]
    active = np.ones((128, 128), bool)
    order = []
    for _ in range(16):
        remaining = (~seen[idx[:, None, None], options]).sum(2)
        remaining[~active] = -1
        chosen = remaining.argmax(1)
        active[idx, chosen] = False
        seen[idx[:, None], options[idx, chosen]] = True
        order.append(menu[idx, chosen])
    cover = np.stack(order, 1)
    extra = np.stack([row[~np.isin(row, used)][:8] for row, used in zip(menu, cover)])
    prefix = np.concatenate((first[:, :, None], cover.reshape(128, 8, 2)), 2)
    return np.column_stack((prefix.reshape(128, 24), extra))


def project(family, seed):
    rng = np.random.default_rng(seed)
    serial = seed % 10000
    worlds, base, m = catalog(family, rng, serial // 9 % 2 == 0)
    size = worlds.shape[2]
    order = np.stack([rng.permutation(size)[:16] for _ in range(128)])
    first, held = np.sort(order[:, :8], 1), order[:, 8:]
    # Advance through the original assignments for the historical M/S controls.
    # Those menus are not used in the X39 model.
    rng.permutation(64)
    rng.integers(0, size - 16, (128, 16, 4, 2))
    rng.random((2, 128, 16))
    rng.integers(0, 2**61, size=128, dtype="u8")
    rng.random((128, 16))
    labels = np.column_stack(
        (
            rng.permutation(np.tile(np.arange(32), 3)).reshape(16, 6),
            32 + rng.permutation(16),
            np.full(16, 48),
        )
    )
    labels = np.take_along_axis(labels, rng.random((16, 8)).argsort(1), axis=1).reshape(
        -1
    )
    constants = rng.integers(0, m, 128)
    edit = np.random.default_rng(seed + 7130000)
    if serial % 3 == 0:
        labels[
            edit.choice(
                np.flatnonzero((labels >= 32) & (labels < 48)), 8, replace=False
            )
        ] = 48
    elif serial % 3 == 2:
        labels[edit.choice(np.flatnonzero(labels == 48), 8, replace=False)] = (
            32 + edit.choice(16, 8, replace=False)
        )
    clean = worlds[:, np.minimum(labels, 47)].copy()
    clean[:, labels == 48] = constants[labels == 48, None]
    priority = np.random.default_rng(seed + 39030000).permutation(128).argsort()
    return (
        worlds[0, :32],
        clean,
        labels,
        priority,
        inputs(base, seed, first, held),
        held,
        m,
    )
