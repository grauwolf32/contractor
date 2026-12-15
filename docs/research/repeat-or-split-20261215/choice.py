"""G39. No hidden outcomes, solution keys or flags for undeclared copies."""

from itertools import combinations

import numpy as np

STOP = -2
COPY = -1


def votes(x, y):
    correct = (x == y[:, :, None]).sum(axis=1)
    wrong = (x >= 0).sum(axis=1) - correct
    return correct, wrong


def choose(x, y, origin, rng):
    n = y.shape[1]
    m = x.shape[2]
    ix = np.arange(len(y))
    yes, no = votes(x[:, :n], y)
    scores = yes - no
    lead = scores.argmax(axis=1)
    rivals = scores.copy()
    rivals[ix, lead] = -n - 1
    second = rivals.max(axis=1)
    near = rivals == second[:, None]
    active = (no[ix, lead] > 0) | (scores[ix, lead] - second <= 2)

    # Unknown and outside are neither agreements nor differences.
    best = x[ix, :, lead]
    against = (best[:, :, None] != x) & (best[:, :, None] >= 0) & (x >= 0)
    local = np.where(np.arange(m) == lead[:, None], n + 1, against[:, :n].sum(axis=1)).min(axis=1)
    global_min = np.full(len(y), n + 1)
    pairs = np.zeros_like(best, dtype=int)
    for i, j in combinations(range(m), 2):
        a, b = x[:, :, i], x[:, :, j]
        split = (a != b) & (a >= 0) & (b >= 0)
        pairs += split
        global_min = np.minimum(global_min, split[:, :n].sum(axis=1))
    rank = (against & near[:, None, :]).sum(axis=2) * (m * m) + pairs
    conflict = (best[:, :n] >= 0) & (best[:, :n] != y)
    old = (rank[:, :n] + conflict * m**3).argmax(axis=1)
    new = n + rank[:, n:].argmax(axis=1)
    trusted = (local >= 3) & (origin == 0)
    matched = trusted.copy()
    matched[active] = rng.permutation(matched[active])
    choices = {
        "stop": np.full(len(y), STOP),
        "copy": np.full(len(y), COPY),
        "repeat": old,
        "new": new,
        "random": rng.integers(x.shape[1], size=len(y)),
    }
    for name, use_old in {
        "global": global_min >= 3,
        "local": local >= 3,
        "trusted": trusted,
        "source": origin == 0,
        "shuffle": matched,
    }.items():
        choices[name] = np.where(use_old, old, new)
    return {key: np.where(active, act, STOP) for key, act in choices.items()}, {
        "local": local,
        "global": global_min,
        "active": active,
        "tie": scores[ix, lead] == second,
        "split": (against[ix, new] & near).any(axis=1),
    }


def winners(score, qualify):
    top = score.max(axis=1, keepdims=True)
    unique = np.isclose(score, top, atol=1e-14, rtol=1e-12).sum(axis=1) == 1
    return np.where(unique & qualify, score.argmax(axis=1), -1)


def evaluate(x, y, k, question, answer):
    """An observation index and answer suffice. A negative index means no new evidence."""
    n = y.shape[1]
    ix = np.arange(len(y))
    old = x[:, :n]
    yes, no = votes(old, y)
    appended = x[ix, question.clip(min=0)]
    known = (appended >= 0) & (question[:, None] >= 0)
    matches = appended == answer[:, None]
    pos = yes + (known & matches)
    neg = no + (known & ~matches)
    top = (pos - neg).argmax(axis=1)
    simple = winners(pos - neg, (pos[ix, top] > 0) & (neg[ix, top] <= 1))

    # Symmetric channel with fixed assumed error 0.1. Unknown true output has a
    # uniform prior. Under omission exactly one initial prediction is changed.
    hit, miss = 0.9, 0.1 / (k - 1)
    p = np.where(old < 0, 1 / k, np.where(old == y[:, :, None], hit, miss))
    like = p.prod(axis=1)
    ratio = (1 - p) / ((k - 1) * p)
    outside = like * ratio.mean(axis=1)
    likelihood = np.where(known, np.where(matches, hit, miss), 1 / k)
    same = (question >= 0) & (question < n)
    original = question.clip(0, n - 1)
    # Sum over the latent outcome once for two readings of the same input.
    # marginal is sum_j P(y1 | j) P(y2 | j) over the k possible outcomes j.
    marginal = np.where(
        y[ix, original] == answer, hit**2 + (k - 1) * miss**2, 2 * hit * miss + (k - 2) * miss**2
    )[:, None]
    likelihood = np.where(same[:, None] & ~known, marginal, likelihood)
    joint = p[ix, original] * likelihood
    adjusted = (marginal - joint) / ((k - 1) * joint)
    updated = like * likelihood
    ratio_sum = ratio.sum(axis=1) - ratio[ix, original] + adjusted
    absent = np.where(same[:, None], updated * ratio_sum / n, outside / k)
    present = np.where(question[:, None] < 0, like, updated)
    absent = np.where(question[:, None] < 0, outside, absent)
    posterior = present / (present + absent / 3).sum(axis=1, keepdims=True)
    return winners(posterior, np.ones(len(y), dtype=bool)), posterior.max(axis=1), simple
