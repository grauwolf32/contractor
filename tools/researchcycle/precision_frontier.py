"""Upper frontier with randomized policies and a common precision constraint."""

from fractions import Fraction

from finite_choice import ROOTS, UNIT, Solver, Value, merge


def slack(v):
    return 7 * v.hit - 93 * v.error


def mix(risky, safe, weight):
    return Value(
        *(weight * a + (1 - weight) * b for a, b in zip(risky, safe, strict=True))
    )


def frontier(channels, budget):
    """Known regime, equally weighted. Maximize hit probability when slack >= 0."""
    if not channels or not 2 <= budget <= 4:
        raise ValueError("invalid experiment")
    path = []

    def support(gain, loss):
        values = []
        for channel in channels:
            s = Solver(channel, gain, loss)
            values.extend(s.solve(root, budget)[0] for root in ROOTS)
            s.solve.cache_clear()
        best = merge(values)
        path.append((gain, loss, best))
        return best

    risky = support(1, 0)
    if slack(risky) > 0:
        return risky, risky, path
    safe = support(7, 93)
    if slack(safe) <= 0:
        # Favor hits within the zero-slack face with a bounded integer perturbation.
        scale = len(channels) * UNIT + 1
        face = support(7 * scale + 1, 93 * scale)
        if slack(face) != 0:
            raise ArithmeticError("invalid feasibility certificate")
        return face, None, path
    for _ in range(128):
        gain = risky.error - safe.error
        loss = risky.hit - safe.hit
        best = support(gain, loss)
        excess = gain * (best.hit - safe.hit) - loss * (best.error - safe.error)
        if excess < 0 or 93 * gain <= 7 * loss:
            raise ArithmeticError("invalid supporting line")
        if not excess:
            weight = Fraction(slack(safe), slack(safe) - slack(risky))
            upper = mix(risky, safe, weight)
            strict = mix(risky, safe, weight * Fraction(999, 1000))
            if slack(upper) or slack(strict) <= 0:
                raise ArithmeticError("precision certificate")
            return upper, strict, path
        if slack(best) > 0:
            safe = best
        else:
            risky = best
    raise ArithmeticError("unresolved frontier")
