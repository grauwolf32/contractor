"""Visible feedback and paired accounting for bounded business rule revision."""

from business import parse_rules


def packet(formulas, history, replies, *, marked):
    """Render only known inputs, their replies and predictions of the old rules."""
    if type(marked) is not bool or len(history) != 6 or len(replies) != 4:
        raise ValueError("presentation size")
    inputs = set()
    for j, y in [*history, *replies]:
        if (
            type(j) is not int
            or not 0 <= j < 32
            or j in inputs
            or type(y) is not int
            or y not in (0, 1)
        ):
            raise ValueError("expected unique observations")
        inputs.add(j)
    if len(formulas) != 2 or not all(
        type(f) is str and 0 < len(f) <= 1024 and "\n" not in f for f in formulas
    ):
        raise ValueError("expected two prior formulas")
    first, second = formulas
    text = (
        f'MODE = "pair"\ndef solve(A,B,C,D,E): return {first}\n'
        f"def alternative(A,B,C,D,E): return {second}\n"
    )
    rules = parse_rules(text.encode())["rules"]
    lines = ["New verified observations in ABCDE order. 1 = yes, 0 = no."]
    for j, y in replies:
        line = f"{j:05b} -> {y}"
        if marked:
            for i, rule in enumerate(rules, 1):
                pred = rule["bits"][j]
                status = "match" if int(pred) == y else "MISMATCH"
                line += f" | old {i} predicts {pred} ({status})"
        lines.append(line)
    return "\n".join(lines) + "\n"


def disputed(vectors, observations):
    """Eligibility uses no scoring label or withheld response."""
    if len(vectors) != 2 or len(observations) != 10:
        raise ValueError("state")
    if any(len(x) != 32 or not set(x) <= set("01") for x in vectors):
        raise ValueError("rule vector")
    if len({i for i, _ in observations}) != 10 or any(
        type(i) is not int or not 0 <= i < 32 or type(y) is not int or y not in (0, 1)
        for i, y in observations
    ):
        raise ValueError("observations")
    return all(any(int(bits[i]) != y for i, y in observations) for bits in vectors)


def transition(before, after):
    """Distinguish a missing publication from a loss within a delivered pool."""
    if after is None:
        return "missing"
    if before:
        return "retained" if after else "lost"
    return "recovered" if after else "unresolved"
