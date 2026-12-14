"""Neutral five-variable rule induction with explicit feedback boundaries."""

import ast


def predictions(rule):
    if (
        type(rule) is not str
        or not 1 <= len(rule) <= 160
        or not rule.isascii()
        or "#" in rule
    ):
        raise ValueError("rule length or type")
    root = ast.parse(rule.strip(), mode="eval")
    if len(list(ast.walk(root))) > 80:
        raise ValueError("expression size")

    def bits(node):
        if isinstance(node, ast.Name) and node.id in tuple("abcde"):
            return sum(
                ((j >> (4 - "abcde".index(node.id))) & 1) << j for j in range(32)
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return 0xFFFFFFFF ^ bits(node.operand)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            result = bits(node.values[0])
            for item in node.values[1:]:
                v = bits(item)
                result = result & v if isinstance(node.op, ast.And) else result | v
            return result
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
        ):
            v = bits(node.left) ^ bits(node.comparators[0])
            return 0xFFFFFFFF ^ v if isinstance(node.ops[0], ast.Eq) else v
        raise ValueError("unsupported operation")

    return f"{bits(root.body):032b}"[::-1]


def pool(rules):
    if len(rules) > 12:
        raise ValueError("maximum six generations")
    out = {}
    for rule in rules:
        try:
            v = predictions(rule)
        except (ValueError, SyntaxError, RecursionError):
            continue
        out.setdefault(v, rule)
    return out


def feedback(rules, facts):
    items = pool(rules)
    if not items:
        return None

    def misses(v):
        return [k for k, y in facts.items() if v[k] != y]

    best = min(items, key=lambda v: len(misses(v)))
    return {
        "seed": items[best],
        "misses": [f"{k:05b}={facts[k]}" for k in misses(best)],
    }


def propose(rules, facts, questions):
    if len(set(questions)) != 3 or set(questions).intersection(facts):
        raise ValueError("require three fresh observations")
    if not all(0 <= k < 32 for k in (*questions, *facts)):
        raise ValueError("out of range")
    live = [v for v in pool(rules) if all(v[k] == y for k, y in facts.items())]
    return {
        "candidates": live,
        "probes": questions,
        "forecasts": ["".join(v[k] for k in questions) for v in live],
    }


def resolve(proposal, labels):
    if len(labels) != 3 or set(labels) - set("01"):
        raise ValueError("expected three fresh bits")
    survivors = [
        v
        for v, pred in zip(proposal["candidates"], proposal["forecasts"], strict=True)
        if pred == labels
    ]
    return {"live": survivors, "chosen": survivors[0] if len(survivors) == 1 else None}
