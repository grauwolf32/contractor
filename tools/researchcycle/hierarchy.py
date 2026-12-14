"""G25. Finite truth tables for neutral Boolean rules. Never execute expressions."""

import ast
from itertools import combinations, product

POINTS = tuple("".join(p) for p in product("01", repeat=4))


def vector(rule):
    if type(rule) is not str or not 1 <= len(rule) <= 160 or not rule.isascii():
        raise ValueError("rule length")
    tree = ast.parse(rule.strip(), mode="eval")
    if len(list(ast.walk(tree))) > 80 or "#" in rule:
        raise ValueError("rule size")

    def bits(node):
        if isinstance(node, ast.Name) and node.id in ("a", "b", "c", "d"):
            return int("".join(x["abcd".index(node.id)] for x in POINTS), 2)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return 65535 ^ bits(node.operand)
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            result = bits(node.values[0])
            for item in node.values[1:]:
                v = bits(item)
                result = (result & v) if isinstance(node.op, ast.And) else (result | v)
            return result
        if (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], (ast.Eq, ast.NotEq))
        ):
            return (
                bits(node.left)
                ^ bits(node.comparators[0])
                ^ (65535 if isinstance(node.ops[0], ast.Eq) else 0)
            )
        raise ValueError("grammar")

    return f"{bits(tree.body):016b}"


def normalize(rules):
    out = []
    for rule in rules:
        try:
            v = vector(rule)
        except (ValueError, SyntaxError, RecursionError):
            v = None
        out.append(v)
    return out


def eligible(v, examples):
    return v is not None and all(int(v[j]) == y for j, y in examples)


def project(vectors, examples):
    living = [v for v in vectors if eligible(v, examples)]
    unique = list(dict.fromkeys(living))
    pair = [
        sum(a != b for a, b in zip(u, v, strict=True))
        for u, v in combinations(unique, 2)
    ]
    return {
        "valid": sum(v is not None for v in vectors),
        "different": len(set(vectors) - {None}),
        "consistent": len(living),
        "classes": len(unique),
        "pool": unique,
        "distance": sum(pair) / len(pair) if pair else None,
    }


def select(pool, menu, truth):
    rest = list(menu)
    alive = list(pool)
    history = []
    while rest and alive:

        def score(j, alive=alive):
            ones = sum(v[j] == "1" for v in alive)
            return ones * (len(alive) - ones)

        q = max(rest, key=score)
        rest.remove(q)
        y = truth[q]
        history.append([q, int(y)])
        alive = [v for v in alive if v[q] == y]
    return (alive[0] if len(alive) == 1 else None), history
