"""Validate submitted Boolean rules as data. No submitted code is imported."""

import ast
from pathlib import Path

from experiment import bounded, canonical, digest

FLAGS = "ABCDE"
FULL = 2**32 - 1
MASKS = {
    key: sum(1 << row for row in range(32) if row & (16 >> idx))
    for idx, key in enumerate(FLAGS)
}


def _mask(node):
    if isinstance(node, ast.Name) and node.id in MASKS:
        return MASKS[node.id]
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return FULL ^ _mask(node.operand)
    if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
        product = isinstance(node.op, ast.And)
        value = FULL if product else 0
        for item in node.values:
            part = _mask(item)
            value = (value & part) if product else (value | part)
        return value
    raise ValueError("use only A B C D E, parentheses, and, or, not")


def parse_rules(raw: bytes) -> dict:
    if len(raw) > 8192:
        raise ValueError("input too large")
    try:
        tree = ast.parse(raw.decode("utf-8"))
    except (SyntaxError, UnicodeError, RecursionError) as exc:
        raise ValueError("invalid input syntax") from exc
    if len(tree.body) not in (2, 3) or sum(1 for _ in ast.walk(tree)) > 192:
        raise ValueError("expected MODE, solve and optionally alternative")
    head, *definitions = tree.body
    if not (
        isinstance(head, ast.Assign)
        and len(head.targets) == 1
        and isinstance(head.targets[0], ast.Name)
        and head.targets[0].id == "MODE"
        and isinstance(head.value, ast.Constant)
        and head.value.value in ("free", "pair")
    ):
        raise ValueError("set MODE to the assigned string free or pair")
    mode = head.value.value
    if mode == "pair" and len(definitions) != 2:
        raise ValueError("pair needs a second rule named alternative")
    rules = []
    for i, fn in enumerate(definitions):
        if not (
            isinstance(fn, ast.FunctionDef)
            and fn.name == ("solve", "alternative")[i]
            and not (fn.decorator_list or fn.returns or getattr(fn, "type_params", ()))
            and len(fn.body) == 1
            and isinstance(fn.body[0], ast.Return)
        ):
            raise ValueError("each function must contain a single return")
        args = fn.args
        if (
            args.posonlyargs
            or args.kwonlyargs
            or args.defaults
            or args.kw_defaults
            or args.vararg
            or args.kwarg
            or any(a.annotation for a in args.args)
            or [a.arg for a in args.args] != list(FLAGS)
        ):
            raise ValueError("use the five parameters A, B, C, D, E")
        expr = fn.body[0].value
        mask = _mask(expr)
        if mask in (0, FULL):
            raise ValueError("constant rule")
        bits = "".join(str((mask >> i) & 1) for i in range(32))
        if rules and bits == rules[0]["bits"]:
            raise ValueError("alternative must predict differently on some inputs")
        rules.append({"formula": ast.unparse(expr), "bits": bits})
    return {"mode": mode, "rules": rules, "inputDigest": digest(raw)}


def run(root):
    doc = parse_rules(bounded(root / "calculator.py", 8192))
    code = {
        n: digest(Path(__file__).with_name(n).read_bytes())
        for n in ("business.py", "experiment.py", "policy.py", "check.py")
    }
    payload = canonical(dict(**doc, code=code))
    target = root / "report.json"
    if target.exists():
        if bounded(target, 16384) != payload:
            raise ValueError("different proposal after publication")
        return payload
    temp = root / "report.tmp"
    temp.write_bytes(payload)
    temp.replace(target)
    return payload


def select(rules, observations):
    """External evaluation only. Decline ties and more than one discrepancy."""
    if not rules:
        return None
    if len(rules) > 2 or len(observations) > 10:
        raise ValueError("panel size")
    if any(len(r) != 32 or not set(r) <= set("01") for r in rules):
        raise ValueError("rule vector")
    if any(
        type(i) is not int or not 0 <= i < 32 or type(y) is not int or y not in (0, 1)
        for i, y in observations
    ):
        raise ValueError("observation")
    if len({i for i, _ in observations}) != len(observations):
        raise ValueError("duplicate observation")
    costs = [sum(int(r[i]) != y for i, y in observations) for r in rules]
    best = min(costs)
    if best > 1 or costs.count(best) != 1:
        return None
    return costs.index(best)


def evaluate(rules, truth, observations, hidden):
    if (
        len(hidden) != 8
        or len(set(hidden)) != 8
        or any(type(i) is not int or not 0 <= i < 32 for i in hidden)
        or set(hidden).intersection(i for i, _ in observations)
        or len(truth) != 32
        or not set(truth) <= set("01")
    ):
        raise ValueError("invalid holdout")
    idx = select(rules, observations)
    grades = [None] * 8 if idx is None else [rules[idx][i] == truth[i] for i in hidden]
    return {
        "index": idx,
        "exact": idx is not None and rules[idx] == truth,
        "grades": grades,
    }
