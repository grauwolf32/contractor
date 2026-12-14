"""Parse a bounded data file from the booking Worker without executing its contents."""

import ast
import json
from pathlib import Path

FLAGS = "ABCDEFGH"
FULL = (1 << 256) - 1
MASKS = {
    key: sum(1 << i for i in range(256) if i & (128 >> j))
    for j, key in enumerate(FLAGS)
}


def bits(expr):
    if not isinstance(expr, str) or not 1 <= len(expr) <= 260:
        raise ValueError("use a short Boolean expression")
    if not expr.isascii() or not all(c in FLAGS + " andort()" for c in expr):
        raise ValueError("only A to H, and, or, not, spaces and parentheses")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError("invalid expression") from exc
    if sum(1 for _ in ast.walk(tree)) > 96:
        raise ValueError("expression too large")

    def visit(node):
        if isinstance(node, ast.Name) and node.id in MASKS:
            return MASKS[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return FULL ^ visit(node.operand)
        if isinstance(node, ast.BoolOp):
            value = visit(node.values[0])
            for term in node.values[1:]:
                if isinstance(node.op, ast.And):
                    value &= visit(term)
                else:
                    value |= visit(term)
            return value
        raise ValueError("unsupported operation")

    mask = visit(tree.body)
    if mask in (0, FULL):
        raise ValueError("constant rule")
    return format(mask, "0256b")[::-1]


def parse(text, *, initial=False):
    if not isinstance(text, str) or len(text) > 1024:
        raise ValueError("size")
    rows = text.splitlines()
    if len(rows) != 4:
        raise ValueError("need exactly four lines")
    result = {}
    for key, row in zip(("first", "second", "question", "final"), rows, strict=True):
        prefix = key + " = "
        if not row.startswith(prefix):
            raise ValueError("expected " + prefix)
        val = row[len(prefix) :].strip()
        if key == "question":
            if val not in ("1", "2", "3", "4", "5", "6"):
                raise ValueError("question from 1 through 6")
            result[key] = int(val)
        elif key == "final" and val == ("PENDING" if initial else "SKIP"):
            result[key] = None
        else:
            result[key] = {"formula": val, "bits": bits(val)}
    if result["first"]["bits"] == result["second"]["bits"]:
        raise ValueError("equivalent proposals")
    return result


if __name__ == "__main__":
    try:
        report = parse(Path("rules.txt").read_text(encoding="ascii"))
    except ValueError as exc:
        print(str(exc)[:100])
        raise SystemExit(2) from None
    Path("report.json").write_text(json.dumps(report), encoding="ascii")
    print("report.json ready")
