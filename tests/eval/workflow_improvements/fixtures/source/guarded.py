"""Owned static fixture; expression is untrusted but restricted before evaluation."""


def calculate(expression: str) -> int:
    if expression not in {"1+1", "2*3"}:
        raise ValueError("unsupported expression")
    return eval(expression, {"__builtins__": {}}, {})
