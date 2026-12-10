"""Owned static fixture. The public handler receives a client-supplied expression."""


def calculate(expression: str):
    return eval(expression)
