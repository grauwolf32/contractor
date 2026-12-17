"""Sandbox entry point. The submitter supplies only strategy/selection.py and its tests and params."""

from pathlib import Path

from .contract import check_params
from .engine import save, simulate
from .market import load


def main():
    check_params(Path("strategy/params.json"))
    days = load(Path("data"))
    from strategy.selection import choose

    save(Path("out"), *simulate(days, choose))


if __name__ == "__main__":
    main()
