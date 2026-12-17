"""Exercise the submitted selector on synthetic bars before the full run."""

from datetime import timedelta
from decimal import Decimal

from .contract import LOOKBACK, START, SYMBOLS, require
from .engine import simulate
from .market import Day


def example():
    flat = dict.fromkeys(SYMBOLS, Decimal(100))
    partial = {s: p for s, p in flat.items() if s != "T"}
    for i in range(LOOKBACK + 4):
        today = START + timedelta(days=i)
        prices = partial if i == LOOKBACK + 1 else flat
        if i == LOOKBACK + 3:
            yield Day(
                today, dict(flat, GMKN=Decimal(50)), dict(flat, GMKN=Decimal(55)), {"GMKN": 2}
            )
        else:
            yield Day(today, prices, prices, {})


if __name__ == "__main__":
    from strategy.selection import choose

    rows, _ = simulate(example(), choose)
    require(all(fill > decision for decision, fill, *_ in rows), "execution lag")
    print("synthetic smoke passed")
