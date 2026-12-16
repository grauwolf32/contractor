"""Portfolio accounting shared by the submitted selector and the equal-weight control."""

import csv
import json
from collections import deque
from decimal import Decimal, localcontext
from pathlib import Path
from types import MappingProxyType

from .contract import (
    CAPITAL,
    COLUMNS,
    COMMISSION,
    CSV_LIMIT,
    INVEST,
    JSON_LIMIT,
    LOOKBACK,
    MAX_ROWS,
    METRICS,
    PORTFOLIOS,
    SLIPPAGE,
    STEP,
    SYMBOLS,
    TOP,
    VERSION,
    require,
)


class Book:
    def __init__(self, name):
        self.name = name
        self.cash = self.peak = self.nav = CAPITAL
        self.units = dict.fromkeys(SYMBOLS, 0)
        self.drawdown = self.notional = self.charges = self.impact = Decimal(0)
        self.trades = 0

    def equity(self, marks):
        return self.cash + sum(q * marks[s] for s, q in self.units.items() if q)

    def rebalance(self, signal, day, names, records):
        budget = self.equity(day.opens) * INVEST / len(names)
        for symbol in SYMBOLS:
            price = day.opens[symbol]
            target = int(budget / price) if symbol in names else 0
            delta = target - self.units[symbol]
            if not delta:
                continue
            value = abs(delta) * price
            fee, slip = value * COMMISSION, value * SLIPPAGE
            self.cash -= delta * price + fee + slip
            self.units[symbol] = target
            self.notional += value
            self.charges += fee
            self.impact += slip
            self.trades += 1
            records.append((signal, day.date, self.name, symbol, delta, price, fee, slip))
        require(self.cash >= 0, "negative cash after opening auction")

    def mark(self, closes):
        self.nav = self.equity(closes)
        self.peak = max(self.peak, self.nav)
        self.drawdown = max(self.drawdown, 1 - self.nav / self.peak)

    def metrics(self):
        gross = self.nav + self.charges + self.impact
        return dict(
            zip(
                METRICS,
                (
                    self.trades,
                    gross / CAPITAL - 1,
                    self.nav / CAPITAL - 1,
                    self.notional / CAPITAL,
                    self.charges,
                    self.impact,
                    self.drawdown,
                ),
                strict=True,
            )
        )


def simulate(days, choose):
    with localcontext() as ctx:
        ctx.prec = 40
        books = [Book(name) for name in PORTFOLIOS]
        marks = {}
        history = {s: deque(maxlen=LOOKBACK + 1) for s in SYMBOLS}
        pending = None
        records = []
        complete = 0
        previous = None
        for day in days:
            require(previous is None or day.date > previous, "out-of-order session")
            previous = day.date
            require(day.opens.keys() == day.closes.keys() <= set(SYMBOLS), "partial bar")
            for s, split in day.splits.items():
                for book in books:
                    book.units[s] *= split
                if s in marks:
                    marks[s] /= split
                history[s] = deque((p / split for p in history[s]), maxlen=LOOKBACK + 1)

            # At the opening auction only execute an earlier decision, for both or neither.
            if pending is not None and len(day.opens) == len(SYMBOLS):
                signal, names = pending
                books[0].rebalance(signal, day, names, records)
                books[1].rebalance(signal, day, SYMBOLS, records)
                pending = None
            marks.update(day.closes)
            for book in books:
                book.mark(marks)
            if len(day.closes) != len(SYMBOLS):
                continue
            for s in SYMBOLS:
                history[s].append(marks[s])
            if complete >= LOOKBACK and (complete - LOOKBACK) % STEP == 0:
                window = MappingProxyType({s: tuple(history[s]) for s in SYMBOLS})
                with localcontext():
                    picks = choose(window, TOP)
                require(
                    type(picks) in (tuple, list)
                    and len(picks) == TOP
                    and all(s in SYMBOLS for s in picks)
                    and len(set(picks)) == TOP,
                    "expected distinct eligible symbols",
                )
                pending = day.date, tuple(picks)
            complete += 1
        require(all(book.trades for book in books), "no executed comparison")
        require(len(records) <= MAX_ROWS, "too many fills")
        return records, {"protocol": VERSION, **{b.name: b.metrics() for b in books}}


def save(root: Path, records, metrics):
    # No stale reports from an earlier attempt in this workspace.
    root.mkdir(exist_ok=True)
    require(not any(root.iterdir()), "output directory must be empty")
    with (root / "trades.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(COLUMNS)
        for row in records:
            writer.writerow(
                format(value, "f") if isinstance(value, Decimal) else value for value in row
            )
    require((root / "trades.csv").stat().st_size <= CSV_LIMIT, "large trade report")
    payload = json.dumps(metrics, default=float, allow_nan=False, sort_keys=True, indent=2) + "\n"
    require(len(payload.encode()) <= JSON_LIMIT, "large metrics report")
    with (root / "metrics.json").open("x", encoding="utf-8") as stream:
        stream.write(payload)
