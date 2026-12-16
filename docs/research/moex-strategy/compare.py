"""Compare two bounded, inert reports. Never import or launch a submitted strategy."""

import argparse
import csv
import json
import re
from datetime import date
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path

from kit.contract import (
    CAPITAL,
    COLUMNS,
    COMMISSION,
    CSV_LIMIT,
    END,
    EPSILON,
    JSON_LIMIT,
    MAX_FILLS,
    MAX_ROWS,
    METRICS,
    PORTFOLIOS,
    SLIPPAGE,
    START,
    SYMBOLS,
    VERSION,
    require,
    unique_object,
)


def text(path, cap):
    require(path.is_file() and not path.is_symlink(), f"{path.name}: expected a regular file")
    with path.open("rb") as stream:
        raw = stream.read(cap + 1)
    require(len(raw) <= cap, f"{path.name}: over {cap} bytes")
    return raw.decode("utf-8")


def number(value, where):
    require(
        type(value) in (int, Decimal)
        and Decimal(value).is_finite()
        and abs(value) <= 10**15
        and Decimal(value).as_tuple().exponent >= -64,
        f"{where}: invalid number",
    )
    return Decimal(value)


def trades(root):
    lines = text(root / "trades.csv", CSV_LIMIT).splitlines()
    require(1 < len(lines) <= MAX_ROWS + 1, "trades.csv: row count")
    require(all(len(s) <= 192 for s in lines), "trades.csv: row size")
    reader = csv.reader(lines, strict=True, quoting=csv.QUOTE_NONE)
    require(tuple(next(reader)) == COLUMNS, "trades.csv: header")
    previous = None
    signals = {}
    for i, row in enumerate(reader, 1):
        where = f"trades.csv row {i}"
        require(len(row) == len(COLUMNS), f"{where}: columns")
        signal, day, book, symbol, size, *amounts = row
        require(book in PORTFOLIOS and symbol in SYMBOLS, f"{where}: identity")
        require(
            signal == date.fromisoformat(signal).isoformat()
            and day == date.fromisoformat(day).isoformat()
            and START.isoformat() <= signal < day <= END.isoformat(),
            f"{where}: lag",
        )
        key = (day, PORTFOLIOS.index(book), symbol)
        require(previous is None or previous < key, f"{where}: duplicate or out of order")
        if previous is not None and previous[0] != day:
            require(previous[0] < signal, f"{where}: non-increasing decision")
        previous = key
        require(
            signals.setdefault(day, signal) == signal and len(signals) <= MAX_FILLS,
            f"{where}: decision date",
        )
        require(re.fullmatch(r"-?[1-9]\d{0,11}", size), f"{where}: shares")
        require(
            all(re.fullmatch(r"\d{1,15}(?:\.\d{1,12})?", a) for a in amounts), f"{where}: decimal"
        )
        price, fee, slip = map(Decimal, amounts)
        notional = abs(int(size)) * price
        require(price > 0 and fee == notional * COMMISSION, f"{where}: price or commission")
        require(slip == notional * SLIPPAGE, f"{where}: slippage")
        yield (signal, day, book, symbol, int(size), price, fee, slip)


def metrics(root, totals):
    data = json.loads(
        text(root / "metrics.json", JSON_LIMIT),
        parse_float=Decimal,
        object_pairs_hook=unique_object,
        parse_constant=Decimal,
    )
    require(
        type(data) is dict
        and data.keys() == {"protocol", *PORTFOLIOS}
        and data["protocol"] == VERSION,
        "metrics.json: protocol or portfolios",
    )
    for book in PORTFOLIOS:
        report = data[book]
        count, value = totals[book]
        require(type(report) is dict and report.keys() == set(METRICS), f"{book}: keys")
        require(type(report["trades"]) is int and report["trades"] == count > 0, f"{book}: trades")
        for field in METRICS:
            number(report[field], f"{book}.{field}")
        for field, expected in {
            "commission": value * COMMISSION,
            "slippage": value * SLIPPAGE,
            "turnover": value / CAPITAL,
            "gross_return": report["net_return"] + value * (COMMISSION + SLIPPAGE) / CAPITAL,
        }.items():
            require(abs(report[field] - expected) <= EPSILON, f"{book}.{field}: inconsistent")
        require(
            0 <= report["max_drawdown"] <= 1 and report["net_return"] >= -1,
            f"{book}: drawdown or net_return",
        )
    return data


def observation(report):
    def edge(key):
        return report["strategy"][key] - report["baseline"][key]

    if edge("gross_return") <= EPSILON:
        return "neither"
    return "H1" if edge("net_return") > EPSILON else "H2"


def compare(author: Path, replay: Path):
    totals = {book: [0, Decimal(0)] for book in PORTFOLIOS}
    for i, (left, right) in enumerate(zip_longest(trades(author), trades(replay)), 1):
        require(left is not None and right is not None, f"trades.csv row {i}: missing")
        for field, x, y in zip(COLUMNS, left, right, strict=True):
            require(x == y, f"trades.csv row {i}: {field}")
        count = totals[left[2]]
        count[0] += 1
        count[1] += abs(left[4]) * left[5]
    one, two = metrics(author, totals), metrics(replay, totals)
    for book in PORTFOLIOS:
        for field in METRICS:
            require(
                abs(one[book][field] - two[book][field]) <= EPSILON, f"metrics.json: {book}.{field}"
            )
    require(observation(one) == observation(two), "classification changed within tolerance")
    return observation(one)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("author", type=Path)
    parser.add_argument("replay", type=Path)
    args = parser.parse_args()
    try:
        result = compare(args.author, args.replay)
    except (ValueError, OSError, csv.Error, ArithmeticError, RecursionError) as error:
        parser.exit(1, f"unresolved: {error}\n")
    print(f"reports match, conditional observation: {result}")
