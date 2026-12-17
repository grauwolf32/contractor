"""Use raw trade-date bars. A split is applied only on the date it occurs."""

import csv
import hashlib
import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from io import BytesIO, StringIO
from itertools import groupby
from pathlib import Path

from .contract import END, START, SYMBOLS, require, unique_object

RAW_COLUMNS = ["trade_date", "symbol", "kind", "open", "close"]


@dataclass(frozen=True)
class Day:
    date: date
    opens: dict[str, Decimal]
    closes: dict[str, Decimal]
    splits: dict[str, int]


def pinned(raw, digest):
    require(hashlib.sha256(raw).hexdigest() == digest, "snapshot hash mismatch")
    return raw


def table(raw, columns=None):
    import pyarrow.parquet as pq

    return pq.ParquetFile(BytesIO(raw)).read(columns=columns, use_threads=False)


def split_events(raw):
    rows = csv.DictReader(StringIO(raw.decode("utf-8")))
    return {(date.fromisoformat(r["tradedate"]), r["secid"]): int(r["after"]) for r in rows}


def sessions(bars, events):
    # No adjusted columns, forward-filled execution prices or GDR rows enter the window.
    rows = bars.select(RAW_COLUMNS).to_pylist()
    result = []
    for day, group in groupby(rows, key=lambda x: x["trade_date"]):
        if not START <= day <= END:
            continue
        observed = list(group)
        require(tuple(r["symbol"] for r in observed) == SYMBOLS, f"{day}: incomplete panel")
        require(all(r["kind"] == "share" for r in observed), f"{day}: non-share")
        opens, closes, splits = {}, {}, {}
        for r in observed:
            s = r["symbol"]
            if (day, s) in events:
                splits[s] = events[day, s]
            if r["open"] is not None:
                opens[s] = Decimal(str(r["open"]))
                closes[s] = Decimal(str(r["close"]))
        result.append(Day(day, opens, closes, splits))
    return result


def load(root: Path):
    def read(name, limit):
        with (root / name).open("rb") as stream:
            raw = stream.read(limit + 1)
        require(len(raw) <= limit, f"oversized {name}")
        return raw

    # The Run pins the whole input, including this manifest. This checks local consistency.
    hashes = json.loads(read("manifest.json", 65536), object_pairs_hook=unique_object)["sha256"]
    prices = pinned(read("prices.parquet", 1024 * 1024), hashes["prices.parquet"])
    splits = pinned(read("splits.csv", 4096), hashes["splits.csv"])
    return sessions(table(prices, RAW_COLUMNS), split_events(splits))
