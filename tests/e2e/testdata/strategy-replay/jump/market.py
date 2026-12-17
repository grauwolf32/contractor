"""Only the operator has a Panel. No forecast-time function needs future bars."""

from __future__ import annotations

import csv
from collections import defaultdict
from datetime import date
from decimal import Decimal
from io import StringIO
from math import isfinite, prod

from kit.contract import END, START, SYMBOLS, require
from kit.market import split_events, table
from verify_inputs import PRICES, archive

FIELDS = ("open", "high", "low", "close", "volume", "value_rub")
CUTS = (
    "2024-03-18",
    "2025-01-01",
    "2025-05-01",
    "2025-09-01",
    "2026-01-01",
    "2026-12-17",
)
HORIZON = 5
LOOKBACK = 26


def moex(root):
    # The Parquet panel and splits were verified together. A convenience CSV
    # with a different floating-point representation is not an allowed input.
    files = archive(root / "prices.zip", PRICES, 7)
    bars = table(
        files["prices.parquet"], ["trade_date", "symbol", "kind", "traded", *FIELDS]
    )
    panel = defaultdict(dict)
    for row in bars.to_pylist():
        day = row["trade_date"]
        if not START <= day <= END or not row["traded"]:
            continue
        key = row["symbol"]
        require(
            row["kind"] == "share" and key in SYMBOLS and key not in panel[str(day)],
            "panel key",
        )
        panel[str(day)][key] = {f: float(row[f]) for f in FIELDS}
    require(len(panel) == 702, "unexpected calendar")
    splits = {(str(d), s): r for (d, s), r in split_events(files["splits.csv"]).items()}
    return Panel(panel, splits)


class Panel:
    def __init__(self, bars, splits):
        self.days = sorted(bars)
        self.symbols = sorted({s for row in bars.values() for s in row})
        require(1 <= len(self.symbols) <= 7 and 31 <= len(bars) <= 702, "panel size")
        for day, row in bars.items():
            require(
                date.fromisoformat(day).isoformat() == day
                and CUTS[0] <= day < CUTS[-1]
                and row,
                "calendar",
            )
            for bar in row.values():
                require(
                    set(bar) == set(FIELDS)
                    and all(0 < float(v) < 1e18 and isfinite(v) for v in bar.values()),
                    "raw bar",
                )
                require(
                    bar["low"]
                    <= min(bar["open"], bar["close"])
                    <= max(bar["open"], bar["close"])
                    <= bar["high"],
                    "price range",
                )
        require(
            all(
                s in self.symbols and type(n) is int and n > 0 and d in bars
                for (d, s), n in splits.items()
            ),
            "split",
        )
        self.bars = bars
        self.splits = splits

    def dates(self, block):
        require(block in range(5), "invalid block")
        return [
            i
            for i in range(LOOKBACK - 1, len(self.days) - HORIZON, HORIZON)
            if CUTS[block] <= self.days[i] and self.days[i + HORIZON] < CUTS[block + 1]
        ]

    def visible(self, block):
        # Reconstruct a fresh prefix with an allowlist. No original archive,
        # adjusted columns, calendar of gaps, future events or held-out labels.
        require(block in (1, 2, 3), "invalid release")
        out = StringIO(newline="")
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["date", "symbol", *FIELDS])
        for day in self.days:
            if day >= CUTS[block]:
                break
            for symbol, bar in sorted(self.bars[day].items()):
                writer.writerow([day, symbol, *(bar[f] for f in FIELDS)])
        events = StringIO(newline="")
        writer = csv.writer(events, lineterminator="\n")
        writer.writerow(["date", "symbol", "ratio"])
        for (d, s), r in sorted(self.splits.items()):
            if d < CUTS[block]:
                writer.writerow([d, s, r])
        return {"bars.csv": out.getvalue(), "events.csv": events.getvalue()}

    def window(self, i):
        require(LOOKBACK - 1 <= i < len(self.days), "window")
        days = self.days[i - LOOKBACK + 1 : i + 1]
        complete = set.intersection(*(set(self.bars[d]) for d in days))
        panel = {}
        for s in sorted(complete):
            rows = []
            scale = 1
            for d in reversed(days):
                b = self.bars[d][s]
                rows.append(
                    dict(
                        date=d,
                        **{f: b[f] / scale for f in FIELDS[:4]},
                        volume=b["volume"] * scale,
                        value_rub=b["value_rub"],
                    )
                )
                scale *= self.splits.get((d, s), 1)
            panel[s] = list(reversed(rows))
        return panel

    def outcome(self, i, symbol):
        d = self.days[i]
        p = Decimal(str(self.bars[d][symbol]["close"]))
        future = self.days[i + 1 : i + HORIZON + 1]
        require(len(future) == HORIZON, "incomplete calendar")
        if any(symbol not in self.bars[t] for t in future):
            return None
        for n, t in enumerate(future):
            scale = prod(self.splits.get((k, symbol), 1) for k in future[: n + 1])
            v = Decimal(str(self.bars[t][symbol]["close"])) * scale
            if abs(v - p) * 20 >= p:
                return 1
        return 0
