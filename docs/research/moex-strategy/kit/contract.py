"""Frozen protocol, report vocabulary and wire bounds for both sides of the comparison."""

import json
from datetime import date
from decimal import Decimal
from pathlib import Path

VERSION = "moex-prices-v1"
SYMBOLS = ("GAZP", "GMKN", "LKOH", "PLZL", "SBER", "T", "TATN")
START, END = date(2024, 3, 18), date(2026, 12, 16)
LOOKBACK, STEP, TOP = 20, 20, 3
PARAMS = {"lookback": LOOKBACK, "rebalance": STEP, "top": TOP}
CAPITAL = Decimal(1_000_000)
INVEST = Decimal("0.99")
COMMISSION = Decimal("0.0005")
SLIPPAGE = Decimal("0.0005")
EPSILON = Decimal("0.00000001")
PORTFOLIOS = ("strategy", "baseline")
COLUMNS = (
    "signal_date",
    "date",
    "portfolio",
    "symbol",
    "shares",
    "price",
    "commission",
    "slippage",
)
METRICS = (
    "trades",
    "gross_return",
    "net_return",
    "turnover",
    "commission",
    "slippage",
    "max_drawdown",
)

# First signal at zero-based index 20. A fill needs another complete session.
COMMON_DAYS = 691
MAX_FILLS = len(range(LOOKBACK, COMMON_DAYS - 1, STEP))
MAX_ROWS = MAX_FILLS * len(SYMBOLS) * len(PORTFOLIOS)
CSV_LIMIT = 128 + MAX_ROWS * 192
JSON_LIMIT = 4096


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        require(key not in obj, f"duplicate key {key}")
        obj[key] = value
    return obj


def check_params(path: Path):
    with path.open("rb") as stream:
        raw = stream.read(1025)
    require(len(raw) <= 1024, "oversize parameters")
    params = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    require(params == PARAMS and all(type(v) is int for v in params.values()), "changed parameters")
