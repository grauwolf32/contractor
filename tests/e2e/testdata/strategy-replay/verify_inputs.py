"""Audit the local MOEX snapshot offline. Optionally publish a deterministic kit ZIP locally."""

import argparse
import csv
import hashlib
import io
import json
import os
import signal
import tempfile
import zipfile
from collections import Counter
from datetime import date
from decimal import Decimal
from itertools import product
from pathlib import Path

from kit.contract import COMMON_DAYS, END, MAX_FILLS, START, SYMBOLS, VERSION, require
from kit.market import pinned, sessions, split_events, table

PRICES = "587387a7d72baadc29c73773afaa8e841980e3c47bcf4597f58055e6c31bb52c"
SOURCE = "416cb3f8f58895e9678d09e25b2739c97bfb48c84de2092278d9be34df361a20"
ISS = "https://iss.moex.com/iss/"
FILES = ("PROTOCOL.md", "contract.py", "engine.py", "market.py", "run.py", "smoke.py")
KIT = Path(__file__).parent / "kit"
EXPECTED_SPLITS = {
    (date(2024, 4, 8), "GMKN"): 100,
    (date(2025, 3, 27), "PLZL"): 10,
    (date(2026, 4, 17), "T"): 10,
}


def archive(path, digest, count):
    with path.open("rb") as f:
        raw = pinned(f.read(2**20 + 1), digest)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) == count, f"{path.name}: entries")
        require(sum(x.file_size for x in z.infolist()) <= 4 * 2**20, "expanded size")
        return {name: z.read(name) for name in names}


def rows(raw):
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8"))))


def source_panel(pages, manifest):
    index = {x["file"]: x for x in manifest["pages"]}
    require(len(index) == len(manifest["pages"]) and index.keys() == pages.keys(), "page inventory")
    for name, raw in pages.items():
        pinned(raw, index[name]["sha256"])
    require(
        index["splits.json"]["url"] == ISS + "statistics/engines/stock/splits.json?iss.meta=off",
        "wrong split feed",
    )
    events = {}
    for d, s, before, after in json.loads(pages["splits.json"])["splits"]["data"]:
        if s in SYMBOLS and "2020-01-01" <= d <= END.isoformat():
            key = date.fromisoformat(d), s
            require(key not in events and before == 1, "invalid split event")
            events[key] = after
    require(events == EXPECTED_SPLITS, "split calendar")
    used = {"splits.json"}
    by_key = {}
    for secid in (*SYMBOLS, "TCSG"):
        previous = None
        total = None
        offset = 0
        while total is None or offset < total:
            name = f"h_{secid}_{offset}.json"
            expected = (
                ISS + "history/engines/stock/markets/shares/boards/TQBR/securities/"
                f"{secid}.json?from=2020-01-01&till={END}&iss.meta=off&start={offset}"
            )
            require(name in index and index[name]["url"] == expected, f"page {name}")
            used.add(name)
            page = json.loads(pages[name])
            (cursor,) = page["history.cursor"]["data"]
            start, count, limit = cursor
            block = page["history"]
            require(
                start == offset
                and total in (None, count)
                and limit == 100
                and len(block["data"]) == min(count - start, limit) > 0,
                f"{name}: cursor",
            )
            total = count
            for values in block["data"]:
                row = dict(zip(block["columns"], values, strict=True))
                day = date.fromisoformat(row["TRADEDATE"])
                require(
                    row["BOARDID"] == "TQBR"
                    and row["SECID"] == secid
                    and row["TRADINGSESSION"] == 3
                    and row["CURRENCYID"] == "SUR",
                    f"{name}: market",
                )
                s = "T" if secid == "TCSG" else secid
                require(
                    (previous is None or day > previous) and (day, s) not in by_key,
                    f"{name}: duplicate or unordered",
                )
                by_key[day, s] = row
                previous = day
                offset += 1
    require(used == pages.keys(), "unconsumed pages")
    return by_key, events


def check_bar(r, src, events):
    d, s = r["trade_date"], r["symbol"]
    code = "TCSG" if s == "T" and d < date(2024, 11, 28) else s
    kind = "GDR" if s == "T" and d < date(2024, 2, 27) else "share"
    where = f"{s} {d}"
    require(r["secid"] == src["SECID"] == code and r["kind"] == kind, f"{where}: identity")
    factor = 1
    for (when, symbol), n in events.items():
        if s == symbol and d < when:
            factor *= n
    volume = r["volume"]
    require(
        factor == r["split_factor"]
        and volume == src["VOLUME"]
        and r["volume_adj"] == volume * factor
        and r["value_rub"] == src["VALUE"]
        and r["num_trades"] == src["NUMTRADES"]
        and r["traded"] is (volume > 0),
        f"{where}: volume or factor",
    )
    for field in ("open", "high", "low", "close"):
        price = src[field.upper()]
        adjusted = float(Decimal(str(price)) / factor) if volume else None
        require(r[field] == price and r[field + "_adj"] == adjusted, f"{where}: {field}")
    if not volume:
        require(
            r["value_rub"] == r["num_trades"] == 0
            and all(r[k] is None for k in ("open", "high", "low", "close")),
            f"{where}: inactive bar",
        )
        return
    require(
        volume > 0
        and r["num_trades"] > 0
        and 0 < r["low"] <= r["high"]
        and all(r["low"] <= p <= r["high"] for p in (r["open"], r["close"]))
        and r["low"] - 0.001 <= r["value_rub"] / volume <= r["high"] + 0.001,
        f"{where}: invalid OHLC or turnover",
    )


def check_calendar(data, by_key, bars, events):
    days = sorted({d for d, _ in by_key})
    require(len(days) == 1764 and days[0] == date(2020, 1, 3) and days[-1] == END, "date range")
    require(bars.num_rows == len(by_key) == len(days) * len(SYMBOLS), "panel length")
    active = Counter()
    gaps = []
    for key, r in zip(product(days, SYMBOLS), bars.to_pylist(), strict=True):
        require((r["trade_date"], r["symbol"]) == key, f"{key}: duplicate or unordered")
        check_bar(r, by_key[key], events)
        if r["traded"]:
            active[key[0]] += 1
        else:
            gaps.append({k: str(r[k]) for k in ("trade_date", "symbol", "secid", "kind")})
    require(rows(data["no_trades.csv"]) == gaps, "missing or fabricated suspensions")
    require(
        rows(data["calendar.csv"])
        == [{"trade_date": str(d), "traded_count": str(active[d])} for d in days],
        "invalid calendar",
    )
    require(
        (sum(active.values()), len(gaps), sum(n == 7 for n in active.values()))
        == (12189, 159, 1713),
        "aggregate counts",
    )
    selected = sessions(bars, events)
    require(
        selected[0].date == START
        and selected[-1].date == END
        and sum(len(day.opens) == len(SYMBOLS) for day in selected) == COMMON_DAYS
        and sum(bool(day.opens) for day in selected) == 702,
        "pilot range",
    )


def verify(root):
    data = archive(root / "prices.zip", PRICES, 7)
    pages = archive(root / "moex-iss-source.zip", SOURCE, 128)
    manifest = json.loads(data["manifest.json"])
    for name, digest in manifest["sha256"].items():
        if name in data:  # prices.csv is a separate convenience export, never a simulation input.
            pinned(data[name], digest)
    by_key, events = source_panel(pages, manifest)
    require(split_events(data["splits.csv"]) == events, "packaged splits")
    bars = table(data["prices.parquet"])
    check_calendar(data, by_key, bars, events)
    return {
        "prices_sha256": PRICES,
        "files": len(data),
        "expanded_bytes": sum(map(len, data.values())),
        "source_pages": len(pages),
        "rows": len(by_key),
        "max_rebalances": MAX_FILLS,
        "demo_transfer": "rights unverified, local only",
    }


def package(target, files):
    out = io.BytesIO()
    size = 0
    with zipfile.ZipFile(out, "w") as archive_file:
        for name, raw in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive_file.writestr(info, raw)
            size += len(raw)
    payload = out.getvalue()
    require(len(payload) <= 64 * 2**20, "kit size")
    # Publish only a complete file. An identical repeat requires no write.
    with tempfile.NamedTemporaryFile(dir=target.parent) as temp:
        temp.write(payload)
        temp.flush()
        try:
            os.link(temp.name, target)
        except FileExistsError:
            require(target.is_file() and not target.is_symlink(), "invalid kit destination")
            with target.open("rb") as existing:
                require(
                    existing.read(len(payload) + 1) == payload, "different archive already exists"
                )
    return {
        "protocol": VERSION,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "files": len(files),
        "expanded_bytes": size,
        "bytes": len(payload),
    }


def build_kit(target):
    return package(target, {name: (KIT / name).read_bytes() for name in FILES})


def build_control(target):
    """Provide the public exercise as an alternate prices input, without its expected reports."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from kit.smoke import example

    bars = []
    events = ["tradedate,secid,before,after"]
    for day in example():
        for symbol in SYMBOLS:
            bars.append(
                dict(
                    trade_date=day.date,
                    symbol=symbol,
                    kind="share",
                    open=day.opens.get(symbol),
                    close=day.closes.get(symbol),
                )
            )
        for symbol, factor in day.splits.items():
            events.append(f"{day.date},{symbol},1,{factor}")
    stream = io.BytesIO()
    pq.write_table(pa.Table.from_pylist(bars), stream)
    files = {"prices.parquet": stream.getvalue(), "splits.csv": ("\n".join(events) + "\n").encode()}
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    files["manifest.json"] = json.dumps({"source": "synthetic", "sha256": hashes}).encode()
    return package(target, files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot-dir", type=Path, required=True)
    parser.add_argument("--build-kit", type=Path)
    parser.add_argument("--build-control", type=Path)
    args = parser.parse_args()

    def deadline(_signal, _frame):
        raise TimeoutError("offline preparation exceeded 600 seconds")

    signal.signal(signal.SIGALRM, deadline)
    signal.alarm(600)
    try:
        print(json.dumps(verify(args.snapshot_dir), indent=2))
        if args.build_kit:
            print(json.dumps(build_kit(args.build_kit), indent=2))
        if args.build_control:
            print(json.dumps(build_control(args.build_control), indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"verification failed: {error}\n")
    finally:
        signal.alarm(0)
