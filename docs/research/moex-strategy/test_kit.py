"""Independent checks. Only the six whitelisted kit files are delivered to Workers."""

import json
import tempfile
import unittest
import zipfile
from contextlib import chdir
from datetime import date, timedelta
from decimal import Decimal as D
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
from compare import compare, observation
from kit.contract import (
    COLUMNS,
    COMMON_DAYS,
    CSV_LIMIT,
    EPSILON,
    JSON_LIMIT,
    LOOKBACK,
    MAX_FILLS,
    MAX_ROWS,
    PARAMS,
    START,
    SYMBOLS,
    check_params,
)
from kit.engine import save, simulate
from kit.market import Day, load, sessions
from kit.run import main
from kit.smoke import example
from verify_inputs import KIT, build_control, build_kit, check_bar, verify


def fixed(_window, _top):
    return ["GAZP", "GMKN", "LKOH"]


class Scratch(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class Inputs(Scratch):
    def test_hash_failure_before_parsing(self):
        (self.root / "prices.zip").write_bytes(b"not the recorded package")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify(self.root)

    def test_control_round_trip_and_duplicate(self):
        control = self.root / "control.zip"
        build_control(control)
        with zipfile.ZipFile(control) as z:
            for name in ("manifest.json", "prices.parquet", "splits.csv"):
                (self.root / name).write_bytes(z.read(name))
        self.assertEqual(list(example()), load(self.root))
        (self.root / "prices.parquet").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            load(self.root)
        row = dict(trade_date=START, symbol="GAZP", kind="share", open=100, close=100)
        with self.assertRaisesRegex(ValueError, "incomplete panel"):
            sessions(pa.Table.from_pylist([row] * 7), {})

    def test_control_entry_point_with_study_owned_selector(self):
        blob = self.root / "control.zip"
        build_control(blob)
        with chdir(self.root):
            Path("data").mkdir()
            with zipfile.ZipFile(blob) as z:
                for name in ("manifest.json", "prices.parquet", "splits.csv"):
                    (Path("data") / name).write_bytes(z.read(name))
            Path("strategy").mkdir()
            Path("strategy/params.json").write_text(json.dumps(PARAMS))
            with patch.dict("sys.modules", {"strategy.selection": SimpleNamespace(choose=fixed)}):
                main()
            save(Path("expected"), *simulate(example(), fixed))
            self.assertEqual(compare(Path("expected"), Path("out")), "H1")

    def test_raw_identity_scale_and_turnover(self):
        event = date(2026, 4, 17)
        events = {(event, "T"): 10}
        src = dict(
            SECID="TCSG", NUMTRADES=1, VOLUME=2, VALUE=200, OPEN=100, HIGH=100, LOW=100, CLOSE=100
        )
        row = dict(
            symbol="T",
            secid="TCSG",
            trade_date=START,
            kind="share",
            num_trades=1,
            traded=True,
            volume=2,
            volume_adj=20,
            split_factor=10,
            value_rub=200,
        )
        for key in ("open", "high", "low", "close"):
            row[key] = 100
            row[key + "_adj"] = 10
        check_bar(row, src, events)
        check_bar(dict(row, kind="GDR", trade_date=date(2024, 2, 15)), src, events)
        check_bar(dict(row, secid="T", trade_date=date(2024, 11, 28)), dict(src, SECID="T"), events)
        for change in (
            dict(trade_date=event),
            dict(kind="GDR"),
            dict(close_adj=100),
            dict(volume_adj=2),
            dict(close=90),
            dict(traded=False),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_bar(row | change, src, events)
        with self.assertRaisesRegex(ValueError, "turnover"):
            check_bar(dict(row, value_rub=1000), dict(src, VALUE=1000), events)

    def test_kit_allowlist_and_repetition(self):
        kit = self.root / "kit.zip"
        receipt = build_kit(kit)
        self.assertEqual(receipt, build_kit(kit))
        with zipfile.ZipFile(kit) as z:
            self.assertEqual(
                set(z.namelist()),
                {"market.py", "engine.py", "contract.py", "run.py", "PROTOCOL.md", "smoke.py"},
            )
            for name in z.namelist():
                self.assertEqual(z.read(name), (KIT / name).read_bytes())
        kit.write_bytes(b"keep")
        with self.assertRaisesRegex(ValueError, "different archive"):
            build_kit(kit)
        self.assertEqual(kit.read_bytes(), b"keep")

    def test_frozen_parameters(self):
        params = self.root / "params.json"
        params.write_text(json.dumps(PARAMS))
        check_params(params)
        for text in (
            json.dumps(dict(PARAMS, top=2)),
            json.dumps(dict(PARAMS, top=3.0)),
            '{"top":3,"top":3,"lookback":20,"rebalance":20}',
            " " * 1025,
        ):
            with self.subTest(text=text[:30]), self.assertRaises(ValueError):
                params.write_text(text)
                check_params(params)


class Ledger(unittest.TestCase):
    def test_hand_calculation(self):
        rows, result = simulate(example(), fixed)
        # One missing session, then 3 x 3300 or 7 x 1414 at 100. Only GMKN doubles
        # its units before rising by five per new share. The split creates no order.
        expected = []
        for book, names, n, fee in [
            ("strategy", SYMBOLS[:3], 3300, D("165")),
            ("baseline", SYMBOLS, 1414, D("70.7")),
        ]:
            for s in names:
                expected.append((date(2024, 4, 7), date(2024, 4, 9), book, s, n, 100, fee, fee))
        self.assertEqual(rows, expected)
        self.assertEqual(
            result["strategy"],
            dict(
                trades=3,
                gross_return=D(".033"),
                net_return=D(".03201"),
                turnover=D(".99"),
                commission=495,
                slippage=495,
                max_drawdown=D(".00099"),
            ),
        )
        self.assertEqual(
            result["baseline"],
            dict(
                trades=7,
                gross_return=D(".01414"),
                net_return=D(".0131502"),
                turnover=D(".9898"),
                commission=D("494.9"),
                slippage=D("494.9"),
                max_drawdown=D(".0009898"),
            ),
        )

    def test_future_shock_and_split(self):
        def replay(last):
            days = list(example())
            seen = []
            for i in range(len(days), 44):
                values = dict.fromkeys(SYMBOLS, D(100))
                values["GMKN"] = D(last)
                days.append(Day(START + timedelta(days=i), values, values, {}))

            def record(window, top):
                self.assertEqual(top, 3)
                with self.assertRaises(TypeError):
                    window["T"] = ()
                seen.append(dict(window))
                return SYMBOLS[:3] if window["GMKN"][-1] >= 50 else SYMBOLS[-3:]

            rows, _ = simulate(days, record)
            return rows, seen

        before, normal = replay(55)
        after, shocked = replay(1)
        self.assertEqual(normal[0], shocked[0])
        self.assertEqual(normal[0]["GMKN"], (D(100),) * 21)
        self.assertEqual(normal[1]["GMKN"][:3], (50, 50, 55))
        self.assertNotEqual(normal[1], shocked[1])
        self.assertEqual(before[:10], after[:10])
        self.assertNotEqual(before[10:], after[10:])
        self.assertIn(("GMKN", -6600), [(row[3], row[4]) for row in after[10:]])

    def test_calendar_bound_and_invalid_selections(self):
        self.assertEqual((MAX_FILLS, MAX_ROWS), (34, 476))
        vals = dict.fromkeys(SYMBOLS, D(100))
        dates = [Day(START + timedelta(days=i), vals, vals, {}) for i in range(COMMON_DAYS)]
        called = []

        def switch(_, n):
            called.append(n)
            return SYMBOLS[:n] if len(called) % 2 else SYMBOLS[-n:]

        trades, _ = simulate(dates, switch)
        self.assertEqual(len(called), 34)
        self.assertEqual(len({t[1] for t in trades}), 34)
        self.assertLessEqual(len(trades), MAX_ROWS)
        for picks in (["T"] * 3, ["T", "TATN", "TCSG"], ["T", "TATN"]):
            with self.assertRaisesRegex(ValueError, "distinct eligible"):
                simulate(example(), lambda _, n, picks=picks: picks)
        with self.assertRaisesRegex(ValueError, "no executed"):
            simulate(dates[: LOOKBACK + 1], switch)


class Comparison(Scratch):
    def setUp(self):
        super().setUp()
        self.a, self.b = self.root / "a", self.root / "b"
        for path in (self.a, self.b):
            save(path, *simulate(example(), fixed))
        self.csv = self.b / "trades.csv"
        self.json = self.b / "metrics.json"

    def test_match_and_refuse_stale_files(self):
        (self.b / "selection.py").write_text("raise RuntimeError('must never be loaded')")
        self.assertEqual(compare(self.a, self.b), "H1")
        with self.assertRaisesRegex(ValueError, "empty"):
            save(self.b, *simulate(example(), fixed))

    def test_order_fee_missing_and_bound(self):
        original = self.csv.read_text().splitlines()
        for change, pattern in [
            ([original[0], original[2], original[1], *original[3:]], "row 1: symbol"),
            (
                [original[0], original[1].replace("165.", "166.", 1), *original[2:]],
                "row 1: price or commission",
            ),
            (original[:-1], "row 10: missing"),
            ([original[0], original[1], *original[1:]], "row 2: duplicate"),
            ([",".join(reversed(COLUMNS)), *original[1:]], "header"),
            ([original[0]] + [original[1]] * (MAX_ROWS + 1), "row count"),
            (["0" * (CSV_LIMIT + 1)], "over"),
        ]:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                self.csv.write_text("\n".join(change))
                compare(self.a, self.b)

    def test_metric_schema_and_boundary(self):
        original = self.json.read_text()
        self.json.write_text(original.replace("0.00099", "0.00099001"))
        self.assertEqual(compare(self.a, self.b), "H1")
        for value in ("0.000990011", "NaN", "Infinity", "true", "null", "1e500", "-1", '"nan"'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.json.write_text(original.replace("0.00099", value))
                compare(self.a, self.b)
        for text in (
            original.replace('"trades": 3', '"trades": 3, "trades": 3'),
            original.replace('"trades": 3', '"trades": 2'),
            original.replace('"turnover"', '"extra"'),
            " " * (JSON_LIMIT + 1),
        ):
            with self.assertRaises(ValueError):
                self.json.write_text(text)
                compare(self.a, self.b)

    def test_classification_boundary(self):
        def outcome(gross, net):
            return observation(
                {
                    "baseline": {"gross_return": 0, "net_return": 0},
                    "strategy": {"gross_return": gross, "net_return": net},
                }
            )

        self.assertEqual(outcome(EPSILON, 2 * EPSILON), "neither")
        self.assertEqual(outcome(2 * EPSILON, EPSILON), "H2")
        self.assertEqual(outcome(2 * EPSILON, 2 * EPSILON), "H1")

    def test_agreement_must_survive_numeric_tolerance(self):
        # A tiny net edge crosses the frozen zero boundary, even though
        # the absolute metric differences are each within tolerance.
        original = self.json.read_text()
        for root, gross, net in (
            (self.a, "0.014140210", "0.013150210"),
            (self.b, "0.014140211", "0.013150211"),
        ):
            (root / "metrics.json").write_text(
                original.replace("0.033", gross).replace("0.03201", net)
            )
        with self.assertRaisesRegex(ValueError, "classification changed"):
            compare(self.a, self.b)
