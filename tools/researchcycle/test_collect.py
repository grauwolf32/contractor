"""Collection properties over exact saved outputs, not quality scoring."""

import copy
import unittest
from pathlib import Path

from assignment import validate
from collect import align, assemble
from documents import MAX_BYTES, decode
from experiment import canonical, digest


def plan(purpose="selection", single=False):
    producers = [
        {
            "position": "left",
            "workflow": "producer@1",
            "contractDigest": "a" * 64,
            "role": "ordinary",
            "tokenAllowance": 100,
            "output": "result",
            "candidates": ["A", "B"] if single else ["A"],
        }
    ]
    if not single:
        producers.append(
            dict(producers[0], position="right", role="exception", candidates=["B"])
        )
    if purpose == "generation":
        for p in producers:
            p["candidates"] = []
    return {
        "schema": "research.assignment.v1",
        "id": "test",
        "projectId": "project",
        "source": {
            "ref": {"namespace": "input", "name": "source", "revision": "original"},
            "digest": "b" * 64,
        },
        "purpose": purpose,
        "reader": None,
        "mode": "concurrent",
        "deadline": 2000000000,
        "pollLimit": 20,
        "requestAttempts": 3,
        "tokenBudget": 300,
        "measurementReserve": 100 if purpose == "selection" else 0,
        "producers": producers,
        "observations": [],
        "checks": ["amount_99", "amount_100", "amount_101"]
        if purpose == "selection"
        else [],
        "selector": {
            "workflow": "select@1",
            "contractDigest": "c" * 64,
            "output": "decision",
        }
        if purpose == "selection"
        else None,
    }


def delivery(raw, slot):
    return {
        "raw": raw,
        "digest": digest(raw),
        "runId": "run-" + slot,
        "revision": "exact-" + slot,
    }


def forecast(p, values, rule, local_id="candidate"):
    return {
        "schema": "research.forecast.v1",
        "assignment": p["id"],
        "snapshot": p["source"]["digest"],
        "candidates": [
            {
                "id": local_id,
                "rule": rule,
                "predictions": [
                    {"id": k, "value": v}
                    for k, v in zip(p["checks"], values, strict=True)
                ],
            }
        ],
    }


class CollectTest(unittest.TestCase):
    def test_saved_replay(self):
        fixture = decode(
            (Path(__file__).parent / "testdata/parallel-replay.json").read_bytes()
        )
        p = validate(fixture["plan"])
        deliveries = {
            k: delivery(canonical(v), k) for k, v in fixture["outputs"].items()
        }
        raw, lineage = assemble(p, deliveries)
        self.assertEqual(raw, canonical(fixture["expected"]))
        self.assertEqual(lineage, fixture["lineage"])

    def test_orders_and_single_producer_have_identical_proposals(self):
        p = validate(plan())
        a = forecast(p, [0, 1, 1], ">=100")
        b = forecast(p, [0, 0, 1], ">100")
        expected = None
        for reverse in (False, True):
            b["candidates"][0]["predictions"].reverse()
            rows = [
                ("left", delivery(canonical(a), "left")),
                ("right", delivery(canonical(b), "right")),
            ]
            if reverse:
                rows.reverse()
            raw, lineage = assemble(p, dict(rows))
            if expected is not None:
                self.assertEqual(raw, expected)
            expected = raw
            self.assertEqual([r["position"] for r in lineage], ["A", "B"])
        one = validate(plan(single=True))
        a["candidates"].extend(b["candidates"])
        a["candidates"][1]["id"] = "different-local-id"
        self.assertEqual(
            assemble(one, {"left": delivery(canonical(a), "left")})[0], expected
        )
        self.assertEqual(decode(expected)["checks"][1]["predictions"], [1, 0])

    def test_duplicate_rules_differ_from_equal_forecasts(self):
        p = plan()
        a = forecast(p, [0, 1, 1], ">=100")
        b = forecast(p, [0, 1, 1], ">=100")
        self.assertIsNone(
            assemble(
                p,
                {
                    "left": delivery(canonical(a), "left"),
                    "right": delivery(canonical(b), "right"),
                },
            )[0]
        )
        b["candidates"][0]["rule"] = "different outside the offered menu"
        self.assertIsNotNone(
            assemble(
                p,
                {
                    "left": delivery(canonical(a), "left"),
                    "right": delivery(canonical(b), "right"),
                },
            )[0]
        )
        for mutate in (
            lambda d: d.update(snapshot="c" * 64),
            lambda d: d["candidates"][0]["predictions"].pop(),
            lambda d: d["candidates"][0]["predictions"].append(
                d["candidates"][0]["predictions"][0]
            ),
            lambda d: d["candidates"][0]["predictions"][0].update(value=True),
        ):
            invalid = copy.deepcopy(b)
            mutate(invalid)
            with self.assertRaises(ValueError):
                assemble(
                    p,
                    {
                        "left": delivery(canonical(a), "left"),
                        "right": delivery(canonical(invalid), "right"),
                    },
                )

    def test_lists_preserve_repeated_ids_empty_and_source_ranges(self):
        p = validate(plan("generation"))
        a = [{"id": "H1"}, {"id": "H2"}]
        b = [{"id": "H2"}, {"id": "H3"}, {"id": "H3"}]
        deliveries = {
            "right": delivery(canonical(b), "right"),
            "left": delivery(canonical(a), "left"),
        }
        raw, lineage = assemble(p, deliveries)
        self.assertEqual(decode(raw, 65536), a + b)
        self.assertEqual([(r["start"], r["count"]) for r in lineage], [(0, 2), (2, 3)])
        self.assertEqual(assemble(p, deliveries), (raw, lineage))
        deliveries["left"] = delivery(b"[]", "left")
        self.assertEqual(decode(assemble(p, deliveries)[0]), b)
        del deliveries["right"]
        with self.assertRaises(ValueError):
            assemble(p, deliveries)
        maximum = canonical(["x" * (MAX_BYTES - 4)])
        raw, _ = assemble(p, {key: delivery(maximum, key) for key in ("left", "right")})
        self.assertLessEqual(len(raw), 65536)
        with self.assertRaises(ValueError):
            assemble(
                p,
                {
                    "left": delivery(maximum + b" ", "left"),
                    "right": delivery(b"[]", "right"),
                },
            )

    def test_generation_preserves_number_tokens_and_item_boundaries(self):
        p = plan("generation")
        left = (
            b' [\n 9007199254740993.0,\r\n {"data":[1e-500,\n-0.00,1E+400],'
            b'"text":"a,]\\nb"} ] \t'
        )
        right = b"[0.10000000000000001,9007199254740993.0]"
        raw, lineage = assemble(
            p, {"left": delivery(left, "left"), "right": delivery(right, "right")}
        )
        self.assertEqual(
            raw,
            b'[9007199254740993.0,\n{"data":[1e-500,-0.00,1E+400],"text":"a,]\\nb"},'
            b"\n0.10000000000000001,\n9007199254740993.0]",
        )
        self.assertEqual([row["count"] for row in lineage], [2, 2])

    def test_invalid_generation_array_cannot_be_spliced(self):
        p = plan("generation", single=True)
        for raw in (
            b"{}",
            b"[,1]",
            b"[1,]",
            b"[0 1]",
            b"[1,,2]",
            b"[1] []",
            b'[{"a":1,"a":2}]',
            b"[NaN]",
            b"[-Infinity]",
            b"[Infinity]",
            b'["bad\nstring"]',
            b'["\xff"]',
            b"[1]\v",
            b"[]" + b" " * MAX_BYTES,
        ):
            with self.subTest(raw=raw[:32]), self.assertRaises(ValueError):
                assemble(p, {"left": delivery(raw, "left")})

    def test_generation_utf8_and_combined_bound(self):
        p = plan("generation")
        source = ('["' + "я" * 12000 + '"]').encode()
        raw, _ = assemble(p, {k: delivery(source, k) for k in ("left", "right")})
        self.assertEqual(raw, source[:-1] + b",\n" + source[1:])
        dense = b"[" + b"1," * 12000 + b"1]"
        with self.assertRaisesRegex(ValueError, "combined list byte limit"):
            assemble(p, {k: delivery(dense, k) for k in ("left", "right")})

    def test_alignment_is_strict_and_keeps_zero(self):
        self.assertEqual(
            align(
                ["a", "b"],
                [{"id": "b", "value": 2}, {"id": "a", "value": 0}],
                [{"id": "a", "value": 7}, {"id": "b", "value": 8}],
            ),
            [[0, 7], [2, 8]],
        )
        for bad in ([], [{"id": "a", "value": 0}] * 2, [{"id": "z", "value": 1}]):
            with self.assertRaises(ValueError):
                align(["a"], bad, [{"id": "a", "value": 0}])

    def test_allowance_is_not_reserved_twice(self):
        p = plan()
        p["tokenBudget"] = 299
        with self.assertRaises(ValueError):
            validate(p)
        for key, value in [
            ("requestAttempts", 4),
            ("pollLimit", 0),
            ("deadline", True),
        ]:
            p = plan()
            p[key] = value
            with self.assertRaises(ValueError):
                validate(p)

    def test_strict_plan_before_any_submission(self):
        for purpose in ("selection", "generation"):
            for field in ("checks", "observations"):
                for invalid in ({}, None, False):
                    p = plan(purpose)
                    p[field] = invalid
                    with self.assertRaises(ValueError):
                        validate(p)
        for field in ("workflow", "contractDigest", "output"):
            p = plan()
            p["selector"][field] = None
            with self.assertRaises(ValueError):
                validate(p)
