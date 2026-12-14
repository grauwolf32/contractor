"""One strict alignment for the real forecast adapter and measurement vectors."""

import unittest

from collect import align, assemble
from documents import decode
from experiment import canonical
from test_collect import delivery, forecast, plan


class AlignmentTest(unittest.TestCase):
    def test_measurement_tables_reuse_the_forecast_alignment(self):
        keys = [f"sample_{i}" for i in range(16)]
        measured = [{"id": k, "value": i} for i, k in enumerate(keys)]
        predicted = [{"id": k, "value": 2 * i} for i, k in enumerate(keys)]
        expected = [[i, 2 * i] for i in range(16)]
        self.assertEqual(align(keys, measured[::-1], predicted), expected)
        self.assertEqual(align(keys, measured, predicted[::-1]), expected)
        self.assertEqual(expected[0], [0, 0])
        for bad_keys in (keys + ["extra"], keys + [keys[0]], [True], [""]):
            with self.assertRaises(ValueError):
                align(bad_keys, measured, predicted)
        for rows in (
            measured[:-1],
            measured + [measured[0]],
            [dict(measured[0], id="foreign")] + measured[1:],
            [dict(measured[0], unexpected=True)] + measured[1:],
        ):
            with self.assertRaises(ValueError):
                align(keys, rows, predicted)

    def test_maximum_history_and_menu_have_separate_alignment_domains(self):
        p = plan()
        p["checks"] = [f"check_{i}" for i in range(16)]
        p["observations"] = [{"id": f"observed_{i}", "observed": i} for i in range(8)]
        left = forecast(p, [0] * 16, "left rule")
        right = forecast(p, [1] * 16, "right rule")
        for doc in (left, right):
            doc["candidates"][0]["predictions"].extend(
                {"id": r["id"], "value": r["observed"]} for r in p["observations"]
            )
        deliveries = {
            "left": delivery(canonical(left), "left"),
            "right": delivery(canonical(right), "right"),
        }
        raw, _ = assemble(p, deliveries)
        self.assertEqual(len(decode(raw)["observations"]), 8)
        self.assertEqual(len(decode(raw)["checks"]), 16)
        for doc in (left, right):
            doc["candidates"][0]["predictions"].reverse()
        self.assertEqual(
            assemble(
                p,
                {
                    "right": delivery(canonical(right), "right"),
                    "left": delivery(canonical(left), "left"),
                },
            )[0],
            raw,
        )
        left["snapshot"] = "stale"
        with self.assertRaises(ValueError):
            assemble(
                p,
                {
                    "left": delivery(canonical(left), "left"),
                    "right": deliveries["right"],
                },
            )
