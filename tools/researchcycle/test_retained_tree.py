"""Paired regressions for G21 delivery, distinct behavioral rules and refusal."""

import unittest
from itertools import product

from retained_tree import delivery, predict, prepare, scenarios


def fixture():
    doc = {
        "id": 1,
        "k": 5,
        "points": list(product(range(3, 8), (0, 1))),
        "examples": [],
    }
    doc["questions"] = doc["points"][4:] + doc["points"][:4]
    data = {"root": "H1@1", "tree": {}, "runs": []}
    for run, branch in (("x", "amount"), ("y", "membership")):
        data["runs"].append(
            {
                "id": run,
                "branch": branch,
                "state": "succeeded",
                "disposition": "accepted-result",
            }
        )
    for n, parent, run in [
        (1, None, None),
        (2, 1, "x"),
        (3, 2, "x"),
        (4, 1, "y"),
        (5, 4, "y"),
    ]:
        data["tree"][f"H{n}@1"] = {
            "alias": "same" if n in (2, 4) else str(n),
            "producer": run,
            "branch": "amount" if run == "x" else "membership",
            "parent": f"H{parent}@1" if parent else None,
        }
    return doc, data, {"H2@1": "ge", "H3@1": "gt", "H4@1": None, "H5@1": "cuts/6/6"}


class RetentionTest(unittest.TestCase):
    def test_equal_names_are_local_and_identical_predictions_collapse(self):
        doc, data, labels = fixture()
        leaves, _ = prepare(doc, data, labels)
        self.assertEqual(list(leaves.values()), [["H3@1", "H5@1"]])
        pool, _ = prepare(doc, data, labels, parents=True)
        self.assertEqual(list(pool.values()), [["H2@1"], ["H3@1", "H5@1"]])
        with self.assertRaises(ValueError):
            prepare(doc, data, {"H3@1": "gt"})

    def test_stale_cycle_unlinked_or_foreign(self):
        for parent in ("H1@2", "H3@1", None, "H4@1"):
            _, data, _ = fixture()
            data["tree"]["H2@1"]["parent"] = parent
            with self.assertRaises(ValueError):
                delivery(data)

    def test_missing_failed_empty_and_recovery(self):
        doc, data, labels = fixture()
        for key in ("H4@1", "H5@1"):
            del data["tree"][key], labels[key]
        for expected in ("empty", "failed", "missing"):
            self.assertEqual(delivery(data)["membership"], expected)
            row = next(scenarios(doc, data, labels))
            self.assertEqual(row["guard"]["hit"], expected == "empty")
            self.assertEqual(row["restore"]["recovered"], 0)
            if expected == "empty":
                data["runs"][1]["state"] = "failed"
            elif expected == "failed":
                data["runs"].pop()

    def test_true_in_parent_outside_pool_and_paid_restore(self):
        rows = list(scenarios(*fixture()))
        self.assertEqual(len(rows), 36)
        for row in rows:
            self.assertLessEqual(row["restore"]["actions"], 4)
            self.assertEqual(row["restore"]["recovered"], int(bool(row["hide"])))
            if row["rule"] == "ge":
                self.assertTrue(row["restore"]["hit"])
                self.assertFalse(row["leaves"]["hit"])
            if row["rule"] == "member":
                self.assertFalse(row["parents"]["covered"])
                self.assertFalse(row["parents"]["hit"])

    def test_unknown_threshold_and_out_of_catalog_truth(self):
        doc, data, labels = fixture()
        labels["H2@1"] = None
        pool, _ = prepare(doc, data, labels, parents=True)
        self.assertEqual(len(pool), 1)
        from retained_tree import run

        target = tuple(predict("never", doc["k"], p) for p in doc["points"])
        z = run(
            doc, {"parents": (pool, delivery(data))}, target, "parents", exhaust=True
        )
        self.assertTrue(z["omit"])
        self.assertFalse(z["covered"])
        self.assertGreater(z["actions"], 1)
