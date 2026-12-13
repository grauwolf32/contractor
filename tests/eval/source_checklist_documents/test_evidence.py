import unittest
from evidence import assertion_rows


class AcceptedBatchProjection(unittest.TestCase):
    def setUp(self):
        self.statements = [(str(i), "Statement " + str(i)) for i in range(6)]
        self.hypotheses = [{"document": {"id": "h-" + str(i), "revision": 1, "statement": statement}}
                           for i, (_, statement) in enumerate(self.statements)]
        package = {"items": [
            {"origin": {"task_id": "task-b"}, "verdict": "refuted"},
            {"origin": {"task_id": "task-a"}, "verdict": "supported"},
        ]}
        self.tasks = [{
            "document": {"task_id": identity, "hypothesis": {"id": "h-" + statement[-1], "revision": 1}, "inputs": {}},
            "state": "settled", "collectedResult": package,
        } for identity, statement in [("task-a", "Statement 0"), ("task-b", "Statement 1")]]

    def test_shared_package_is_selected_by_origin(self):
        rows = assertion_rows(self.tasks, self.hypotheses, self.statements)
        self.assertEqual([x["result"]["verdict"] for x in rows], ["supported", "refuted"])

    def test_foreign_or_duplicate_result_cannot_be_scored(self):
        package = self.tasks[0]["collectedResult"]
        package["items"] = [package["items"][0]]
        with self.assertRaises(ValueError):
            assertion_rows(self.tasks, self.hypotheses, self.statements)
        package["items"] *= 2
        with self.assertRaises(ValueError):
            assertion_rows(self.tasks[1:], self.hypotheses, self.statements)

    def test_technical_gap_stays_without_a_judgment(self):
        del self.tasks[0]["collectedResult"]
        self.tasks[0]["gap_code"] = "worker_output_limit_exceeded"
        row = assertion_rows(self.tasks[:1], self.hypotheses, self.statements)[0]
        self.assertIsNone(row["result"])
        self.assertEqual(row["technicalGap"], "worker_output_limit_exceeded")
