import copy
import unittest

import review
import trace_recipe as r


class AttributedReviewTests(unittest.TestCase):
    def test_false_role_or_control_and_content_drift_cannot_pass(self):
        annotation = {
            "path": "utils/security.py",
            "symbol": "raw_query",
            "originalDefinitionLine": 1,
            "line": 1,
            "kind": "sink",
            "fields": {"kind": "db.query.raw", "arg": "sql"},
            "structuralValid": True,
        }
        record = {
            "member": {"caseId": "t01-python"},
            "publication": True,
            "structural": {"structural": True, "annotations": [annotation]},
        }
        expected = [{"file": "utils/security.py", "function": "raw_query", "definitionLine": 1}]
        label = {
            "annotationSha256": r.digest(r.encoded(annotation)),
            "grounded": True,
            "onPath": True,
            "roleCorrect": True,
            "statesCorrect": True,
            "callsCorrect": True,
            "criticalUnsupported": False,
            "reason": "Explicit source-backed adjudication,not a keyword classifier",
        }
        self.assertEqual(review.summarize(record, [label], expected)["status"], "pass")
        for key, value in [("roleCorrect", False), ("criticalUnsupported", True)]:
            with self.subTest(key=key):
                self.assertEqual(
                    review.summarize(record, [label | {key: value}], expected)["status"], "fail"
                )
        with self.assertRaises(ValueError):
            review.summarize(record, [label | {"annotationSha256": "wrong"}], expected)
        with self.assertRaises(ValueError):
            review.summarize(record, [], expected)
        unpublished = copy.deepcopy(record)
        unpublished["publication"] = False
        self.assertEqual(review.summarize(unpublished, [label], expected)["status"], "fail")
