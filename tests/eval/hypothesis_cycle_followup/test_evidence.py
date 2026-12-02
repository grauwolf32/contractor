import copy
import unittest

from evidence import review_evidence, trace_coverage


class EvidenceTests(unittest.TestCase):
    def test_failed_check_keeps_target_and_separates_reference_policy(self):
        task = {
            "ordinal": 1,
            "state": "failed",
            "gap_code": "worker_budget_exhausted",
            "document": {
                "task_id": "t1",
                "workflow": "check",
                "inputs": {},
                "hypothesis": {"id": "h1", "revision": 2},
            },
        }
        finding = {
            "findingId": "f1",
            "firstReceiptId": "r1",
            "claim": {"title": "Observation"},
        }
        result = review_evidence([task], [], [finding], "sha256:policy")
        self.assertEqual(
            result["events"][0]["assignedHypothesis"], {"id": "h1", "revision": 2}
        )
        self.assertFalse(result["events"][0]["referencePolicyAvailableToCheck"])
        self.assertEqual(result["events"][0]["results"], [])
        self.assertEqual(result["findings"][0], finding)
        task["document"]["inputs"]["material"] = {"digest": "sha256:policy"}
        self.assertTrue(
            review_evidence([task], [], [], "sha256:policy")["events"][0][
                "referencePolicyAvailableToCheck"
            ]
        )

    def test_trace_success_requires_received_counts_and_native_loss_free_reports(self):
        run = {
            "attempts": [
                {
                    "metrics": {
                        "modelCalls": 1,
                        "reportsComplete": True,
                        "truncated": False,
                    },
                    "toolCallsByAgent": {
                        "worker": {
                            "items": [{}],
                            "complete": True,
                            "detailTruncated": False,
                        }
                    },
                    "collectedRuntimeDiagnostics": [
                        {
                            "status": "available",
                            "complete": True,
                            "adapters": [
                                {
                                    "ref": "otlp-http@1",
                                    "flushSucceeded": True,
                                    "droppedSpans": {"nonRetryable": "0"},
                                }
                            ],
                        }
                    ],
                }
            ]
        }
        spans = [
            {"traceId": "trace", "spanId": str(i), "name": name}
            for i, name in enumerate(
                ["contractor.worker.model", "contractor.worker.tool"]
            )
        ]
        self.assertTrue(trace_coverage(run, spans + spans)["complete"])
        self.assertFalse(trace_coverage(run, spans[:1])["complete"])
        for change in ("loss", "missing", "truncated"):
            changed = copy.deepcopy(run)
            attempt = changed["attempts"][0]
            if change == "loss":
                attempt["collectedRuntimeDiagnostics"][0]["adapters"][0][
                    "droppedSpans"
                ]["nonRetryable"] = "1"
            elif change == "missing":
                attempt["collectedRuntimeDiagnostics"] = []
            else:
                attempt["metrics"]["truncated"] = True
            self.assertFalse(trace_coverage(changed, spans)["complete"])

    def test_receipt_links_do_not_repeat_claims_or_storage_metadata(self):
        source = {
            "receiptId": "r1",
            "proposal": {"digest": "sha256:proposal"},
            "origin": {
                "runId": "run1",
                "audit": {"taskId": "t1", "hypothesis": {"id": "h1", "revision": 1}},
            },
            "document": {"description": "duplicated claim" * 20000},
        }
        finding = {
            "findingId": "f1",
            "claim": {"description": "Actual claim"},
            "collectedSources": [source],
        }
        result = review_evidence([], [], [finding], "policy")["findings"][0]
        self.assertEqual(result["claim"], finding["claim"])
        self.assertEqual(result["collectedSources"][0]["taskId"], "t1")
        self.assertEqual(result["collectedSources"][0]["hypothesis"]["id"], "h1")
        self.assertEqual(
            result["collectedSources"][0]["proposalDigest"], "sha256:proposal"
        )
        self.assertNotIn("document", result["collectedSources"][0])


if __name__ == "__main__":
    unittest.main()
