"""Current API provider regressions against the real patched client and observer."""

import unittest
import httpx

from playground_evals.adapters.base import Collection, Intent, Receipt, result_record
from playground_evals.adapters.contractor import ContractorAdapter
from playground_evals.adapters.contractor_usage import execution_time
from playground_evals.contractor_v2 import ContractorV2Client
from playground_evals.errors import ContractorError


def receipt(kind):
    return Receipt(Intent("contractor@1", "demo", "fixture", "fixture", b"{}"), "accepted", ({"provider": "contractor@1", "connection_id": "demo", "kind": kind, "id": kind + "-fixture"},))


def task(name):
    return {"document": {"audit_id": "audit-fixture", "task_id": name}, "attempts": 1}


class CurrentAPIProviderTest(unittest.TestCase):
    def test_offsets_normalize_and_naive_or_malformed_do_not(self):
        self.assertEqual(execution_time("2026-12-10T04:00:00.123456+03:00"), "2026-12-10T01:00:00.123456Z")
        self.assertEqual(execution_time("2026-12-09T20:00:00-05:00"), "2026-12-10T01:00:00Z")
        for value in [None, "2026-12-10T01:00:00", "not-a-date", "2026-12-10T01:00:00+99:00"]:
            self.assertIsNone(execution_time(value))

    def client(self, *, run_released=True, audit_released=True, tasks=None, naive=False, fractional=False):
        calls = []
        def respond(request):
            path = request.url.path
            calls.append(path)
            if path == "/v1/audits/audit-fixture":
                value = {"auditId": "audit-fixture", "state": "completed", "holdState": "released" if audit_released else "held", "createdAt": "2026-12-10T04:00:00+03:00", "finishedAt": "2026-12-10T04:01:00.123456+03:00" if fractional else "2026-12-10T04:01:00+03:00"}
            elif path == "/v1/audits/audit-fixture/tasks":
                if tasks is not None:
                    value = {"items": tasks, "page": {"hasMore": False}}
                elif request.url.params.get("cursor"):
                    value = {"items": [task("task-b")], "page": {"hasMore": False}}
                else:
                    value = {"items": [task("task-a")], "page": {"hasMore": True, "nextCursor": "second"}}
            elif path.endswith("/attempts"):
                value = {"items": [{"execution_id": "execution-fixture", "run_id": "run-fixture"}], "page": {"hasMore": False}}
            elif path == "/v1/runs/run-fixture":
                value = {"runId": "run-fixture", "state": "succeeded", "deletable": run_released, "createdAt": "2026-12-10T04:00:00+03:00", "finishedAt": "2026-12-10T04:01:00" if naive else "2026-12-10T04:01:00.123456+03:00" if fractional else "2026-12-10T04:01:00+03:00", "attempts": [{"stageExecutionId": "stage-fixture", "metrics": {"reportsComplete": True, "truncated": False, "modelCalls": 4, "inputTokens": 90, "outputTokens": 10, "totalTokens": 100, "toolCalls": 3, "toolFailures": 0}}]}
            else:
                self.fail("Unexpected API path: " + path)
            return httpx.Response(200, json=value, headers={"ETag": '"1"'})
        return ContractorV2Client("http://fixture", "test-token", transport=httpx.MockTransport(respond)), calls

    def test_current_tasks_pages_and_shared_batch_run_are_counted_once(self):
        client, calls = self.client()
        with client:
            observed = ContractorAdapter(client, "demo").observe(receipt("audit"), member_id="a" * 64)
        self.assertEqual(observed.execution["state"], "succeeded")
        self.assertEqual(observed.execution["finished_at"], "2026-12-10T01:01:00Z")
        self.assertEqual(len(observed.execution["refs"]), 2)
        self.assertEqual(calls.count("/v1/runs/run-fixture"), 1)
        self.assertEqual(calls.count("/v1/audits/audit-fixture/tasks"), 2)
        self.assertEqual(observed.usage["total_tokens"]["value"], 100)
        self.assertEqual(observed.usage["total_tokens"]["completeness"], "complete")

    def test_native_terminal_waits_for_release_and_naive_end_is_unknown(self):
        for kind in ["run", "audit"]:
            client, _ = self.client(run_released=False, audit_released=False)
            with client:
                observed = ContractorAdapter(client, "demo").observe(receipt(kind), member_id="b" * 64)
            self.assertEqual(observed.execution["state"], "running")
            self.assertIsNone(observed.execution["finished_at"])
        client, _ = self.client(naive=True)
        with client:
            observed = ContractorAdapter(client, "demo").observe(receipt("run"), member_id="c" * 64)
        self.assertEqual(observed.execution["state"], "unknown")

    def test_fractional_native_intervals_pass_the_complete_result_boundary(self):
        for kind in ["run", "audit"]:
            client, _ = self.client(fractional=True)
            with client:
                observed = ContractorAdapter(client, "demo").observe(receipt(kind), member_id="d" * 64)
            self.assertEqual(observed.execution["finished_at"], "2026-12-10T01:01:00.123456Z")
            self.assertIsNone(observed.usage["wall_ms"]["value"])
            self.assertEqual(observed.usage["wall_ms"]["completeness"], "unavailable")
            self.assertIn("not exactly representable", observed.usage["wall_ms"]["scope"]["missing"][0])
            record = result_record(experiment_id="provider-fixture", member_id="d" * 64, plan_sha256="sha256:" + "e" * 64, observed_at="2026-12-10T01:02:00Z", observation=observed, collection=Collection())
            self.assertEqual(record.data["execution"]["state"], "succeeded")
            self.assertEqual(record.data["usage"]["total_tokens"]["value"], 100)

    def test_current_task_bounds_and_identity_reject_before_guessing(self):
        for rows in [[task(str(n)) for n in range(18)], [task("same"), task("same")], [{"document": {"audit_id": "foreign", "task_id": "a"}, "attempts": 1}], [{"document": {"audit_id": "audit-fixture", "task_id": "a"}, "attempts": []}]]:
            client, calls = self.client(tasks=rows)
            with client, self.assertRaises(ContractorError):
                client.list_audit_items("audit-fixture")
            self.assertNotIn("/v1/runs/run-fixture", calls)


if __name__ == "__main__":
    unittest.main()
