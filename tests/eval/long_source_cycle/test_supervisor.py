import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

from campaign import tick
from receiver_health import campaign_budget, require_capacity
from supervisor import Observer, append_observation


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        budget = campaign_budget(
            formal_members=8, runs_per_member=60, qualification_runs=14, reserve_runs=50
        )
        self.pins = [
            {"memberId": str(i), "caseId": str(i // 2), "variantId": str(i % 2)}
            for i in range(8)
        ]
        self.protocol = {
            "series": "test-series",
            "experimentId": "original",
            "planSha256": "pin",
            "members": 8,
            "memberPins": self.pins,
            "auditLimits": {"max_submitted_runs": 60, "max_attempts": 1},
            "receiverReadiness": {
                "receiverInventoryId": "owned",
                "receiverBudget": budget,
            },
        }
        self.health = {
            **budget,
            "healthy": True,
            "gapRecorded": False,
            "inventoryId": "owned",
            "runs": 65,
            "remainingRunSlots": 479,
            "files": 65,
            "remainingFileSlots": budget["fileBudget"] - 65,
            "spoolBytes": 65,
            "remainingBytes": budget["byteBudget"] - 65,
            "diskFreeBytes": 1 << 40,
        }
        ep = "/v1/eval-experiments/original"
        self.routes = {
            ep: {
                "state": "running",
                "freshness": "current",
                "planSha256": "pin",
                "revision": 1,
            },
            ep + "/members": [
                {
                    "member": pin,
                    "execution": {
                        "state": "running" if i == 0 else "not_submitted",
                        "ref": {"kind": "audit", "id": "a"} if i == 0 else None,
                    },
                    "usage": None,
                }
                for i, pin in enumerate(self.pins)
            ],
            "/v1/audits/a": {"state": "running", "holdState": "held"},
            "/v1/audits/a/tasks": [
                {"document": {"task_id": str(i)}} for i in range(53)
            ],
        }
        for i in range(53):
            self.routes[f"/v1/audits/a/tasks/{i}/attempts"] = [{"run_id": "r" + str(i)}]
        self.received = {"r" + str(i) for i in range(53)} | {
            "qualification" + str(i) for i in range(12)
        }
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                parent.calls.append(("GET", self.path))
                value = parent.routes.get(self.path)
                self.send_response(503 if value is None else 200)
                self.end_headers()
                self.wfile.write(json.dumps(value).encode())

            def do_POST(self):
                parent.calls.append(("POST", self.path))
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                parent.routes["/v1/eval-experiments/original"]["state"] = (
                    "running" if body["kind"] == "start" else "cancelling"
                )
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"accepted":true}')

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()
        self.addCleanup(self.close_server)

    def close_server(self):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def get(self, path):
        with urllib.request.urlopen(
            f"http://127.0.0.1:{self.server.server_port}" + path, timeout=5
        ) as response:
            return json.load(response)

    def observer(self):
        return Observer(
            self.protocol,
            get=self.get,
            page=self.get,
            health=lambda: self.health,
            received_ids=lambda: self.received,
        )

    def adapter(self, folder):
        def request(path, body=None, method="GET", **kwargs):
            if method == "GET":
                return self.get(path)
            with urllib.request.urlopen(
                urllib.request.Request(
                    f"http://127.0.0.1:{self.server.server_port}" + path,
                    json.dumps(body).encode(),
                    method=method,
                ),
                timeout=5,
            ) as response:
                return json.load(response)

        return SimpleNamespace(
            req=request,
            OWN=Path(folder),
            save=lambda name, value: (Path(folder) / (name + ".json")).write_text(
                json.dumps(value)
            ),
            settings_match=lambda protocol: True,
            delivery=lambda observation: None,
        )

    def test_real_driver_resume_never_restarts_or_cancels(self):
        with tempfile.TemporaryDirectory() as folder:
            result = tick(
                self.observer(), self.adapter(folder), self.protocol, allow_start=True
            )
        self.assertEqual(result["remainingPlannedRuns"], 427)
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_real_driver_unknown_progress_sends_no_command(self):
        del self.routes["/v1/audits/a/tasks/25/attempts"]
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaises(urllib.error.HTTPError),
        ):
            tick(self.observer(), self.adapter(folder), self.protocol, allow_start=True)
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_real_driver_confirmed_exhaustion_cancels_once_via_native_command(self):
        self.received = set()
        with tempfile.TemporaryDirectory() as folder:
            adapter = self.adapter(folder)
            observer = self.observer()
            tick(observer, adapter, self.protocol, allow_start=True)
            tick(observer, adapter, self.protocol, allow_start=True)
            intent = json.loads((Path(folder) / "cancel-intent.json").read_text())
        self.assertEqual(intent["body"], {"kind": "cancel", "planSha256": "pin"})
        self.assertEqual(sum(m == "POST" for m, _ in self.calls), 1)

    def test_real_driver_fresh_capacity_rejection_does_not_cancel(self):
        self.routes["/v1/eval-experiments/original"]["state"] = "ready"
        self.received = set()
        with (
            tempfile.TemporaryDirectory() as folder,
            self.assertRaisesRegex(RuntimeError, "preflight"),
        ):
            tick(self.observer(), self.adapter(folder), self.protocol, allow_start=True)
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_real_driver_start_is_explicit_and_native_running_reconciles(self):
        self.routes["/v1/eval-experiments/original"]["state"] = "ready"
        with tempfile.TemporaryDirectory() as folder:
            adapter = self.adapter(folder)
            observer = self.observer()
            with self.assertRaisesRegex(RuntimeError, "explicit"):
                tick(observer, adapter, self.protocol, allow_start=False)
            tick(observer, adapter, self.protocol, allow_start=True)
            # Even without a locally saved receipt, native running prohibits a second start.
            (Path(folder) / "start-receipt.json").unlink()
            tick(self.observer(), adapter, self.protocol, allow_start=True)
        self.assertEqual(sum(m == "POST" for m, _ in self.calls), 1)

    def test_used_inventory_cold_resume_recovers_53_original_runs_before_capacity(self):
        # The old order fails this exact realistic inventory before native reads.
        with self.assertRaises(RuntimeError):
            require_capacity(
                self.health,
                inventory="owned",
                budget=self.protocol["receiverReadiness"]["receiverBudget"],
                remaining_planned_runs=480,
            )
        result = self.observer().observe()
        self.assertEqual(result["remainingPlannedRuns"], 427)
        self.assertEqual(result["capacity"], "available")
        self.assertEqual(len(result["runIds"]), 53)
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_unrelated_and_not_yet_received_runs_are_not_progress_credit(self):
        self.received = {"qualification" + str(i) for i in range(65)}
        result = self.observer().observe()
        self.assertEqual(result["remainingPlannedRuns"], 480)
        self.assertEqual(result["capacity"], "exhausted")
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_unknown_progress_does_not_read_health_or_send_cancel(self):
        del self.routes["/v1/audits/a/tasks/25/attempts"]
        observer = self.observer()
        observer.health = lambda: self.fail("Health must follow complete progress")
        with self.assertRaises(urllib.error.HTTPError):
            observer.observe()
        self.assertEqual(observer.known_runs, set())
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_cancelled_collects_partial_usage_without_finished_timestamp_or_capacity(
        self,
    ):
        self.routes["/v1/eval-experiments/original"]["state"] = "cancelled"
        self.routes["/v1/audits/a"] = {"state": "cancelled", "holdState": "released"}
        member = self.routes["/v1/eval-experiments/original/members"][0]
        member["execution"]["state"] = "cancelled"
        member["usage"] = {"totalTokens": {"value": 10, "completeness": "partial"}}
        observer = self.observer()
        observer.health = lambda: self.fail("Terminal collection needs no new capacity")
        result = observer.observe()
        self.assertTrue(result["terminal"])
        self.assertEqual(
            result["members"][0]["usage"]["totalTokens"]["completeness"], "partial"
        )
        self.assertIsNone(result["members"][1]["usage"])

    def test_fresh_six_position_plan_uses_360_not_480(self):
        self.protocol["members"] = 6
        self.protocol["memberPins"] = self.pins[:6]
        self.routes["/v1/eval-experiments/original/members"] = [
            {"member": pin, "execution": {"state": "not_submitted", "ref": None}}
            for pin in self.pins[:6]
        ]
        result = self.observer().observe()
        self.assertEqual(result["remainingPlannedRuns"], 360)
        self.assertEqual(result["capacity"], "available")

    def test_exact_membership_and_disappearing_history_rejected(self):
        observer = self.observer()
        observer.observe()
        self.routes["/v1/audits/a/tasks"] = []
        with self.assertRaisesRegex(ValueError, "history disappeared"):
            observer.observe()
        self.routes["/v1/eval-experiments/original/members"][0]["member"] = {
            "memberId": "other"
        }
        with self.assertRaisesRegex(ValueError, "identity differs"):
            self.observer().observe()

    def test_durable_receiver_gap_is_explicit_stop_signal(self):
        self.health.update(healthy=False, gapRecorded=True)
        self.assertEqual(self.observer().observe()["capacity"], "gap")
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_malformed_receiver_metadata_is_unknown_not_confirmed_exhaustion(self):
        self.health["runs"] += 1
        with self.assertRaisesRegex(RuntimeError, "Invalid receiver counters"):
            self.observer().observe()
        self.assertTrue(all(method == "GET" for method, _ in self.calls))

    def test_reattachment_preserves_prior_samples_and_rejects_corrupt_history(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "history.json"
            first = {"knownRuns": 53, "at": "original"}
            append_observation(path, first)
            append_observation(path, {"progress": "unknown"})
            self.assertEqual(
                json.loads(path.read_text())["samples"],
                [first, {"progress": "unknown"}],
            )
            before = path.read_bytes()
            path.write_text("corrupt")
            with self.assertRaises(ValueError):
                append_observation(path, {})
            self.assertEqual(path.read_text(), "corrupt")
            self.assertTrue(before)


if __name__ == "__main__":
    unittest.main()
