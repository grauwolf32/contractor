"""Frozen submission/reconciliation and bounded closure without a live model."""

import copy
import tempfile
import unittest
from pathlib import Path

from assignment import Assignment, HTTPFailure
from documents import decode
from experiment import canonical
from test_collect import plan


class Transport:
    def __init__(self):
        self.created = {}
        self.posts = []
        self.cancelled = []
        self.lost = False
        self.stall = False
        self.outputs = {}
        self.artifacts = {}
        self.clock = 1

    def request(self, method, path, body, headers, limit, timeout):
        if method == "POST" and path.endswith("/runs"):
            request = decode(body)
            key = headers["Idempotency-Key"]
            self.posts.append(key)
            if key not in self.created:
                position = request["labels"]["research-position"]
                self.created[key] = {
                    "runId": "run_" + position,
                    "projectId": "project",
                    "workflow": request["workflow"],
                    "labels": request["labels"],
                    "state": "running" if self.stall else "succeeded",
                    "createdAt": "created",
                    "startedAt": "started",
                    "finishedAt": "finished",
                    "attempts": [
                        {
                            "stageExecutionId": "attempt_" + position,
                            "state": "succeeded",
                            "metrics": {
                                "reportsComplete": True,
                                "totalTokens": 20,
                                "modelCalls": 2,
                            },
                        }
                    ],
                    "outputs": {
                        "result": {
                            "namespace": "producer",
                            "name": "result",
                            "revision": "exact_" + position,
                        }
                    },
                }
                self.outputs["run_" + position] = canonical(
                    [{"id": "shared", "position": position}]
                )
            if self.lost:
                self.lost = False
                raise HTTPFailure(0)
            return canonical(self.created[key]), {}
        if method == "GET" and path.endswith("/llm-cost"):
            return canonical(
                {"amount": None, "coverage": "unavailable", "unknownReports": "1"}
            ), {}
        if method == "POST" and path.endswith("/cancel"):
            run = path.split("/")[3]
            self.cancelled.append(run)
            for row in self.created.values():
                if row["runId"] == run:
                    row["state"] = "cancelled"
            return canonical({"state": "cancelled"}), {}
        if method == "GET" and "/artifacts/" not in path:
            run = path.split("/")[3]
            return canonical(
                next(r for r in self.created.values() if r["runId"] == run)
            ), {}
        if method == "PUT":
            if path in self.artifacts:
                raise HTTPFailure(409)
            self.artifacts[path] = body
            return canonical(
                {
                    "artifact": {
                        "namespace": "research",
                        "name": path.split("/")[-1],
                        "revision": "collected",
                    }
                }
            ), {}
        base = path.split("?")[0]
        if "/runs/" in path:
            run = path.split("/")[3]
            raw = self.outputs[run]
            revision = "exact_" + run.removeprefix("run_")
            ref = {"namespace": "producer", "name": "result", "revision": revision}
        else:
            raw = self.artifacts[base.removesuffix("/metadata")]
            ref = {
                "namespace": "research",
                "name": base.removesuffix("/metadata").split("/")[-1],
                "revision": "collected",
            }
        media = "text/markdown" if "/runs/run_reader/" in path else "application/json"
        if "/metadata?" in path or path.endswith("/metadata"):
            return canonical(
                {"artifact": ref, "mediaType": media, "size": len(raw)}
            ), {}
        return raw, {"Content-Type": media}


class AssignmentTest(unittest.TestCase):
    def create(self, p=None):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        api = Transport()
        p = p or plan("generation")
        job = Assignment(
            p,
            Path(temp.name),
            api,
            now=lambda: api.clock,
            sleep=lambda duration: setattr(api, "clock", api.clock + duration),
        )
        # The real process test separately verifies public preflight and native limits.
        job.log["preflight"] = True
        original_submit = job.submit

        def submit(position, selection, ref):
            original_submit(position, selection, ref)
            job.log["runs"][position]["sourceVerified"] = True

        job.submit = submit
        job.save()
        return job, api

    def test_lost_reply_and_reentry_do_not_duplicate_runs_or_lists(self):
        job, api = self.create()
        api.lost = True
        result = job.run()
        self.assertEqual(result["state"], "complete", result)
        self.assertEqual(len(api.created), 2)
        self.assertEqual(len(api.posts), 3)
        self.assertEqual(len(result["lineage"]), 2)
        self.assertEqual(
            [
                r["attempts"][0]["metrics"]["totalTokens"]
                for r in result["runs"].values()
            ],
            [20, 20],
        )
        again = Assignment(
            job.plan, job.directory, api, now=lambda: api.clock, sleep=lambda _: None
        )
        self.assertEqual(again.run(), result)
        self.assertEqual(len(api.posts), 3)
        changed = copy.deepcopy(job.plan)
        changed["mode"] = "serial"
        with self.assertRaises(ValueError):
            Assignment(changed, job.directory, api)

    def test_bound_closes_owned_sibling_and_rejects_late_output(self):
        p = plan("generation")
        p["pollLimit"] = 1
        job, api = self.create(p)
        api.stall = True
        result = job.run()
        self.assertEqual(result["state"], "failed")
        self.assertEqual(set(api.cancelled), {"run_left", "run_right"})
        self.assertEqual(result["unresolved"], [])
        self.assertNotIn("collected", result)
        for row in api.created.values():
            row["state"] = "succeeded"
        self.assertEqual(job.run()["state"], "failed")
        self.assertNotIn("collected", job.log)

    def test_serial_dispatch_does_not_send_second_before_first_closes(self):
        p = plan("generation")
        p["mode"] = "serial"
        p["pollLimit"] = 1
        job, api = self.create(p)
        api.stall = True
        job.run()
        self.assertEqual(list(api.created), ["test-left"])
        self.assertEqual(api.cancelled, ["run_left"])

    def test_missing_and_oversized_delivery_fail_before_publication(self):
        for mode in ("missing", "large", "charge"):
            job, api = self.create()
            original = api.request

            def request(
                method,
                path,
                body,
                headers,
                limit,
                timeout,
                mode=mode,
                original=original,
            ):
                raw, head = original(method, path, body, headers, limit, timeout)
                if method == "GET" and "/v1/runs/run_left" == path:
                    status = decode(raw)
                    if mode == "missing":
                        status["outputs"] = {}
                    if mode == "charge":
                        status["attempts"][0]["metrics"]["totalTokens"] = 101
                    raw = canonical(status)
                if mode == "large" and method == "GET" and "/metadata?" in path:
                    status = decode(raw)
                    status["size"] = 32769
                    raw = canonical(status)
                return raw, head

            api.request = request
            self.assertEqual(job.run()["state"], "failed")
            self.assertNotIn("collected", job.log)

    def test_expired_unknown_submission_remains_recoverable_without_new_dispatch(self):
        p = plan("generation")
        p["deadline"] = 1
        job, api = self.create(p)
        job.log["pending"] = {
            "left": {"key": "test-left", "request": {"immutable": "request"}}
        }
        self.assertEqual(job.run()["state"], "failed")
        self.assertEqual(api.posts, [])
        self.assertEqual(job.log["pending"]["left"]["key"], "test-left")

    def reader(self):
        p = plan("generation")
        p["reader"] = {
            "workflow": "reader@1",
            "contractDigest": "d" * 64,
            "tokenAllowance": 100,
            "output": "result",
        }
        return self.create(p)

    def test_reader_reuses_collected_pin_and_has_separate_accounting(self):
        job, api = self.reader()
        original = api.request
        lost = False

        def request(method, path, body, headers, limit, timeout):
            nonlocal lost
            if (
                method == "POST"
                and headers.get("Idempotency-Key") == "test-reader"
                and not lost
            ):
                api.lost = lost = True
            return original(method, path, body, headers, limit, timeout)

        api.request = request
        result = job.run()
        self.assertEqual(result["state"], "complete", result)
        self.assertEqual(result["collectionState"], "complete")
        self.assertEqual(result["consumerState"], "complete")
        reader = result["runs"]["reader"]
        self.assertEqual(
            reader["request"]["artifacts"], {"collected": result["collected"]["ref"]}
        )
        self.assertEqual(reader["request"]["parameters"], {})
        self.assertEqual(reader["attempts"][0]["metrics"]["totalTokens"], 20)
        self.assertEqual(
            api.posts, ["test-left", "test-right", "test-reader", "test-reader"]
        )
        self.assertEqual(len(api.created), 3)
        job.run()
        self.assertEqual(len(api.posts), 4)

    def test_empty_pool_skips_reader_and_incomplete_never_hands_off(self):
        job, api = self.reader()
        original = job.submit

        def submit(position, selection, ref):
            original(position, selection, ref)
            api.outputs["run_" + position] = b"[]"

        job.submit = submit
        result = job.run()
        self.assertEqual(result["state"], "empty_pool", result)
        self.assertNotIn("reader", result["runs"])
        self.assertEqual(len(api.posts), 2)
        job, api = self.reader()
        api.stall = True
        result = job.run()
        self.assertEqual(result["state"], "failed")
        self.assertNotIn("reader", result["runs"])

    def test_consumer_cancel_preserves_complete_generation(self):
        job, api = self.reader()
        original = api.request
        interrupted = False

        def request(method, path, body, headers, limit, timeout):
            nonlocal interrupted
            if path == "/v1/runs/run_reader" and not interrupted:
                interrupted = True
                api.created["test-reader"]["state"] = "running"
                job.log["runs"]["reader"]["state"] = "running"
                raise KeyboardInterrupt()
            return original(method, path, body, headers, limit, timeout)

        api.request = request
        result = job.run()
        self.assertEqual(result["state"], "cancelled", result)
        self.assertEqual(result["collectionState"], "complete")
        self.assertEqual(result["consumerState"], "cancelled")
        self.assertIn("collected", result)
        self.assertEqual(api.cancelled, ["run_reader"])
        self.assertEqual(result["unresolved"], [])

    def test_reader_allowance_reserved_before_dispatch(self):
        p = plan("generation")
        p["reader"] = {
            "workflow": "reader@1",
            "contractDigest": "d" * 64,
            "tokenAllowance": 101,
            "output": "result",
        }
        with self.assertRaises(ValueError):
            self.create(p)

    def test_invalid_collected_media_blocks_consumer(self):
        job, api = self.reader()
        original = api.request

        def request(method, path, body, headers, limit, timeout):
            raw, head = original(method, path, body, headers, limit, timeout)
            if method == "GET" and "/projects/" in path and "/metadata?" in path:
                metadata = decode(raw)
                metadata["mediaType"] = "text/plain"
                return canonical(metadata), head
            return raw, head

        api.request = request
        result = job.run()
        self.assertEqual(result["state"], "failed")
        self.assertNotIn("reader", result["runs"])
