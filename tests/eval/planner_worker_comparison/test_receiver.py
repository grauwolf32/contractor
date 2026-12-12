"""Real protobuf/filesystem/HTTP receiver regressions, without model calls."""

import contextlib
import hashlib
import io
import json
import socket
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)
from receiver import Limits, Rejected, Spool, arguments, handler_for

TEST_BUDGET = Limits(runs=4, total_bytes=16 << 20, files=100)


def payload(run="run-receiver-test", *, value="private-payload-canary", span_id=1):
    request = ExportTraceServiceRequest()
    resource = request.resource_spans.add()
    label = resource.resource.attributes.add(key="contractor.run.id")
    label.value.string_value = run
    span = resource.scope_spans.add().spans.add(
        trace_id=b"t" * 16, span_id=span_id.to_bytes(8, "big"), name="receiver-test"
    )
    span.attributes.add(key="content").value.string_value = value
    return request.SerializeToString()


class ReceiverTests(unittest.TestCase):
    def test_live_cli_requires_explicit_campaign_budgets_before_opening_storage(self):
        base = ["--evidence-root", "/unused", "--listen-host", "127.0.0.1"]
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            arguments(base)
        for option, value in [
            ("--run-budget", "0"),
            ("--spool-byte-budget", "-1"),
            ("--file-budget", "0"),
        ]:
            supplied = base + [
                "--run-budget",
                "494",
                "--spool-byte-budget",
                str(64 << 20),
                "--file-budget",
                "988",
            ]
            supplied[supplied.index(option) + 1] = value
            with (
                contextlib.redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit),
            ):
                arguments(supplied)

    def test_http_campaign_above_256_runs_health_recovery_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as folder:
            args = arguments(
                [
                    "--evidence-root",
                    folder,
                    "--listen-host",
                    "127.0.0.1",
                    "--run-budget",
                    "494",
                    "--spool-byte-budget",
                    str(64 << 20),
                    "--file-budget",
                    "988",
                ]
            )
            limits = Limits(
                runs=args.run_budget,
                total_bytes=args.spool_byte_budget,
                files=args.file_budget,
            )
            spool = Spool(folder, limits=limits)
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                handler_for(spool, forward_url="http://127.0.0.1:1/v1/traces"),
            )
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def send(start, end):
                request = ExportTraceServiceRequest()
                for number in range(start, end):
                    resource = ExportTraceServiceRequest.FromString(
                        payload(f"run-capacity-{number}")
                    ).resource_spans[0]
                    request.resource_spans.add().CopyFrom(resource)
                return urllib.request.urlopen(
                    urllib.request.Request(
                        base + "/v1/traces",
                        data=request.SerializeToString(),
                        headers={"Content-Type": "application/x-protobuf"},
                    ),
                    timeout=10,
                )

            try:
                with urllib.request.urlopen(base + "/healthz", timeout=5) as response:
                    initial = json.load(response)
                self.assertEqual(initial["remainingRunSlots"], 494)
                with send(0, 257) as response:
                    self.assertEqual(response.status, 200)
                with urllib.request.urlopen(base + "/healthz", timeout=5) as response:
                    health = json.load(response)
                self.assertTrue(health["healthy"])
                self.assertEqual(
                    (health["runs"], health["remainingRunSlots"]), (257, 237)
                )
                self.assertNotIn("private-payload-canary", json.dumps(health))
                recovered = Spool(folder, limits=limits).health()
                self.assertEqual(recovered["inventoryId"], initial["inventoryId"])
                self.assertEqual(recovered["spoolBytes"], health["spoolBytes"])
                self.assertEqual(recovered["runs"], 257)
                with send(257, 494) as response:
                    self.assertEqual(response.status, 200)
                with self.assertRaises(urllib.error.HTTPError) as error:
                    send(494, 495)
                self.assertEqual(error.exception.code, 503)
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(base + "/healthz", timeout=5)
                gap = json.load(error.exception)
                self.assertTrue(gap["gapRecorded"])
                self.assertEqual((gap["runs"], gap["remainingRunSlots"]), (494, 0))
                self.assertEqual(len(list(Path(folder).glob("traces/*/*.json"))), 494)
                self.assertFalse(Spool(folder, limits=limits).health()["healthy"])
            finally:
                server.shutdown()
                thread.join()
                server.server_close()

    def test_retry_after_ambiguous_directory_sync_keeps_admission_totals(self):
        with tempfile.TemporaryDirectory() as folder:
            spool = Spool(folder, limits=TEST_BUDGET)
            with (
                patch("receiver.sync_directory", side_effect=OSError("injected")),
                self.assertRaises(OSError),
            ):
                spool.persist(payload())
            total = spool.total
            self.assertGreater(total, 0)
            self.assertEqual(spool.files, 1)
            self.assertEqual(spool.persist(payload())["savedFiles"], 0)
            self.assertEqual(spool.total, total)
            self.assertEqual(Spool(folder, limits=TEST_BUDGET).total, total)

    def test_realistic_4096_span_bound(self):
        request = ExportTraceServiceRequest.FromString(payload())
        scope = request.resource_spans[0].scope_spans[0]
        original = scope.spans[0]
        for i in range(2, 4097):
            added = scope.spans.add()
            added.CopyFrom(original)
            added.span_id = i.to_bytes(8, "big")
        with tempfile.TemporaryDirectory() as folder:
            spool = Spool(folder, limits=TEST_BUDGET)
            spool.persist(request.SerializeToString())
            self.assertEqual(len(spool.spans["run-receiver-test"]), 4096)
            with self.assertRaisesRegex(Rejected, "span_bound"):
                spool.persist(payload(span_id=4097))

    def test_exact_replay_and_restart_recover_counters_at_capacity(self):
        with tempfile.TemporaryDirectory() as folder:
            limits = replace(TEST_BUDGET, files=1)
            spool = Spool(folder, limits=limits)
            first = spool.persist(payload())
            files = list(Path(folder).glob("traces/*/*.json"))
            self.assertEqual(len(files), 1)
            self.assertEqual(
                files[0].stem, hashlib.sha256(files[0].read_bytes()).hexdigest()
            )
            self.assertEqual(spool.persist(payload())["savedFiles"], 0)
            restored = Spool(folder, limits=limits)
            self.assertEqual(restored.total, first["spoolBytes"])
            self.assertEqual(restored.persist(payload())["savedFiles"], 0)
            with self.assertRaisesRegex(Rejected, "total_spool_bound"):
                restored.persist(payload(span_id=2))

    def test_size_span_and_conflicting_identity_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            spool = Spool(folder, limits=replace(TEST_BUDGET, run_spans=1))
            spool.persist(payload())
            with self.assertRaisesRegex(Rejected, "conflicting_span"):
                spool.persist(payload(value="changed"))
            with self.assertRaisesRegex(Rejected, "span_bound"):
                spool.persist(payload(span_id=2))
        for limits, code in [
            (replace(TEST_BUDGET, request_bytes=1), "request_bound"),
            (replace(TEST_BUDGET, run_bytes=1), "run_byte_bound"),
            (replace(TEST_BUDGET, total_bytes=1), "total_spool_bound"),
        ]:
            with (
                tempfile.TemporaryDirectory() as folder,
                self.assertRaisesRegex(Rejected, code),
            ):
                Spool(folder, limits=limits).persist(payload())

    def test_invalid_or_foreign_paths_never_become_spool_directories(self):
        with tempfile.TemporaryDirectory() as folder:
            spool = Spool(folder, limits=TEST_BUDGET)
            for raw in [b"malformed-protobuf", payload("../foreign")]:
                with self.assertRaises(Rejected):
                    spool.persist(raw)
            self.assertEqual(list(Path(folder).glob("traces/*")), [])

    def test_gap_and_events_are_bounded_content_free_and_preserve_first_cause(self):
        with tempfile.TemporaryDirectory() as folder:
            spool = Spool(folder, limits=replace(TEST_BUDGET, event_bytes=128))
            first = {
                "requestId": "a",
                "phase": "receive",
                "declaredBytes": 20,
                "receivedBytes": 10,
                "code": "incomplete_body",
            }
            spool.event(first, gap=True)
            marker = (Path(folder) / "collector-gap").read_bytes()
            for i in range(100):
                spool.event(
                    {"requestId": str(i), "phase": "decode", "code": "protobuf_decode"},
                    gap=True,
                )
            self.assertEqual((Path(folder) / "collector-gap").read_bytes(), marker)
            self.assertLessEqual(
                (Path(folder) / "receiver-events.jsonl").stat().st_size, 128
            )
            self.assertNotIn(b"private-payload-canary", marker)

    def test_http_ack_follows_durable_spool_even_when_optional_forwarding_fails(self):
        with tempfile.TemporaryDirectory() as folder:
            spool = Spool(folder, limits=TEST_BUDGET)
            server = ThreadingHTTPServer(
                ("127.0.0.1", 0),
                handler_for(spool, forward_url="http://127.0.0.1:1/v1/traces"),
            )
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/v1/traces"
                request = urllib.request.Request(
                    url,
                    data=payload(),
                    headers={"Content-Type": "application/x-protobuf"},
                )
                with urllib.request.urlopen(request, timeout=5) as response:
                    self.assertEqual(response.status, 200)
                    self.assertEqual(len(list(Path(folder).glob("traces/*/*.json"))), 1)
                self.assertFalse((Path(folder) / "collector-gap").exists())
                rows = [
                    json.loads(line)
                    for line in (Path(folder) / "receiver-events.jsonl")
                    .read_text()
                    .splitlines()
                ]
                self.assertFalse(rows[-1]["forwardSucceeded"])
                self.assertEqual(rows[-1]["declaredBytes"], rows[-1]["receivedBytes"])
                self.assertNotIn("private-payload-canary", json.dumps(rows))
                with self.assertRaises(urllib.error.HTTPError) as error:
                    urllib.request.urlopen(
                        urllib.request.Request(
                            url,
                            data=b"invalid",
                            headers={"Content-Type": "application/x-protobuf"},
                        ),
                        timeout=5,
                    )
                self.assertEqual(error.exception.code, 400)
                self.assertTrue((Path(folder) / "collector-gap").exists())
                # A cancelled upload has a definite declared/received mismatch;
                # never feed its prefix into protobuf decoding or acknowledge it.
                with socket.create_connection(
                    server.server_address, timeout=5
                ) as connection:
                    part = payload()[:32]
                    header = b"POST /v1/traces HTTP/1.0\r\nContent-Type: application/x-protobuf\r\nContent-Length: 100\r\n\r\n"
                    connection.sendall(header + part)
                    connection.shutdown(socket.SHUT_WR)
                    self.assertIn(b"400", connection.recv(1024).split(b"\r\n", 1)[0])
                rows = [
                    json.loads(line)
                    for line in (Path(folder) / "receiver-events.jsonl")
                    .read_text()
                    .splitlines()
                ]
                self.assertEqual(rows[-1]["code"], "incomplete_body")
                self.assertEqual(rows[-1]["declaredBytes"], 100)
                self.assertEqual(rows[-1]["receivedBytes"], len(part))
            finally:
                server.shutdown()
                thread.join()
                server.server_close()


if __name__ == "__main__":
    unittest.main()
