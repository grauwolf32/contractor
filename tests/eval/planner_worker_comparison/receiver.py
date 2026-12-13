"""Bounded durable receiver for the existing demo's task-owned debug evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import shutil
import signal
import threading
import time
import urllib.request
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from google.protobuf.json_format import MessageToDict
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
)

RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,127}\Z")


@dataclass(frozen=True)
class Limits:
    # Collection budgets belong to a campaign, never an implicit shared default.
    runs: int
    total_bytes: int
    files: int
    request_bytes: int = 16 * 1024 * 1024
    run_bytes: int = 128 * 1024 * 1024
    run_spans: int = 4096
    event_bytes: int = 1024 * 1024


class Rejected(Exception):
    def __init__(self, code, status=400):
        self.code, self.status = code, status
        super().__init__(code)


def encoded(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class Spool:
    def __init__(self, root, *, limits):
        self.root, self.limits = Path(root), limits
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.lock = threading.Lock()
        self.total, self.files, self.run_bytes, self.spans = 0, 0, {}, {}
        # Recover admission counters, without deleting or rewriting evidence.
        for folder in sorted((self.root / "traces").glob("*")):
            if not folder.is_dir() or RUN_ID.fullmatch(folder.name) is None:
                raise Rejected("invalid_inventory")
            for path in sorted(folder.glob("*.json")):
                self.files += 1
                if self.files > limits.files or path.stat().st_size > limits.run_bytes:
                    raise Rejected("inventory_bound")
                raw = path.read_bytes()
                if path.stem != hashlib.sha256(raw).hexdigest():
                    raise Rejected("inventory_integrity")
                document = json.loads(raw)
                for resource in document["resourceSpans"]:
                    run, spans = self._resource(resource)
                    if run != folder.name:
                        raise Rejected("inventory_identity")
                    self._merge_spans(run, spans)
                self.total += len(raw)
                self.run_bytes[folder.name] = self.run_bytes.get(folder.name, 0) + len(
                    raw
                )
            self._check_limits(folder.name, 0, {})

    def health(self):
        """Content-free inventory and declared capacity, including durable gaps."""
        with self.lock:
            gap = (self.root / "collector-gap").exists()
            return {
                "healthy": not gap,
                "inventoryId": hashlib.sha256(
                    str(self.root.resolve()).encode()
                ).hexdigest(),
                "gapRecorded": gap,
                "runs": len(self.run_bytes),
                "runBudget": self.limits.runs,
                "remainingRunSlots": self.limits.runs - len(self.run_bytes),
                "spoolBytes": self.total,
                "byteBudget": self.limits.total_bytes,
                "remainingBytes": self.limits.total_bytes - self.total,
                "files": self.files,
                "fileBudget": self.limits.files,
                "remainingFileSlots": self.limits.files - self.files,
                "diskFreeBytes": shutil.disk_usage(self.root).free,
                "perRunByteLimit": self.limits.run_bytes,
                "perRunSpanLimit": self.limits.run_spans,
                "requestByteLimit": self.limits.request_bytes,
            }

    def _resource(self, resource):
        labels = {
            a["key"]: a["value"].get("stringValue")
            for a in resource["resource"]["attributes"]
        }
        run = labels.get("contractor.run.id")
        if not isinstance(run, str) or RUN_ID.fullmatch(run) is None:
            raise Rejected("unattributed_trace")
        spans = {}
        for scope in resource.get("scopeSpans", []):
            for span in scope.get("spans", []):
                identity = (span.get("traceId"), span.get("spanId"))
                if not all(isinstance(v, str) and v for v in identity):
                    raise Rejected("invalid_span_identity")
                digest = hashlib.sha256(encoded(span)).hexdigest()
                if identity in spans and spans[identity] != digest:
                    raise Rejected("conflicting_span")
                spans[identity] = digest
                if len(spans) > self.limits.run_spans:
                    raise Rejected("span_bound", 413)
        return run, spans

    def _check_limits(self, run, growth, incoming):
        if run not in self.run_bytes and len(self.run_bytes) >= self.limits.runs:
            raise Rejected("run_count_bound", 503)
        if self.run_bytes.get(run, 0) + growth > self.limits.run_bytes:
            raise Rejected("run_byte_bound", 503)
        if self.total + growth > self.limits.total_bytes:
            raise Rejected("total_spool_bound", 503)
        old = self.spans.get(run, {})
        if len(old.keys() | incoming.keys()) > self.limits.run_spans:
            raise Rejected("span_bound", 503)
        if any(k in old and old[k] != v for k, v in incoming.items()):
            raise Rejected("conflicting_span")

    def _merge_spans(self, run, spans):
        self._check_limits(run, 0, spans)
        self.spans.setdefault(run, {}).update(spans)

    def persist(self, raw):
        if not 0 < len(raw) <= self.limits.request_bytes:
            raise Rejected("request_bound", 413)
        try:
            document = MessageToDict(ExportTraceServiceRequest.FromString(raw))
        except DecodeError as error:
            raise Rejected("protobuf_decode") from error
        resources = document.get("resourceSpans", [])
        if not 0 < len(resources) <= self.limits.runs:
            raise Rejected("resource_bound")
        pending = {}
        for resource in resources:
            try:
                run, spans = self._resource(resource)
                data = encoded({"resourceSpans": [resource]})
            except (KeyError, TypeError, ValueError) as error:
                raise Rejected("invalid_resource") from error
            key = hashlib.sha256(data).hexdigest()
            pending[(run, key)] = (data, spans)
        with self.lock:
            # Count all distinct new files before writing any of this request.
            growth, new_files, per_run, incoming = 0, 0, {}, {}
            for (run, key), (data, spans) in pending.items():
                path = self.root / "traces" / run / (key + ".json")
                if path.exists():
                    if path.read_bytes() != data:
                        raise Rejected("spool_integrity", 503)
                    continue
                growth += len(data)
                new_files += 1
                per_run[run] = per_run.get(run, 0) + len(data)
                merged = incoming.setdefault(run, {})
                for identity, digest in spans.items():
                    if identity in merged and merged[identity] != digest:
                        raise Rejected("conflicting_span")
                    merged[identity] = digest
            if (
                self.total + growth > self.limits.total_bytes
                or self.files + new_files > self.limits.files
            ):
                raise Rejected("total_spool_bound", 503)
            if len(self.run_bytes.keys() | per_run.keys()) > self.limits.runs:
                raise Rejected("run_count_bound", 503)
            for run, amount in per_run.items():
                self._check_limits(run, amount, incoming[run])
            saved = 0
            for (run, key), (data, spans) in pending.items():
                folder = self.root / "traces" / run
                folder.mkdir(parents=True, exist_ok=True, mode=0o700)
                target = folder / (key + ".json")
                if target.exists():
                    for directory in (folder, folder.parent, self.root):
                        sync_directory(directory)
                    continue
                temporary = target.with_suffix(".tmp")
                with temporary.open("wb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
                temporary.replace(target)
                self.total += len(data)
                self.files += 1
                self.run_bytes[run] = self.run_bytes.get(run, 0) + len(data)
                self.spans.setdefault(run, {}).update(spans)
                for directory in (folder, folder.parent, self.root):
                    sync_directory(directory)
                saved += 1
            return {
                "resources": len(pending),
                "savedFiles": saved,
                "spoolBytes": self.total,
            }

    def event(self, row, *, gap=False):
        # Only caller-built scalar rows; never raw exceptions, headers or payload.
        raw = encoded(row) + b"\n"
        with self.lock:
            path = self.root / "receiver-events.jsonl"
            current = path.stat().st_size if path.exists() else 0
            if current + len(raw) <= self.limits.event_bytes:
                with path.open("ab") as output:
                    output.write(raw)
            marker = self.root / "collector-gap"
            if gap and not marker.exists():
                with marker.open("xb") as output:
                    output.write(raw)
                    output.flush()
                    os.fsync(output.fileno())
                sync_directory(self.root)


def handler_for(spool, *, forward_url, receive_seconds=30, forward_seconds=2):
    admission = threading.BoundedSemaphore(32)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/healthz":
                self.send_error(404)
                return
            try:
                row = spool.health()
            except OSError:
                row = {"healthy": False, "code": "health_unavailable"}
            raw = encoded(row)
            self.send_response(200 if row["healthy"] else 503)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_POST(self):
            request_id, started = secrets.token_hex(8), time.monotonic()
            declared, received, phase = 0, 0, "headers"
            acquired = admission.acquire(blocking=False)
            status, code, summary = 503, "receiver_unsettled", {}
            try:
                if not acquired:
                    raise Rejected("receiver_busy", 503)
                if self.path != "/v1/traces":
                    raise Rejected("path_rejected", 404)
                try:
                    declared = int(self.headers.get("Content-Length", "0"))
                except ValueError as error:
                    raise Rejected("invalid_length") from error
                if not 0 < declared <= spool.limits.request_bytes:
                    raise Rejected("request_bound", 413)
                if self.headers.get("Content-Type") != "application/x-protobuf":
                    raise Rejected("media_type_rejected", 415)
                phase, chunks = "receive", []
                while received < declared:
                    remaining = started + receive_seconds - time.monotonic()
                    if remaining <= 0:
                        raise Rejected("receive_timeout", 408)
                    self.connection.settimeout(remaining)
                    chunk = self.rfile.read(min(65536, declared - received))
                    if not chunk:
                        raise Rejected("incomplete_body")
                    chunks.append(chunk)
                    received += len(chunk)
                raw, phase = b"".join(chunks), "decode_spool"
                summary = spool.persist(raw)
                phase = "forward"
                try:
                    request = urllib.request.Request(
                        forward_url,
                        data=raw,
                        method="POST",
                        headers={"Content-Type": "application/x-protobuf"},
                    )
                    with urllib.request.urlopen(
                        request, timeout=forward_seconds
                    ) as response:
                        summary["forwardSucceeded"] = response.status in {200, 202, 204}
                except (OSError, ValueError):
                    summary["forwardSucceeded"] = False
                phase, status, code = "ack", 200, None
            except Rejected as error:
                status, code = error.status, error.code
            except TimeoutError:
                status, code = 408, "receive_timeout"
            except (OSError, ValueError, TypeError, KeyError):
                status, code = 503, "receiver_storage_failed"
            finally:
                row = {
                    "requestId": request_id,
                    "phase": phase,
                    "declaredBytes": declared,
                    "receivedBytes": received,
                    "status": status,
                    "elapsedMs": round((time.monotonic() - started) * 1000),
                    **summary,
                }
                if code:
                    row["code"] = code
                try:
                    spool.event(row, gap=code is not None)
                except OSError:
                    pass
                try:
                    self.send_response(status)
                    self.send_header("Content-Length", "0")
                    if status == 503:
                        self.send_header("Retry-After", "1")
                    self.end_headers()
                except OSError:
                    try:
                        spool.event(
                            {
                                "requestId": request_id,
                                "phase": "ack",
                                "code": "ack_unobserved",
                                "declaredBytes": declared,
                                "receivedBytes": received,
                            }
                        )
                    except OSError:
                        pass
                if acquired:
                    admission.release()

        def log_message(self, *_args):
            pass

    return Handler


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--listen-host", action="append", required=True)
    parser.add_argument("--listen-port", type=int, default=16006)
    parser.add_argument("--forward-url", default="http://127.0.0.1:6006/v1/traces")
    parser.add_argument("--run-budget", type=int, required=True)
    parser.add_argument("--spool-byte-budget", type=int, required=True)
    parser.add_argument("--file-budget", type=int, required=True)
    args = parser.parse_args(argv)
    for name, value, maximum in (
        ("run budget", args.run_budget, 4096),
        ("spool byte budget", args.spool_byte_budget, 1 << 40),
        ("file budget", args.file_budget, 4096 * 4096),
    ):
        if not 1 <= value <= maximum:
            parser.error(f"{name} must be between 1 and {maximum}")
    return args


def main():
    args = arguments()
    os.umask(0o077)
    spool = Spool(
        args.evidence_root,
        limits=Limits(
            runs=args.run_budget,
            total_bytes=args.spool_byte_budget,
            files=args.file_budget,
        ),
    )
    handler = handler_for(spool, forward_url=args.forward_url)
    servers, threads = [], []
    stopped = threading.Event()

    def stop(_signum, _frame):
        stopped.set()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    try:
        for host in dict.fromkeys(args.listen_host):
            server = ThreadingHTTPServer((host, args.listen_port), handler)
            server.daemon_threads = False
            servers.append(server)
        for server in servers:
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            threads.append(thread)
        stopped.wait()
    finally:
        for server in servers[: len(threads)]:
            server.shutdown()
        for thread in threads:
            thread.join()
        for server in servers:
            server.server_close()


if __name__ == "__main__":
    main()
