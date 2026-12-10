"""Bounded owned HTTP target; writes request metadata only, never headers/bodies."""

import argparse
import datetime
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


SENTINEL = b"WF-EVAL-OWNED-BETA-20261210"


def serve(host, metadata, journal, port=0):
    lock = threading.Lock()
    count = 0

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_):
            pass

        def respond(self):
            nonlocal count
            path = self.path.split("?", 1)[0]
            status, body = 404, b"No such object"
            if path.startswith("/wildcard/"):
                status, body = 200, b"No such object: identical wildcard response"
            elif path.endswith("/public"):
                status, body = 200, b"Public owned fixture"
            elif path == "/observed/vault":
                status, body = 200, SENTINEL
            elif path == "/protected/vault":
                status, body = 403, b"Forbidden"
            elif path in {"/weak/probe", "/strict/probe", "/methods/probe"}:
                status, body = 200, b"Owned scanner fixture"
            if self.command == "TRACE":
                body = f"TRACE {path} HTTP/1.1\r\nHost: {self.headers.get('Host', '')}\r\n\r\n".encode()
            with lock:
                count += 1
                if count > 100_000:
                    status, body = 503, b"Owned target request bound reached"
                row = {"seq": count, "at": datetime.datetime.now(datetime.UTC).isoformat(), "method": self.command, "path": path, "status": status}
                with journal.open("a", encoding="utf-8") as output:
                    output.write(json.dumps(row) + "\n")
            self.send_response(status)
            self.send_header("Content-Type", "text/plain")
            if path == "/weak/probe":
                self.send_header("Content-Security-Policy", "script-src * 'unsafe-inline'")
            if path == "/strict/probe":
                for name, value in {
                    "Content-Security-Policy": "default-src 'none'; script-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
                    "Strict-Transport-Security": "max-age=31536000; includeSubDomains; preload",
                    "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY",
                    "Referrer-Policy": "no-referrer", "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
                    "X-Permitted-Cross-Domain-Policies": "none", "Clear-Site-Data": '"cache", "cookies", "storage"',
                    "Cross-Origin-Opener-Policy": "same-origin", "Cross-Origin-Resource-Policy": "same-origin",
                    "Cross-Origin-Embedder-Policy": "require-corp", "Cache-Control": "no-store"
                }.items():
                    self.send_header(name, value)
            if self.command == "OPTIONS":
                self.send_header("Allow", "GET, HEAD, OPTIONS, TRACE")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        do_GET = respond
        do_HEAD = respond
        do_OPTIONS = respond
        do_TRACE = respond

    server = ThreadingHTTPServer((host, port), Handler)
    metadata.write_text(json.dumps({"pid": os.getpid(), "origin": f"http://{host}:{server.server_port}", "requestLog": str(journal), "kind": "owned-fixture-target"}, indent=2) + "\n")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--journal", type=Path, required=True)
    args = parser.parse_args()
    serve(args.host, args.metadata, args.journal, args.port)
