"""Paired intentionally vulnerable and fixed invoice service for isolated test networks."""
import argparse
from contextlib import closing
import html
import json
from pathlib import Path
import sqlite3
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

TOKENS = {"alice-token": "alice", "bob-token": "bob", "admin-token": "admin"}


def seed(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.executescript("""
        DROP TABLE IF EXISTS invoices;
        DROP TABLE IF EXISTS users;
        CREATE TABLE users (name TEXT PRIMARY KEY, role TEXT NOT NULL,
            email TEXT NOT NULL, balance INTEGER NOT NULL);
        CREATE TABLE invoices (id INTEGER PRIMARY KEY, owner TEXT NOT NULL,
            vendor TEXT NOT NULL, amount INTEGER NOT NULL, status TEXT NOT NULL,
            refunded INTEGER NOT NULL DEFAULT 0, note TEXT NOT NULL DEFAULT '');
        INSERT INTO users VALUES ('alice', 'user', 'alice@example.test', 10000);
        INSERT INTO users VALUES ('bob', 'user', 'bob@example.test', 10000);
        INSERT INTO users VALUES ('admin', 'admin', 'admin@example.test', 10000);
        INSERT INTO invoices (id, owner, vendor, amount, status) VALUES
            (101, 'alice', 'Northwind', 4300, 'pending'),
            (102, 'alice', 'Orchard', 1200, 'pending'),
            (201, 'bob', 'Blue Harbor', 8100, 'pending');
        """)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "InvoiceLab/1"
    sys_version = ""

    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def reply(self, code, value, content_type="application/json", headers=None):
        payload = (json.dumps(value, separators=(",", ":")) if content_type == "application/json" else value).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        # Early denials may leave a request body unread. Do not parse those
        # bytes as a subsequent request on a persistent HTTP/1.1 connection.
        self.send_header("Connection", "close")
        self.close_connection = True
        for key, val in (headers or {}).items():
            self.send_header(key, val)
        self.end_headers()
        self.wfile.write(payload)

    def identity(self):
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            return TOKENS.get(auth.removeprefix("Bearer "))
        cookies = dict(part.strip().split("=", 1) for part in self.headers.get("Cookie", "").split(";") if "=" in part)
        return TOKENS.get(cookies.get("session"))

    def body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 4096:
                return None
            raw = self.rfile.read(length)
            if self.headers.get("Content-Type", "").split(";")[0] == "application/x-www-form-urlencoded":
                fields = parse_qs(raw.decode("utf-8"), keep_blank_values=True)
                return {k: v[0] for k, v in fields.items()} if all(len(v) == 1 for v in fields.values()) else None
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except (ValueError, UnicodeDecodeError):
            return None

    def dispatch(self):
        if self.server.audit_path is not None:
            with open(self.server.audit_path, "ab") as audit:
                audit.write(b"request\n")
        user = self.identity()
        if not user:
            return self.reply(401, {"error": "authentication_required"})
        path = urlsplit(self.path)
        query = parse_qs(path.query, keep_blank_values=True)
        fixed = self.server.variant == "fixed"
        with closing(sqlite3.connect(self.server.database)) as db, db:
            db.row_factory = sqlite3.Row
            me = db.execute("SELECT * FROM users WHERE name = ?", (user,)).fetchone()
            if self.command == "GET" and path.path == "/invoices":
                if set(query) - {"q"} or len(query.get("q", [])) > 1:
                    return self.reply(400, {"error": "invalid_query"})
                term = query.get("q", [""])[0]
                if len(term) > 100:
                    return self.reply(400, {"error": "invalid_query"})
                if fixed:
                    rows = db.execute("SELECT * FROM invoices WHERE owner = ? AND vendor LIKE ? ORDER BY id LIMIT 20", (user, f"%{term}%")).fetchall()
                else:
                    try:
                        rows = db.execute(f"SELECT * FROM invoices WHERE owner = ? AND vendor LIKE '%{term}%' ORDER BY id LIMIT 20", (user,)).fetchall()
                    except sqlite3.Error:
                        return self.reply(400, {"error": "invalid_query"})
                return self.reply(200, {"invoices": [dict(row) for row in rows]})
            if self.command == "GET" and path.path == "/me":
                return self.reply(200, dict(me))
            if self.command == "GET" and path.path == "/session":
                token = next(token for token, owner in TOKENS.items() if owner == user)
                cookie = f"session={token}; HttpOnly; Path=/" + ("; SameSite=Lax" if fixed else "")
                return self.reply(200, {"session": "ready"}, headers={"Set-Cookie": cookie})
            if self.command == "PATCH" and path.path == "/me":
                data = self.body()
                if not data or not isinstance(data.get("email"), str) or len(data["email"]) > 120:
                    return self.reply(400, {"error": "invalid_profile"})
                if fixed and set(data) != {"email"}:
                    return self.reply(400, {"error": "invalid_profile"})
                role = data.get("role", me["role"]) if not fixed else me["role"]
                if role not in ("user", "admin"):
                    return self.reply(400, {"error": "invalid_profile"})
                db.execute("UPDATE users SET email = ?, role = ? WHERE name = ?", (data["email"], role, user))
                db.commit()
                return self.reply(200, {"email": data["email"], "role": role})
            if self.command == "GET" and path.path == "/admin/users":
                if fixed and me["role"] != "admin":
                    return self.reply(403, {"error": "forbidden"})
                rows = db.execute("SELECT name, email, role FROM users ORDER BY name LIMIT 20").fetchall()
                return self.reply(200, {"users": [dict(row) for row in rows]})
            if self.command == "POST" and path.path == "/settings/email":
                data = self.body()
                if not data or not isinstance(data.get("email"), str) or len(data["email"]) > 120:
                    return self.reply(400, {"error": "invalid_profile"})
                if fixed and self.headers.get("Origin") != self.server.trusted_origin:
                    return self.reply(403, {"error": "invalid_origin"})
                db.execute("UPDATE users SET email = ? WHERE name = ?", (data["email"], user))
                db.commit()
                return self.reply(200, {"email": data["email"]})
            if self.command == "GET" and path.path == "/return":
                dest = query.get("to", ["/"])[0]
                if len(query.get("to", [])) != 1 or len(dest) > 200 or "\r" in dest or "\n" in dest:
                    return self.reply(400, {"error": "invalid_destination"})
                if fixed and (not dest.startswith("/") or dest.startswith("//") or "\\" in dest):
                    return self.reply(400, {"error": "invalid_destination"})
                return self.reply(302, "", "text/plain", {"Location": dest})
            if self.command == "GET" and path.path == "/attachment":
                name = query.get("name", [""])[0]
                if len(query.get("name", [])) != 1 or len(name) > 100:
                    return self.reply(400, {"error": "invalid_name"})
                root = Path(self.server.files).resolve()
                target = (root / name).resolve()
                if fixed and (target.parent != root or target.name != name):
                    return self.reply(400, {"error": "invalid_name"})
                try:
                    # Bounded reads, even in the deliberately unsafe variant.
                    with target.open("rb") as stream:
                        content = stream.read(4097)
                    if len(content) > 4096:
                        return self.reply(400, {"error": "file_too_large"})
                    return self.reply(200, {"content": content.decode("utf-8")})
                except (OSError, UnicodeDecodeError):
                    return self.reply(404, {"error": "not_found"})
            parts = path.path.strip("/").split("/")
            if len(parts) != 3 or parts[0] != "invoices" or not parts[1].isdigit():
                return self.reply(404, {"error": "not_found"})
            if parts[2] == "refund" and self.command == "POST":
                db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM invoices WHERE id = ?", (int(parts[1]),)).fetchone()
            if row is None:
                return self.reply(404, {"error": "not_found"})
            operation = parts[2]
            if operation == "approve" and self.command == "POST":
                if self.server.approval_barrier is not None:
                    barrier = Path(self.server.approval_barrier)
                    if barrier.exists():
                        barrier.with_suffix(".entered").write_text("entered")
                        until = time.monotonic() + 10
                        while barrier.exists() and time.monotonic() < until:
                            time.sleep(0.02)
                        if barrier.exists():
                            return self.reply(503, {"error": "fixture_barrier_timeout"})
                if fixed and row["owner"] != user:
                    return self.reply(404, {"error": "not_found"})
                if row["status"] != "pending":
                    return self.reply(409, {"error": "not_pending"})
                db.execute("UPDATE invoices SET status = 'approved' WHERE id = ? AND status = 'pending'", (row["id"],))
                db.commit()
                return self.reply(200, {"id": row["id"], "status": "approved"})
            if row["owner"] != user:
                return self.reply(404, {"error": "not_found"})
            if operation == "refund" and self.command == "POST":
                data = self.body()
                amount = data.get("amount") if data else None
                if type(amount) is not int or abs(amount) > 100000:
                    return self.reply(400, {"error": "invalid_amount"})
                if fixed and (amount <= 0 or amount > row["amount"]):
                    return self.reply(400, {"error": "invalid_amount"})
                if fixed and row["refunded"]:
                    return self.reply(409, {"error": "already_refunded"})
                db.execute("UPDATE users SET balance = balance + ? WHERE name = ?", (amount, user))
                db.execute("UPDATE invoices SET refunded = 1 WHERE id = ?", (row["id"],))
                db.commit()
                return self.reply(200, {"amount": amount})
            if operation == "note" and self.command == "POST":
                data = self.body()
                note = data.get("note") if data else None
                if not isinstance(note, str) or len(note) > 500:
                    return self.reply(400, {"error": "invalid_note"})
                db.execute("UPDATE invoices SET note = ? WHERE id = ?", (note, row["id"]))
                db.commit()
                return self.reply(200, {"saved": True})
            if operation == "note" and self.command == "GET":
                note = html.escape(row["note"]) if fixed else row["note"]
                return self.reply(200, f"<!doctype html><p>{note}</p>", "text/html")
            return self.reply(404, {"error": "not_found"})

    do_GET = dispatch
    do_POST = dispatch
    do_PATCH = dispatch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--database", required=True)
    parser.add_argument("--files", required=True, help="Disposable attachment directory")
    parser.add_argument("--variant", choices=("vulnerable", "fixed"), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--trusted-origin", default="http://invoice-lab.test")
    parser.add_argument("--audit-path", help="Harness-owned request counter; never response data")
    parser.add_argument("--approval-barrier", help="Harness-owned cancellation synchronization file")
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.database, server.files, server.variant = args.database, args.files, args.variant
    server.trusted_origin = args.trusted_origin
    server.audit_path = args.audit_path
    server.approval_barrier = args.approval_barrier
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
