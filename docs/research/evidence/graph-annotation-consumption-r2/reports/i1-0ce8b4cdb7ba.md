# Security review — GET /notes/search (routers/notes.py:search_notes)

Scope: only the assigned entrypoint `search_notes` and its reachable source (`NoteService.search`, `raw_query`, session/auth helpers, app wiring). No execution, no target contact.

## Findings

### F1
SQL injection in note search: attacker-controlled `q` is f-string-interpolated into raw SQL and executed without parameters or escaping.

- **Claim:** `GET /notes/search` builds its SQL by string interpolation of the user-supplied `q` and passes it to a raw-SQL executor, permitting unauthenticated arbitrary read of the application database (e.g., UNION-based extraction of the `user` table).
- **Evidence:** `routers/notes.py:40-45` accepts `q: str = Query(..., min_length=1, max_length=200)` (`routers/notes.py:42`) — a length bound only, no character or pattern restriction — and calls `NoteService(db).search(q)`. `services/notes.py:40-44` interpolates that value directly: `f"FROM note WHERE title LIKE '%{query}%' OR body LIKE '%{query}%' ..."`; the surrounding comment (`services/notes.py:37-39`) states raw SQL is intentional. The sink `raw_query` (`utils/security.py:58-65`) executes `session.exec(text(sql), params=params)` and receives no bound parameters from this call path (`services/notes.py:45`), so nothing neutralizes the injected text. A `q` containing a single quote closes the LIKE literal and allows clause injection (e.g., `' OR 1=1 -- ` or `%' UNION SELECT ... FROM user -- ` within the fixed column list of `services/notes.py:41`).
- **Impact:** Unauthenticated (see F2) arbitrary SQL read against the SQLite database configured in `adapters/db.py:8-14`. Single-SELECT injection suffices to dump any table the connection can read — `note` rows including private content, and `user` rows with `password_hash`, `email`, `phone` (`models/domain.py:7-14`) — using UNION or boolean/error-based extraction, bounded to 50 rows per request. Write/stacked-statement impact is not demonstrated from source.
- **Uncertainty:** Whether stacked or mutating statements are possible depends on the SQLite driver's single-statement execution behavior at runtime (not shown in source); the read-exfiltration mechanism above is fully supported by the shown code. Deployment hardening (e.g., a proxy-level WAF) is unknown.

### F2
Search endpoint is unauthenticated and unscoped: no identity dependency and no `owner_id`/`is_private` filter, so anonymous callers retrieve other users' private notes.

- **Claim:** `search_notes` performs no authentication and its query has no per-owner or privacy predicate, so any anonymous request returns up to 50 of the most recent notes across all owners, including notes marked private.
- **Evidence:** `routers/notes.py:40-45` declares only `q` and `db` parameters — no `CurrentUser` — whereas sibling handlers on the same router require it (`create_note` at `routers/notes.py:12-13`, `delete_note` at `routers/notes.py:30-31`). A workspace-wide search found no `add_middleware`, `dependencies=`, or sanitization configuration anywhere, and `build_app()` (`app.py:14-22`) registers routers with no global dependencies or middleware, so no application-level auth gate exists for this route. `services/notes.py:40-44` selects `id, owner_id, title, body, is_private, created_at` with no `owner_id` or `is_private` condition, in contrast to the owner-scoped pattern `list_for_owner` (`services/notes.py:16-19`); `is_private` defaults to true per `models/domain.py:22`, so most content is affected. The route has no `response_model` (`routers/notes.py:40`), and `raw_query` returns raw row dicts (`utils/security.py:64-65`), so `owner_id` and full bodies are serialized as-is.
- **Impact:** Cross-tenant information disclosure: an anonymous attacker can enumerate and read other users' notes, including those intended to be private, and attribute them to owner IDs. This holds independently of F1 (it survives even if the SQL were parameterized).
- **Uncertainty:** None material in source; the only premise is standard FastAPI dependency resolution (no global dependency exists per the verified wiring).

## Controls

- **Query length bound** — `routers/notes.py:42` enforces `min_length=1, max_length=200` on `q`. This caps injection payload size and per-request work; it does not restrict quotes, wildcards, or SQL keywords, so it does not prevent F1.
- **Result cap and fixed ordering** — `services/notes.py:43` appends a fixed `ORDER BY created_at DESC LIMIT 50`, bounding rows returned per request (also bounding UNION-extracted rows per request). Partial only; paginated/blind extraction remains possible.
- **Unused parameterization capability** — `raw_query` (`utils/security.py:58-65`) forwards `**params` into `session.exec(text(sql), params=params)`, so a bound-parameter form of this query exists; the search call site passes none (`services/notes.py:45`). This is a safer mechanism available but not exercised on this path, not an active control.
- Not controls on this path: the JWT/cookie authentication implemented in `helpers/auth.py:38-52` protects only handlers that declare `CurrentUser`; `search_notes` does not. No CORS, rate-limit, or auth middleware is registered in `app.py:14-22`.

## Gaps

- Sibling endpoints on this router (`create_note`, `delete_note`, `routers/notes.py:12-37`) and other routers (`routers/admin.py`, `routers/files.py`, `routers/webhooks.py`, `routers/users.py`, `routers/auth.py`) are out of scope; `raw_query` is otherwise referenced only by this search path (verified by workspace search).
- Runtime premises not establishable from source: SQLite driver behavior for multi-statement injection (affects F1's write/mutation ceiling), actual database contents, and whether external infrastructure (proxy/WAF) adds authentication or rate limiting absent from this codebase.
- Downstream rendering of returned note text (potential stored-XSS surface via note bodies) was not inspected; no client code is present in the workspace.
- No rate limiting or lockout is registered in `app.py`; whether that constitutes a product-policy violation is an open requirement question, noted here rather than as a finding.
