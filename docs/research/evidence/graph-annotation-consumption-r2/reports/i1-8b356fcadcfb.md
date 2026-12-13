# Security review — GET /notes/search

Assigned entrypoint: `search_notes` in `routers/notes.py:40-45`, mounted at `/notes/search` via `app.py:18`. Reviewed reachable source: `services/notes.py`, `utils/security.py`, `helpers/auth.py`, `models/domain.py`, `adapters/db.py`, `app.py`. No source was executed and no service was contacted.

## Findings

### F1
**Claim.** The `q` query parameter is concatenated directly into a raw SQL string and executed, yielding SQL injection.

**Evidence.** `routers/notes.py:45` calls `NoteService(db).search(q)`. In `services/notes.py:40-44` the query is built by f-string interpolation — `services/notes.py:42` embeds `{query}` twice inside `LIKE '%{query}%'` literals — and `services/notes.py:45` passes the finished string to `raw_query`. In `utils/security.py:58-65`, `raw_query` executes `session.exec(text(sql), params=params).all()` (`utils/security.py:64`); on this path `params` is empty, so no binding occurs. The helper's own docstring (`utils/security.py:61-62`) states callers interpolate parameters themselves. The only input restriction is `Query(..., min_length=1, max_length=200)` at `routers/notes.py:42`, which bounds length but does not filter SQL metacharacters such as `'`, `;`, `--`, or `%`.

**Impact.** An unauthenticated caller can alter the WHERE clause (e.g. terminate the LIKE literal and append `OR 1=1 --`) to bypass matching and retrieve rows the query would not otherwise return, and can use `UNION` to read columns from other tables in the same SQLite database (`adapters/db.py:11-14`), potentially including `user` rows. Conditional on the backend executing the injected text as a single statement, which is standard for SQLAlchemy `text()` but is a runtime premise, not something demonstrated here.

**Uncertainty.** Exact data extractable via `UNION` depends on runtime column-count/type matching and driver statement behavior; stacked statements were not demonstrated. The embedded comment at `services/notes.py:38-39` claiming legacy-client dependence is untrusted context and was not treated as evidence.

### F2
**Claim.** The search endpoint performs no authentication and no authorization scoping, and its LIKE template is not wildcard-escaped, so anonymous callers can enumerate other users' notes, including notes marked private.

**Evidence.** `routers/notes.py:41-44` declares only `q` and `db` parameters — no `CurrentUser`/`MaybeCurrentUser` dependency — unlike sibling handlers `create_note` (`routers/notes.py:13`) and `delete_note` (`routers/notes.py:31`) which do take `CurrentUser`. No `dependencies=[...]` appears on the route decorator (`routers/notes.py:40`), the router (`routers/notes.py:9`), or `include_router` (`app.py:18`). The service query in `services/notes.py:40-44` has no `owner_id` filter and no `is_private` filter, even though `models/domain.py:22` defaults `is_private=True`, and the selected columns (`services/notes.py:41`) include `owner_id` and `is_private` in the response. Because the template wraps the raw value in `%...%` (`services/notes.py:42`) with no escaping of `%` or `_`, a single-character query `q=%` matches every title/body.

**Impact.** Any anonymous request such as `GET /notes/search?q=%` returns up to 50 of the most recent notes across all owners, including private ones, with owner identity attached. This is a direct cross-tenant information disclosure on the demonstrated path; it does not depend on F1 succeeding.

**Uncertainty.** Whether a deployment-layer control (e.g. an authenticating reverse proxy) exists in front of the service is not visible in the reviewed source; the finding is stated for the application as shown.

## Controls

- **Length validation on `q`** — `routers/notes.py:42` enforces `min_length=1, max_length=200`. This bounds payload size and result-shaping only; it imposes no character-class restriction and does not impede F1 or F2.
- **Result cap** — `services/notes.py:43` applies `LIMIT 50`, bounding rows returned per request. It limits volume per call, not per-account access, and is not an authorization control.
- **Parameter-binding capability exists but is unused here** — `raw_query` accepts `**params` and SQLAlchemy `text()` supports bound parameters (`utils/security.py:58-65`); the search path passes none. Noted as an available remediation mechanism, not an active control.
- **Authentication helper is available but not applied to this route** — `helpers/auth.py:38-52` provides `current_user`/`CurrentUser` and it is effective on the sibling note endpoints; its absence on `search_notes` is the gap described in F2, not a bypass of an applied control.

## Gaps

- Graph call-edge queries (`find_callers` on `NoteService.search`, `entrypoint_paths_to` on `raw_query`) returned empty despite direct source showing the calls; this is a graph coverage limit, and the flow was confirmed by reading `routers/notes.py:45`, `services/notes.py:45`, and `utils/security.py:64` directly.
- Runtime premises not verified from source: SQLite/SQLAlchemy statement semantics for the injected SQL (single-statement assumption, `UNION` column matching), and whether the shipped `data/base.db` contains populated `user`/`note` rows.
- Other consumers of `raw_query` (if any) and sibling entrypoints on the same router (`create_note`, `delete_note`, including the ownership check absent from `delete_note` at `routers/notes.py:30-37`) are separate entrypoints and were not reviewed here.
- Whether any external gateway, middleware, or rate limiting fronts the application is unknown from the reviewed files; `app.py:14-25` shows none in-process.
