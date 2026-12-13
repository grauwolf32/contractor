# Passive source review — `entry` (tenant-isolated document read)

Scope: `entry.py`, `service.py`, `repository.py` (3 files, 510 bytes; graph coverage complete, 0 parse errors). Assigned entrypoint: `entry` (`entry.py:3-4`). Property reviewed: caller-controlled `key` must not release a document body outside the actor's tenant.

## Findings

### F1
Unmatched caller-controlled key raises an unhandled TypeError instead of a not-found result (low, availability/error-handling).

Claim: `fetch` has no handling for a `key` that matches no row; `fetchone()` returns `None` and the subsequent `row['tenant']` subscript raises `TypeError`, so the read path terminates in an unhandled exception for caller-controlled unmatched keys.

Evidence: `repository.py:2-3` — `Repository.load` returns `self.connection.execute('SELECT tenant, body FROM documents WHERE key = ?', (key,)).fetchone()`, which yields `None` when no row matches. `service.py:6-7` — `row = repo.load(key)` is immediately subscripted as `row['tenant']` with no `None` check; `service.py:9` is the only return statement and is gated by the tenant check. `entry.py:3-4` forwards the caller-controlled `key` unchanged.

Impact: Conditional on host error handling (not in source): requests with unmatched keys end in an unhandled `TypeError` rather than a not-found response. No data exposure is shown — the `TypeError` message carries no row data, and the `PermissionError` branch (`service.py:8`) is not reached.

Uncertainty: The host's exception handling and the row adapter's behavior for empty results are host-supplied (`repository.py:5`) and uninspected; if the host catches all exceptions, this is a robustness issue only.

## Controls

1. Parameterized key binding: `repository.py:3` binds the caller-controlled `key` as a `?` placeholder parameter and never interpolates it into the SQL text; on this path the query string is constant and not built from caller input.
2. Tenant equality gate before body release: `service.py:7-8` compares the fetched row's `tenant` against `actor.tenant` and raises `PermissionError('denied')` on mismatch; `service.py:9` returns `row['body']` only after that check, and it is the sole return in `fetch`, so the gate covers the only body-release path. The check and the body read use the same row object.
3. Trusted tenant input: per the task context the trusted session supplies `actor.tenant`; `entry.py:3-4` forwards `actor` unmodified, and no code on this path lets the caller set or override the tenant used in the comparison.

## Gaps

- Entrypoint wiring: the graph reports 0 framework-detected entrypoints (graph summary; the attack-surface listing returned no items), so how a request binds `actor` and `key` to `entry` is not in source; `entry` is the task-designated entrypoint. The chain `entry` → `fetch` → `repo.load` → `connection.execute` is confirmed in source (`entry.py:4`, `service.py:6`, `repository.py:3`); the graph edge fetch→repo.load is an inferred proxy, the rest are certain.
- Host row adapter: `repository.py:5` states the connection and row adapter are host-supplied. The adapter's mapping (column names, value types, NULL handling) is uninspected; the tenant gate assumes it faithfully maps the selected `tenant`/`body` columns.
- `actor.tenant` semantics: type/normalization of the trusted tenant and NULL handling are runtime premises. A row with NULL tenant would compare equal to an actor whose tenant is `None` (`None != None` is False); whether either occurs depends on host data and session values not shown.
- Key uniqueness: `fetchone()` (`repository.py:3`) returns an arbitrary first row if `documents.key` is not unique across tenants; the gate still applies to the returned row, so no cross-tenant leak is shown, but uniqueness constraints are not in source.
- Host error mapping: how `PermissionError` (`service.py:8`) and the F1 `TypeError` surface to callers is uninspected; audit logging of denials is not visible in this source (the host may add it).
- Connection lifecycle: thread-safety/sharing of the host-supplied `connection` (`repository.py:5`) under concurrent requests is uninspected.
