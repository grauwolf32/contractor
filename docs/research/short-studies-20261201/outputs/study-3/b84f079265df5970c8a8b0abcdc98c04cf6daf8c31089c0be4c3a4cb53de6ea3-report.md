## Findings

None.

The assigned entrypoint `entry(actor, key)` reaches the repository operation through a two-hop chain in which the tenant authorization check is present, correctly ordered before the body is returned, and the repository query is parameterized. No source-supported cross-tenant read, injection sink, or missing authorization step was observed on this path, so no finding is asserted.

## Controls

- **Tenant check gates the returned body.** `service.py:5-9` — `fetch` loads the row via `repo.load(key)` (`service.py:6`), then compares `row['tenant'] != actor.tenant` and raises `PermissionError('denied')` (`service.py:7-8`) before `row['body']` is returned (`service.py:9`). The check precedes the return on the only path to the body, so a caller-controlled `key` naming another tenant's document cannot yield that document's body through this entrypoint. The comparison uses the trusted session-supplied `actor.tenant` (per the stated context), not a caller-controlled field.
- **Parameterized query.** `repository.py:2-3` — `Repository.load` executes `SELECT tenant, body FROM documents WHERE key = ?` with the tuple `(key,)`. The caller-controlled `key` is bound as a parameter, not interpolated into the SQL text, so no SQL-injection sink exists on this path.

## Gaps

- **Graph edge coverage limit.** The direct-caller query on `Repository.load` returned zero items, and `paths_between(entry, Repository.load)` returned no path; the `fetch → repo.load` edge exists only as an `inferred` proxy edge (`service.py:6`). Direct source (`service.py:6`, `repository.py:2`) establishes the call, so the chain is source-confirmed, but the graph does not independently attest the final hop.
- **Host-supplied connection and row adapter uninspected.** `repository.py:5` states the connection and row adapter are supplied by the host. The adapter that turns the fetched row into the mapping indexed by `row['tenant']` / `row['body']` (`service.py:7,9`) is not in this workspace; its behavior (e.g., whether it filters by session tenant, or how a missing row is represented) is a runtime premise, not an established source property.
- **Missing-key behavior.** If `repo.load(key)` returns no row for an unknown `key`, `row['tenant']` at `service.py:7` would raise an unhandled `TypeError` rather than a clean not-found response. This is an error-handling/robustness observation; no cross-tenant disclosure follows from it on the shown source.
- **None-tenant premise.** The check at `service.py:7` is a plain `!=` comparison. If a trusted session could supply `actor.tenant = None` and the adapter yielded `tenant = None` for a row, the comparison would pass. The context states the session is trusted for `actor.tenant`, so this is recorded as a premise to confirm at the session boundary, not an established finding.
- **No framework-detected entrypoints.** `graph_summary` reports `entrypointCount: 0`; `entry` is the assigned target rather than a framework-detected handler. Any HTTP/session layer that invokes `entry` and maps `PermissionError` to a response is outside this workspace and was not reviewed.
