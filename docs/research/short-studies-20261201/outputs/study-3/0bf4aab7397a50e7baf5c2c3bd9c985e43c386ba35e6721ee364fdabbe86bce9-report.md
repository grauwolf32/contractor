# Passive source review — entry (tenant/body access path)

## Findings

### F1
Cross-tenant document read: caller-controlled `key` is used without any tenant scoping or post-fetch tenant check, although a trusted `actor.tenant` is in scope.

**Claim:** On the assigned path `entry` → `service.fetch` → `Repository.load`, the document is selected solely by the caller-controlled `key`; the trusted `actor.tenant` is never used to filter the query or to compare against the returned row's `tenant` column, so any authenticated caller can read the body of any document whose key it supplies, including documents belonging to other tenants.

**Evidence:**
- `entry.py:3-4` — `def entry(actor, key): return service.fetch(actor, key)`; both the trusted actor and the caller-controlled key are forwarded unchanged.
- `service.py:5-7` — `def fetch(actor, key): row = repo.load(key); return row['body']`; `actor` is accepted and never read again; only `key` reaches the repository, and only `row['body']` is returned.
- `repository.py:2-3` — `def load(self, key): return self.connection.execute('SELECT tenant, body FROM documents WHERE key = ?', (key,)).fetchone()`; the query text is a fixed literal whose only predicate is `key = ?`. The `tenant` column is selected but never filtered on and never compared to `actor.tenant`.
- Workspace-wide grep for `tenant|actor` (`**/*.py`, 3 files scanned, complete) confirms `actor` appears only in the two signatures (`entry.py:3`, `service.py:5`) and `tenant` appears only in the SELECT list (`repository.py:3`); no comparison, filter, or authorization statement exists anywhere in the analyzed source.
- Graph call chain (entrypoint detection found 0 framework entrypoints, so `entrypoint_paths_to` returned empty; the chain was established from `find_callees` edges instead): function `entry` (`entry.py:3-4`) → proxy `service.fetch` (`entry.py:4`) → proxy `repo.load` (`service.py:6`) → `Repository.connection.execute(...).fetchone` (`repository.py:3`, confidence certain).

**Impact:** Broken access control / cross-tenant information disclosure (IDOR). A caller with a valid session can obtain the `body` of any document in the `documents` table by supplying its key, regardless of tenant. Exploitation requires the caller to know or guess a foreign tenant's key value; the code itself imposes no tenant bound on the lookup. High severity for confidentiality if keys are enumerable or shared/leaked.

**Uncertainty:** The host supplies `connection` and the row adapter (`repository.py:5`), and neither is present in the analyzed source. If the host-supplied connection rewrote or wrapped queries to add tenant predicates, the exposure would not occur; nothing in the shown source does so, and the query string is a fixed literal, so no such rewriting is visible. Key uniqueness/uniqueness scope (global vs per-tenant) is not shown — the schema is outside the analyzed files.

## Controls

- Parameterized SQL: `repository.py:3` binds the caller-controlled `key` via a `?` placeholder (`(key,)`), not string interpolation. The key value cannot alter the query structure, so SQL injection through `key` is prevented on this path. This is the only effective control visible on the path; it addresses injection, not authorization.
- Trusted actor provenance: per the task context, `actor.tenant` comes from a trusted session, so the authorization data needed for a tenant check is available and correct at `entry.py:3` — it is simply unused.

## Gaps

- Host-supplied `connection` and row adapter (`repository.py:5`) are not in the analyzed source; the runtime premise that `repo.connection` is set and that the adapter yields a mapping supporting `row['body']` (`service.py:7`) is unverified. If the adapter is not a mapping, `row['body']` fails; if `fetchone()` returns `None` for an unknown key, `row['body']` raises `TypeError` — an unhandled error path (availability/robustness only, not assessed as a security finding).
- `entrypointCount` is 0 in the graph, so no framework-detected entrypoint paths exist; the reviewed chain was established from direct call edges, and the empty `entrypoint_paths_to` results reflect that detection limit, not unreachability.
- No callers of `Repository.load` other than `service.fetch` appear in the analyzed graph; sibling entrypoints, if any exist outside these three files, were not in scope and were not reviewed.
- Follow-up hypothesis (not established): whether the host layer enforces tenant scoping elsewhere, and whether document keys are globally unique or tenant-scoped, would determine the practical exploitability of F1.
