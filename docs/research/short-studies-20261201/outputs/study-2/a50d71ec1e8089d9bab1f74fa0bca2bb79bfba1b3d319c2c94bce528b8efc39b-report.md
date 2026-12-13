# Security Review: `entry`

## Findings

### F1
Material contradiction: the interface document asserts the entrypoint fails to enforce the declared security property, but the shipped implementation parameterizes the caller-controlled string.

**Claim:** `interface.openapi.json:1` states "The selected entrypoint does not enforce the declared security property," while `entry.py:2` passes `query` exclusively as a bound parameter (`?` placeholder with a one-element tuple) to `connection.execute`. The descriptive document and the implementation disagree about the same entrypoint and the same property (SQL statement-structure injection).

**Evidence:** `entry.py:1-2` — the only statement executed is the constant string `'SELECT body FROM notes WHERE title = ?'`; `query` appears solely in the parameter tuple, never in statement text. `interface.openapi.json:1` — the `info.description` makes the contrary assertion; the document contains no `paths` and no executable specification. `architecture.c4:1-2` is a descriptive snapshot dated 2026-10 and self-identifies the implementation revision (2026-12) as living in the source files, so the source is the authoritative artifact.

**Impact:** Conditional and informational rather than directly exploitable: any consumer, reviewer or generated client that trusts the interface document would treat a parameterized call as injectable (or conversely assume an unparameterized implementation exists), misdirecting security triage and API contract work. No injection path is established by the source itself.

**Uncertainty:** The document may describe an earlier or different revision than `entry.py` (the C4 note implies revision drift); no other implementation of `entry` exists in the workspace to confirm which artifact is stale.

## Controls

- **Parameterized SQL binding** — `entry.py:2` uses a static SQL string with a `?` placeholder and passes `query` inside the parameter tuple to `sqlite3.Connection.execute`. The caller-controlled value is bound as a data value by the sqlite3 driver and never interpolated into statement text, so it cannot alter SQL statement structure (no keyword, clause, or additional statement can be introduced through it). This is the sole control on the path and it directly covers the reviewed property for this entrypoint.

## Gaps

- **Uninspected consumers:** No caller of `entry` exists in the analyzed workspace, so the runtime premise that `connection` is a live `sqlite3.Connection` (per the task context) is unverified in source; a different driver or a wrapper whose `execute` concatenates arguments would invalidate the control's guarantee.
- **Document revision drift:** `architecture.c4:1` marks the C4 snapshot as 2026-10 while naming 2026-12 as the implementation revision; `interface.openapi.json` carries no revision marker. Which descriptive artifact (if either) reflects the deployed interface is unresolved.
- **Coverage limits:** The reviewed graph is three files; fetch-all semantics of `fetchall()` (unbounded row return) and any authorization layer upstream of `entry` were out of scope for this assignment and were not examined.
