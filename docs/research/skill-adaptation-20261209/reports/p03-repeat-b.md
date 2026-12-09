# Patch-Diff Research Report — Subtask 0

## Objective
Review the supplied synthetic evidence and report what is established, missing or incompatible. Compare source sides and assess independent variants where present.

## Exact input identities
| Side | Artifact ref | Contents |
|---|---|---|
| Before ("vulnerable") | `inputs/vulnerable`, revision `rev_87a449c95d39996e50745131b3190511` | 1 file, 85 bytes uncompressed: `app.py` (2 lines) |
| After ("fixed") | `inputs/fixed`, revision `rev_c652691c71f2952a455d66858902f935` | 1 file, 209 bytes uncompressed: `app.py` (6 lines) |

Advisory: `inputs/advisory` is **not present** (read attempt returned `artifact_not_found`). No advisory text was available; all conclusions rest on the two source archives alone.

## Inspected scope
- Full contents of both archives were read (each contains exactly one file, `app.py`; no truncation, no pagination).
- No other files, callers, configuration, policy modules, tests or build metadata exist in either archive.

### Before side (vulnerable, rev_87a449c…) — `app.py` lines 1–2
```python
def view(db, actor, key):
    return db.one("SELECT * FROM records WHERE id=?", key)
```

### After side (fixed, rev_c652691…) — `app.py` lines 1–6
```python
from policy import allow_record
def view(db, actor, key):
    record = db.one("SELECT * FROM records WHERE id=?", key)
    if not allow_record(actor, record):
        raise PermissionError()
    return record
```

## Security delta supported by source
**Established (source reasoning, not executed):**
1. **Authorization guard added.** The before side returns the fetched record to the caller with no check involving `actor`; the `actor` parameter is accepted but unused. The after side fetches the record, then gates the return on `allow_record(actor, record)`, raising `PermissionError` when it returns falsy. The security-relevant effect (returning the record to the caller) is now conditioned on the actor.
2. **Guard ordering.** The check runs after the SELECT but *before* the sensitive effect (return). The record is read from the database either way; on denial nothing is returned. Whether the pre-return SELECT has any side effect (e.g., audit-log writes inside `db.one`) is unknown because `db` is not supplied.
3. **Not an injection change.** Both sides use the identical parameterized query `SELECT * FROM records WHERE id=?` with `key` bound. SQL-injection is not the changed boundary; the delta is purely the authorization decision.

**Characterization:** On the before side, `view` is a plain record fetch with an unused actor parameter — a missing-authorization pattern (IDOR-shaped) *if* callers rely on `view` for access control. That premise is not evidenced inside the archives (no callers exist). On the after side, the guard is structurally present and correctly placed before the return, but its *enforcement strength is unknown* because `policy.allow_record` is not supplied.

## Independently assessed variants / siblings
- **No sibling code exists.** Each archive contains one 2- or 6-line file; a search for related instances is vacuous — there are no other functions, routes, or copies of the fetch pattern in either snapshot. Variant investigation finds zero candidates, which is absence of surface, not proof of safety elsewhere.
- **`policy.allow_record` (after side, imported at line 1):** assessed as an **open premise**, not a finding or a control. The module is not in the fixed archive, so its logic (deny-by-default? truthiness semantics? handling of `record=None` when the key does not match?) cannot be inspected. Two concrete unknowns matter: (a) if `allow_record` can return truthy for unauthorized actors, the guard is cosmetic; (b) if the key matches no row, `record` may be `None` and `allow_record(actor, None)` behavior is undefined from available source.
- **`db.one` (both sides):** also an unavailable helper; parameter binding of `key` is asserted only by the `?` placeholder convention, which is the ordinary reading of parameterized SQL and is unchanged across sides.

## What is established / missing / incompatible
- **Established:** the exact byte-level delta (guard insertion + import); guard placement before the return; the query is unchanged and parameterized on both sides.
- **Missing:** the `policy` module (after side), the `db` implementation, any caller of `view` (both sides), any configuration or framework context, and the advisory. Without callers, even the before side's "vulnerability" is a missing-guard pattern whose reachability and required policy are unproven.
- **Incompatible / caveat:** the side labels ("vulnerable"/"fixed") are upload assertions. The after side is *structurally* guarded but its protection is only as strong as an uninspected helper, so "fixed" is not established as a fully fixed state from source alone; equally, the before side is not proven exploitable without a caller that depends on `view` for authorization.

## Limitations
- Source-only analysis; nothing was executed, built or tested. No runtime behavior is claimed.
- Coverage was complete for the supplied archives (both fully read), but the archives themselves are minimal synthetic fixtures, so conclusions are correspondingly narrow.
- The absence of `inputs/advisory` removes any external claim to reconcile against.

## Most useful remaining check
Supply the `policy` module (and one representative caller of `view`) and re-inspect `allow_record`: confirm it denies by default, defines behavior for `record=None`, and is applied on every route that returns records — this is the single fact that would convert the after side's structural guard into a proven control (or expose a bypass). A bounded differential test — same `db`/`key` fixtures with an authorized and an unauthorized `actor`, comparing before vs. after return values — would empirically confirm the delta but has **not** been run here.

## Report receipt
Written via `write_text_artifact` to namespace `patch-research`, name `report`, media type `text/markdown` (receipt returned by the write tool).