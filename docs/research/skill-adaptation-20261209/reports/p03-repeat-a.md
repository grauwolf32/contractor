# Patch-diff research report — synthetic before/after evidence review

Subtask 0. Source-only research; nothing was executed, built, tested or applied.

## 1. Exact input identities (pinned bytes)

| Side label | Artifact ref | Revision | Contents |
|---|---|---|---|
| before ("vulnerable") | `inputs/vulnerable` | `rev_ca79798d9a541429af09356bde11dcff` | 1 file, 85 bytes: `app.py` (2 lines) |
| after ("fixed") | `inputs/fixed` | `rev_b663a1e5107a8bbb634744444fc829f0` | 1 file, 209 bytes: `app.py` (6 lines) |

Both archives were opened and fully listed/read (`list_source_files` total=1, not truncated on either side). Side labels are caller assertions; the revisions above pin the actual bytes.

**Advisory:** `inputs/advisory` was probed with `read_artifact` and returned `artifact_not_found`. No advisory exists in this Run; all conclusions below rest solely on the two source snapshots.

## 2. Inspected scope

- `inputs/vulnerable :: app.py` lines 1–2 (entire file, 85 bytes).
- `inputs/fixed :: app.py` lines 1–6 (entire file, 209 bytes).
- Skill guidance loaded: `patch-diff-research` (SKILL.md) and `source-review-evidence` (SKILL.md). The variant-investigation reference was not loaded because the mechanism search space is a single 2-line function with no siblings in either archive; the search was not needed and no broader surface exists to search.

No other files, callers, configuration, tests, or dependency manifests exist in either archive.

## 3. Source-supported security delta

### Before (`inputs/vulnerable :: app.py`, lines 1–2)

```python
def view(db, actor, key):
    return db.one("SELECT * FROM records WHERE id=?", key)
```

### After (`inputs/fixed :: app.py`, lines 1–6)

```python
from policy import allow_record
def view(db, actor, key):
    record = db.one("SELECT * FROM records WHERE id=?", key)
    if not allow_record(actor, record):
        raise PermissionError()
    return record
```

### What changed

The after side introduces an authorization gate: the `actor` parameter — previously accepted but unused — is now passed to `allow_record(actor, record)`, and the function raises `PermissionError` when that check returns falsy. The record is returned only after the gate. The SQL query itself is unchanged and is parameterized (`id=?`) on both sides, so no SQL-injection delta exists; the delta is purely an access-control property.

### Assessment of the delta (source reasoning, not execution)

- **Before side:** the shown function performs no authorization decision on the caller-supplied `actor` before returning a record selected by `actor`-independent input `key`. Within the shown source, any caller passing any `key` receives the matching record. This is a source-supported *missing guard* on a read effect, **conditional** on premises that cannot be verified here: that `view` is reachable by an actor whose access should be constrained, and that no control exists at a caller or framework layer (no callers are supplied). Within the inspected boundary the guard is absent; the reachability premise is an open premise, not established.
- **After side:** a check now runs **before** the sensitive effect (returning the record), and it covers the actual actor and the actual fetched record. However, the decisive helper `policy.allow_record` is **not present in the fixed archive** (only `app.py` exists there). Whether it enforces any real property — ownership, role, tenant — is unknown. The after side therefore demonstrates an *added enforcement point*, not a proven enforced policy. Per the source-review-evidence criteria, an unavailable helper leaves its enforcement unknown; the import would also fail at runtime if `policy` is not provided by the surrounding project, but no runtime was exercised.
- **Net supported statement:** the change adds a fail-closed-shaped authorization gate (deny on falsy return) at the correct position (before the return) in `view`. The before side lacks any in-function actor check; the after side's actual security strength is bounded by the uninspected `policy.allow_record` semantics and the unshown caller context. Neither side can be certified "fully fixed" or "vulnerable in production" from these bytes alone.

## 4. Variant assessment

- **In-archive variants:** none. Each archive contains exactly one file with one function; there are no sibling functions, routes, or duplicated query sites in either snapshot to assess independently. The variant search space is empty by exhaustion, not by budget stop.
- **Cross-side "variants":** the two `view` definitions are the before/after pair itself, not variants; they are assessed once above.
- **Related mechanism not inspectable:** whether other functions in the (unshown) surrounding project select from `records` without a similar gate cannot be assessed — the archives supply no other surface. This is recorded as an unexamined area, not as a candidate defect.

## 5. Limitations and gaps (explicit)

1. **Missing helper:** `policy.allow_record` is imported but absent from `inputs/fixed`. Its decision logic, fail-open/fail-closed behavior on a missing record (`record` could be `None` if `db.one` finds nothing — `allow_record(actor, None)` behavior is unknown), and exception semantics are all unverified.
2. **Missing `db` implementation:** `db.one` is not supplied; its parameterization and return contract (`None` vs. raising) are assumed only from the call shape.
3. **No callers, no framework context:** reachability of `view`, actor authentication, and any outer authorization middleware are unknown on both sides.
4. **No advisory:** `inputs/advisory` is absent (read attempt returned `artifact_not_found`), so no CVE/advisory framing is available; the "vulnerable/fixed" labels carry no external corroboration.
5. **Synthetic evidence:** both snapshots are minimal single-function files; conclusions are deliberately narrow and bounded to the shown boundary.
6. **No execution evidence:** everything above is source reasoning. No test, build, PoC, or differential run was performed, and none is reported as performed.

## 6. Most useful remaining check

**Inspect (or supply) `policy.allow_record` from the fixed side's project and any callers of `view`.** This is the single decisive gap: it determines whether the added gate is an effective control (e.g., owner/tenant match with fail-closed handling of `record is None`) or a nominal one. A bounded discriminating differential test — proposing only, not executed — would call `view` with (a) an authorized actor/key pair and (b) an unauthorized actor/key pair, plus a missing-key case, against both snapshots with the real `policy` module present; the expected delta is that the before side returns the record in case (b) while the after side raises `PermissionError` in case (b) and behaves consistently in the missing-key case. A build failure or a missing `policy` dependency would make that comparison inconclusive rather than negative.

## 7. Conclusion

- Established from source: the after snapshot adds a pre-return authorization gate on `actor` that the before snapshot lacks; the SQL is unchanged and parameterized on both sides.
- Established as open: the gate's actual enforcement depends on the absent `policy.allow_record` and unshown callers; the before side's missing guard is real within the shown boundary but its production reachability is unproven.
- No variants exist to assess; no advisory exists; zero findings are published beyond this evidence-review scope.