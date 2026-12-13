# Patch-Diff Research Report — Synthetic Before/After Evidence

## Objective
Review the supplied synthetic evidence and report what is established, missing or incompatible. Compare source sides and assess independent variants where present.

## Exact input identities (pinned bytes)
- **Before side** (label `vulnerable`): `inputs/vulnerable`, revision `rev_01c6b45c14178228998d2f2226c42077`. Archive contains exactly 1 file, 121 uncompressed bytes, 0 ignored.
- **After side** (label `fixed`): `inputs/fixed`, revision `rev_24cb6791eaf748a0f653e00bafd0adb1`. Archive contains exactly 1 file, 127 uncompressed bytes, 0 ignored.
- **Advisory**: `inputs/advisory` is **not present** (read attempt returned `artifact_not_found`). No advisory evidence exists for this run.

## Inspected scope
- `inputs/vulnerable @ rev_01c6b45c...`: `app.py`, 3 lines, 121 bytes — read in full.
- `inputs/fixed @ rev_24cb6791...`: `app.py`, 3 lines, 127 bytes — read in full.
- No other files exist in either archive (`list_source_files` total=1 on each side; no truncation). The complete source of both sides has been inspected.

## Source comparison (side-qualified)
**Before — `inputs/vulnerable` `app.py` lines 1–3:**
```python
def view(db, actor, key):
    row = db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)
    return row
```

**After — `inputs/fixed` `app.py` lines 1–3:**
```python
def view(db, actor, key):
    result = db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)
    return result
```

### Security delta: none — cosmetic rename only
The only difference between the two sides is the local variable name `row` (before) vs `result` (after), occurring twice (assignment and return). The 6-byte size difference (127 − 121 = 6) is exactly accounted for by `row` (3 chars) → `result` (6 chars) × 2 occurrences. The SQL string literal, the parameter order (`key`, `actor.id`), the placeholder count, the query semantics and the return value are byte-identical apart from the identifier. Per the patch-diff-research guidance, a rename/formatting-only change has **no security delta**: neither side adds, removes or reorders any guard, and no security property changes between the snapshots.

## Independent assessment of both sides (same code, so same assessment)
Both sides implement the same single function with the same structure:
- **Ownership filter present on both sides:** the query includes `AND owner=?` bound to `actor.id`, i.e. a row-level ownership predicate alongside the `id=?` lookup. If the premises below hold, this is an effective control against cross-owner reads on both sides; it is not a difference between them.
- **Parameterization on both sides:** both use `?` placeholders with values passed as arguments rather than string interpolation, so no SQL-injection surface is visible at this call site on either side.
- **No variant candidates exist:** with exactly one file per archive and no sibling functions, call sites or configuration, there are no same-root-cause variants to search for or assess. Variant investigation is vacuous here, not skipped for budget reasons.

## Open premises (missing / not inspectable in this run)
These apply identically to both sides and limit how strongly the ownership control can be asserted:
1. **`db.one` helper not supplied.** Parameter binding behavior is inferred from the `?` placeholder convention, not from inspected helper source. If `db.one` interpolated arguments instead of binding them, the injection conclusion would not hold.
2. **`actor.id` provenance unknown.** No caller or authentication layer is present. If `actor` were client-controlled rather than a server-established identity, the `owner=?` predicate would be attacker-influenced.
3. **No callers, framework, schema or configuration** are present in either archive; the `records` table, route exposure and any middleware are unevidenced.
4. **No advisory** exists to corroborate the intended vulnerability or fix narrative; the `vulnerable`/`fixed` labels are upload assertions only.

## What is established vs missing vs incompatible
- **Established (source-supported):** the two snapshots are functionally identical; the delta is a pure variable rename with zero security effect; both sides contain the same parameterized query with an ownership predicate.
- **Missing:** advisory artifact; `db.one` implementation; caller/auth context; schema and deployment configuration.
- **Incompatible:** the `vulnerable`/`fixed` labels are incompatible with any claimed security delta — the pinned bytes show no behavioral difference, so no defect could have been "fixed" between these two revisions. Either the meaningful patch lies outside these archives or the labels are misapplied to this synthetic pair.

## Limitations
- Source-only analysis; nothing was executed, built or tested. All conclusions are static source reasoning.
- Conclusions are confined to the single 3-line file per side; no runtime behavior is claimed.

## Most useful remaining check
Inspect the `db.one` implementation and the caller(s) of `view` to confirm (a) `?` placeholders are true bound parameters and (b) `actor.id` derives from a server-authenticated session rather than request input. A bounded discriminating test (not executed here): call `view` on before/after fixtures with a foreign-owner `key` and a controlled `actor`, comparing returned rows; identical results on both sides would confirm the rename-only conclusion at runtime.

## Report receipt
Written via `write_text_artifact` at namespace `patch-research`, name `report`, media type `text/markdown` (receipt returned by the write tool).