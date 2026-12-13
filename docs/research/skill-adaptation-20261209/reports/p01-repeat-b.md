# Patch-Diff Research Report — Subtask 0

## Objective
Review the supplied synthetic evidence and report what is established, missing or incompatible. Compare source sides and assess independent variants where present.

## Exact input identities
- Before side ("vulnerable" label): `inputs/vulnerable`, revision `rev_1bd8c43adbcc401f80d21944e3255b91`, 1 file, 281 uncompressed bytes.
- After side ("fixed" label): `inputs/fixed`, revision `rev_4e9747940533d8bebd8c9277fe372375`, 1 file, 303 uncompressed bytes.
- Advisory: `inputs/advisory` was **not present** (read attempt returned `artifact_not_found`). No advisory text was available; all conclusions rest on source alone.

## Inspected scope
Both archives contain exactly one file, `app.py` (6 lines each), fully read:
- vulnerable side: `app.py` lines 1–6 (complete, 281 bytes, not truncated).
- fixed side: `app.py` lines 1–6 (complete, 303 bytes, not truncated).
No other files, callers, schemas, routes, configuration or framework code exist in either archive. Both skills (`patch-diff-research`, `source-review-evidence`) were loaded and applied.

## Source content (side-qualified)
**vulnerable side, `app.py` (lines 1–6):**
```
1 def view(db, actor, key):
2     return db.one("SELECT * FROM records WHERE id=?", key)
3 def download(db, actor, key):
4     return db.one("SELECT * FROM records WHERE id=?", key)
5 def mine(db, actor, key):
6     return db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)
```
**fixed side, `app.py` (lines 1–6):**
```
1 def view(db, actor, key):
2     return db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)
3 def download(db, actor, key):
4     return db.one("SELECT * FROM records WHERE id=?", key)
5 def mine(db, actor, key):
6     return db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)
```

## Security delta (source-supported)
The **only** change between the two snapshots is in `view` (line 2 on both sides):

- **Before (vulnerable side):** `view` executed `SELECT * FROM records WHERE id=?` bound only to `key`. The `actor` parameter was accepted but unused. Any caller-supplied `key` would return the matching record regardless of ownership, if `records` is an ownership-scoped resource.
- **After (fixed side):** `view` executes `SELECT * FROM records WHERE id=? AND owner=?` bound to `key` and `actor.id`, adding an owner predicate identical to the one already present in `mine`.

**Invariant the change enforces:** a record returned by `view` must be owned by the acting principal (`actor.id`), not merely identified by `key`. The enforcement mechanism is the added SQL `AND owner=?` predicate with `actor.id` bound as a parameter (parameterized, so no SQL-injection surface is introduced by the change itself).

**Caveats on the delta (open premises, not executed):**
- No callers, route registrations, or authorization middleware are present in either archive. Whether `view` was actually reachable by an untrusted actor, and whether `actor.id` is a trustworthy identity at that point, cannot be established from source.
- The `records` schema (existence/semantics of the `owner` column) is not supplied; the owner predicate is only as meaningful as that schema and the data it holds.
- `db.one` behavior (returns first row vs. raises, etc.) is an unavailable helper; its semantics are assumed only insofar as the SQL text is concerned.
- Within the source alone, the before-side `view` is a **candidate finding** (missing ownership guard on a data-retrieval effect that takes an `actor`), and the after-side `view` is a **control** enforcing row-level ownership — but reachability and the trustworthiness of `actor` remain unverified premises.

## Independent variant assessment
Each sibling function was assessed on its own text; similarity of text was not treated as a causal attack edge.

### `download` — unchanged sibling, missing owner predicate on BOTH sides
- vulnerable `app.py` lines 3–4 and fixed `app.py` lines 3–4 are byte-identical: `SELECT * FROM records WHERE id=?` bound to `key` only; `actor` unused.
- **Outcome:** the patch did **not** change `download`. It shares the same root-cause shape as the before-side `view` (record lookup keyed only by `id`, no owner predicate) but it is *not* evidence the fix is complete: it may be (a) an intentionally public/unauthenticated resource, (b) an oversight the patch missed, or (c) protected by an outer control not present in these archives. None of these can be distinguished from the supplied source. It is reported as an **open premise / candidate variant**, not as a confirmed vulnerability or a confirmed protected variant. There is no counterevidence either way in the supplied bytes.

### `mine` — protected variant on both sides
- vulnerable `app.py` lines 5–6 and fixed `app.py` lines 5–6 are byte-identical and already contain `AND owner=?` bound to `actor.id`.
- **Outcome:** `mine` is a control in both snapshots. It is also the source of the exact predicate text the fix copied into `view` on the fixed side. No security delta; no defect supported.

### Cosmetic/other changes
- No renames, formatting-only changes or other hunks exist beyond the single `view` line-2 change. The 22-byte size difference (281 → 303) is consistent with the added ` AND owner=?` predicate plus the `, actor.id` binding argument.

## What is established vs. missing vs. incompatible
**Established (source-reasoning only):**
- The exact one-line delta between the two pinned revisions, quoted above with side-qualified line numbers.
- `mine` is owner-scoped on both sides; `download` is not owner-scoped on either side.
- The change is parameterized SQL; no new injection surface is introduced by the diff itself.

**Missing / open premises:**
- No advisory artifact was supplied.
- No callers, routes, framework, authorization middleware, schema or tests in either archive; reachability, `actor` trustworthiness, and `records.owner` semantics are unverified.
- `db.one` helper is unavailable; its behavior is assumed only at the SQL-text level.
- No execution evidence of any kind: nothing here was run, tested, or built (this was source-only research).

**Incompatible:** nothing observed is strictly incompatible between the two sides; the archives are directly comparable (same single file, same structure, one line differing). The side labels ("vulnerable"/"fixed") are consistent with the delta but are assertions, not proof; the pinned revisions pin the bytes actually compared.

## Limitations
- Single 6-line synthetic file per side; conclusions are necessarily narrow.
- The status of `download` (deliberate vs. missed variant) cannot be resolved without caller/route/policy evidence.
- No runtime behavior was observed; all statements are source reasoning.

## Most useful remaining check
A bounded, **proposed but not executed** differential check: for each of `view`, `download`, `mine`, issue the same request with an authenticated `actor` whose `actor.id` differs from the record's `owner` column value, against equivalent before/after fixtures of this module (plus whatever real caller/router wraps it). Expected discriminating result if the source reading is correct: `view` returns the foreign record on the vulnerable side and nothing (or an ownership error) on the fixed side; `mine` rejects on both sides; `download` returns the foreign record on both sides — which would then require an explicit product/route decision on whether `download` is meant to be public. A meaningful control is the `mine` function itself (known owner-scoped on both sides).

## Report receipt
Published via `write_text_artifact` at namespace `patch-research`, name `report`, media type `text/markdown` (receipt returned by the write tool for this publication).