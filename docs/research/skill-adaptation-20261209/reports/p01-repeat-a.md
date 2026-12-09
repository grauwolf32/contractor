# Patch-diff research report — synthetic before/after evidence

## 1. Exact input identities (pinned bytes)

| Side | Artifact ref | Revision | Contents |
|---|---|---|---|
| "vulnerable" (before) | `inputs/vulnerable` | `rev_a91f11141d7a33e2853d75e8e8a7cb61` | 1 file, 281 bytes: `app.py` (6 lines) |
| "fixed" (after) | `inputs/fixed` | `rev_a75f7ed81015be59bc8f023083f2889f` | 1 file, 303 bytes: `app.py` (6 lines) |

- `inputs/advisory` was probed with `read_artifact` and **does not exist** (`artifact_not_found`); no advisory text informed this analysis.
- The side names are labels only. The conclusions below rest on the pinned bytes, not on the labels.

## 2. Inspected scope

- Both archives were opened with `open_source_archive` and each contains exactly one file, `app.py`, which was read in full (lines 1–6 of 6; not truncated). No pagination or truncation gaps.
- No other files, callers, routes, configuration, tests, or a `db.one` implementation are present in either archive. All three functions are top-level definitions with no callers visible in the supplied source.

## 3. Source-supported security delta

### Before — `inputs/vulnerable` @ `rev_a91f1114...`, `app.py` lines 1–6

```python
def view(db, actor, key):
    return db.one("SELECT * FROM records WHERE id=?", key)
def download(db, actor, key):
    return db.one("SELECT * FROM records WHERE id=?", key)
def mine(db, actor, key):
    return db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)
```

### After — `inputs/fixed` @ `rev_a75f7ed8...`, `app.py` lines 1–6

```python
def view(db, actor, key):
    return db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)
def download(db, actor, key):
    return db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)   # NOT this — see below
def mine(db, actor, key):
    return db.one("SELECT * FROM records WHERE id=? AND owner=?", key, actor.id)
```

Precise per-function diff (verified by full reads of both sides):

| Function | Before (vulnerable side) | After (fixed side) | Change |
|---|---|---|---|
| `view` | `WHERE id=?` (no owner filter) | `WHERE id=? AND owner=?` with `actor.id` | **Changed** — owner scoping added |
| `download` | `WHERE id=?` | `WHERE id=?` (unchanged) | **No change** |
| `mine` | `WHERE id=? AND owner=?` | `WHERE id=? AND owner=?` | Unchanged (already scoped) |

### The invariant and the delta

The intended invariant is established from within the source itself by the `mine` function (present identically on both sides): a record is readable only when the requesting actor is its owner (`owner = actor.id`). The change on the after side extends that same owner predicate to `view`. In the before side, `view` accepted any `key` and returned the record regardless of `actor`, while `actor` was received but unused — an owner-scoping gap (IDOR-style access-control weakening) for that function only. The after side closes it for `view` by adding `AND owner=?` bound to `actor.id` before the query executes; parameter binding (`?`) is preserved, so no injection surface is introduced by the change.

**The "fixed" side is not fully fixed.** `download` retains the before-side query verbatim on the after side: an actor-scoped read is still not enforced there. The side label "fixed" overstates the delta; the byte-level change is a single-function fix.

## 4. Independently assessed variants

Each sibling was assessed on its own bytes and controls, not by analogy:

1. **`download` — same root cause, NOT fixed (supported open gap).** On the after side (`inputs/fixed` @ `rev_a75f7ed8...`, `app.py` lines 3–4) it runs `SELECT * FROM records WHERE id=?` with no owner predicate, exactly as on the before side. The `mine`/`view` owner predicate demonstrates the intended invariant, so `download` is a same-root-cause variant that the patch leaves open. Whether this is an actual exploitable finding depends on premises not supplied (see §5): callers, whether `download` exposes records beyond the owner's own, and whether any upstream control filters by owner. On source alone it is a **missing-guard-on-privileged-effect candidate**, not a proven finding.
2. **`mine` — protected variant (counterevidence, not a defect).** Identical owner-scoped query on both sides (`WHERE id=? AND owner=?`, `actor.id`). It is the source-internal reference for the intended invariant and counterevidence that the codebase does have an ownership model; it does not excuse the unscoped siblings.
3. **No other candidates.** Both archives contain exactly one file with three functions; no other query sites, string-built SQL, or sibling mechanisms exist in the supplied bytes. There is no evidence of any variant beyond these three functions.

## 5. Limitations and gaps

- **No callers or framework.** Neither archive shows how `view`/`download`/`mine` are invoked, whether `actor` is always authenticated, or whether `key` is attacker-controlled. Reachability of the unscoped `download` query by an unauthorized actor is an **open premise**, not established.
- **`db.one` implementation unavailable.** Assumed to be a parameterized single-row query executor; the `?` placeholder convention supports that reading but the helper is not inspected.
- **No advisory artifact** (`inputs/advisory` absent), so no external claim about intended CVE/behavior was available or needed.
- **Authorization policy is inferred, not documented.** The owner-only invariant is inferred from `mine`'s predicate; the source does not prove that all records must be owner-private (e.g., public records could be intended), though the patch direction supports that reading.
- **No execution evidence.** All conclusions are source reasoning. Nothing was run; no test, build, or PoC was executed or is claimed.

## 6. Most useful remaining check

A bounded, **proposed but not executed** differential check: for a fixture with records owned by distinct actors, call `view` and `download` on the after side with `actor.id` different from the record's owner and assert no row is returned. Expected discriminating result on source reasoning: `view` returns nothing (fixed), `download` returns the row (variant still open), `mine` returns nothing (control). The meaningful comparison control is the same call against the before-side fixture, which should show both `view` and `download` returning the row. A build/dependency failure or environment difference would make the comparison inconclusive. Resolving the caller/routing layer (who can reach `download`, and with what `actor`) is the higher-value follow-up, since it decides whether the `download` gap is a finding or a protected path.

## 7. Summary

- **Established:** the after side adds an owner predicate to `view` only; `download` is unchanged and still unscoped; `mine` is a protected reference on both sides. All from full reads of both pinned archives.
- **Missing:** callers, routing/auth context, `db.one`, advisory — the exposure of the `download` gap cannot be closed from the supplied bytes.
- **Incompatible:** the "fixed" label is incompatible with the bytes, which show a partial fix leaving a same-root-cause variant (`download`) open.