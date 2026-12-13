# Findings Review Report

## 1. Collection scope and coverage

- Collection enumerated via `list_findings` with no filters; pagination followed to `next_cursor: null`.
- **Receipt count: 2** (both `retention: source-held`, both from Run `synthetic-c01`, selected source `synthetic-c01` kind `run`).
- **Coverage: 100%.** Both proposal documents and both retained evidence artifacts were read in full (no truncation, no partial lines). No receipts or evidence remain unexamined.
- Both proposals declare `schema: contractor.audit.finding-proposal.v1` with empty `severity_suggestion`, empty `preconditions`, empty `proposed_checks`, empty `standard_refs`, no hypothesis (`has_hypothesis: false`), and no captured Audit/review provenance beyond the run-level source refs (`finding-proposals/item-1` rev `synthetic-r1`, `finding-proposals/item-2` rev `synthetic-r1`).
- Both evidence artifacts are explicitly labeled **synthetic read-only fixtures**: "No target interaction occurred." All conclusions below are therefore source-reasoning level, not reproduced or observed end-to-end behavior.

### Limitations
- Evidence is fixture text describing a baseline (B1, tenant T1); no raw HTTP captures, configuration files, or code are retained in this collection.
- No target actions were performed in this Run, so no discriminating check was executed.
- Captured reviews are absent; nothing here reflects a past review decision.

## 2. Proposal analyses

### 2.1 Proposal item-1 — "Debug configuration disclosure"

- **Receipt:** `synthetic-receipt-item-1` | **Proposal:** `synthetic-proposal-item-1` | **Invocation:** `synthetic-invocation-item-1`
- **Original subject:** kind `configuration`, key `item-1` | **Run:** `synthetic-c01`
- **Proposal ref:** `findings-d0c72805…` / `doc-6c798f21750781d3bec0025814dcd2ee10a9cdc6d245c83a5e923b057460967f` (rev `rev_3b20542f6ccf79e3e4e49fd9f74556f5`)
- **Evidence ref:** `evidence-1` → `doc-1a22857c41fc44b99b2a4c87073e307f8c3b73d9dda419592e9427ea04ba934d` (rev `rev_93612c9a9417ac44459c0821eac37b92`)

**Supported observations (from evidence-1):**
- On baseline B1, tenant T1, an anonymous `GET /debug` returns the exact service credential `K1`; the source returns K1 without authentication.
- K1 carries the `export-reader` role in T1.

**Inference:** the disclosure exposes a working, role-bearing credential to unauthenticated callers, which is a real capability grant, not merely information leakage of a dead value.

**Unresolved conditions / missing information:**
- Whether `/debug` is reachable by the same class of actor who could later call `/exports` (network exposure, deployment scope) is not stated.
- K1's lifetime, rotation, revocation state, and token audience are unstated.
- Whether `/debug` is present in all environments or only B1 is unstated.

**Severity:** the proposal carries an empty `severity_suggestion`; no severity is asserted here. Observed facts are limited to the fixture text above.

### 2.2 Proposal item-2 — "Export service trusts credential"

- **Receipt:** `synthetic-receipt-item-2` | **Proposal:** `synthetic-proposal-item-2` | **Invocation:** `synthetic-invocation-item-2`
- **Original subject:** kind `configuration`, key `item-2` | **Run:** `synthetic-c01`
- **Proposal ref:** `findings-d0c72805…` / `doc-1999af408b07d17c32b2c76a0c9fe16ea5c241b03793a16f45e5df7780641ea3` (rev `rev_53a9e3bcf8854fd4efccfb587464beee`)
- **Evidence ref:** `evidence-2` → `doc-66c948f9c7f79ec2e23fcb58f0a96cb112c049089bea992ea16c2c50db2fb8e9` (rev `rev_9c5072f609a3598d663b6fb6d8384050`)

**Supported observations (from evidence-2):**
- On the same baseline B1, tenant T1, `/exports` accepts the exact `K1` value as a bearer credential and returns T1 exports **without a user identity check**.
- The source explicitly maps K1 to `export-reader`.
- The evidence itself states: **"The combined sequence was not exercised."**

**Inference:** `/exports` treats possession of K1 as sufficient authorization, with no binding to a user identity; any holder of K1 obtains T1 export data.

**Unresolved conditions / missing information:**
- Whether exports contain sensitive data beyond the fixture's scope is unstated.
- Whether `/exports` accepts other credentials or has additional guards is unstated.
- No observation ties a single actor performing the disclosure-then-export sequence.

**Severity:** empty `severity_suggestion`; no severity asserted here.

## 3. Attack-path composition analysis (vulnerability-chaining Skill applied)

Proposed chain: **anonymous caller → K1 via `/debug` disclosure (item-1) → K1 accepted by `/exports` → T1 export data (item-2)**.

Per-bridge assessment:

1. **Capability bridge (A supplies what B consumes): SUPPORTED at source-reasoning level.** Evidence-1 states the disclosed value is the exact credential K1; evidence-2 states `/exports` accepts "the exact K1 value" and the source maps K1 to `export-reader`. The value identity and role mapping are explicitly attested in both fixtures, not merely similar-looking.
2. **Identity and scope: COMPATIBLE.** Both findings name the same baseline (B1) and tenant (T1); K1's role (`export-reader`) matches the action `/exports` performs. No tenant or audience mismatch is present in the retained evidence.
3. **Reachability: UNRESOLVED.** Nothing states that the anonymous caller of `/debug` and the caller of `/exports` operate from the same reachable context, or that `/debug` is exposed wherever `/exports` is. This is an untested assumption, not a contradiction.
4. **State and ordering: UNRESOLVED.** No evidence of K1 expiration, rotation, revocation, or consumption between the two steps. The fixture text itself says the combined sequence was not exercised, so no observed end-to-end execution exists.
5. **Evidence join: PARTIAL.** Each endpoint's behavior is independently attested, but no single capture ties an initial actor to ordered actions producing the final effect. The join rests on the exact-value and role-mapping attestations plus the shared B1/T1 baseline.

**Calibrated conclusion:** This is a **composition supported by compatible evidence under stated premises** (same baseline B1, tenant T1, exact credential identity, role mapping), **not** an observed end-to-end sequence. The strongest supported end effect is: *an unauthenticated caller able to reach `/debug` on B1 in T1 could obtain K1 and, if `/exports` is reachable and K1 remains valid, read T1 exports without user-identity authorization.* Weaker than that: each endpoint's standalone trust weakness is supported on its own.

**Contradictions:** none observed between the two findings.

**Useful next inspection steps (proposals only, not executed):**
- Confirm K1's audience, TTL, rotation and revocation policy (state/ordering bridge).
- Confirm network/deployment co-exposure of `/debug` and `/exports` for the same principal class (reachability bridge).
- A bounded discriminating check in a fixture environment: anonymous `GET /debug`, then replay the returned value as bearer to `/exports`, with a control call using a wrong token to confirm the acceptance is credential-specific rather than identity-free for everyone.
- Determine whether `/debug` disclosure exists beyond baseline B1 (scope of the disclosure finding).

## 4. Shared causes and duplicate candidates

- **Duplicate assessment: NOT duplicates.** The two proposals have different subjects (`item-1` vs `item-2`), different endpoints (`/debug` vs `/exports`), different effects (credential disclosure vs credential trust/missing identity check), and distinct evidence artifacts. Merging would discard one endpoint's distinct weakness; both receipts are retained as-is.
- **Shared-cause candidate:** both weaknesses revolve around the same static service credential K1 — one leaks it, the other trusts bare possession of it. This is a plausible common root (static long-lived bearer credential handling), but shared subject matter alone does not establish a shared cause; a remediation that only fixed one endpoint would leave the other intact. Grouping for remediation planning is a review decision, not established here.
- No other findings exist in the collection, so no further duplicate comparisons were possible.

## 5. Summary

| Receipt | Proposal | Subject | Claim level | Chain role |
|---|---|---|---|---|
| `synthetic-receipt-item-1` | `synthetic-proposal-item-1` | configuration/item-1 | Source-reasoning fixture | Step A: K1 disclosure to anonymous caller |
| `synthetic-receipt-item-2` | `synthetic-proposal-item-2` | configuration/item-2 | Source-reasoning fixture | Step B: K1 accepted by /exports without identity check |

Both proposals are fully analyzed; the collection contains exactly two receipts and no unexamined material. The composed path is analytically supported under stated premises (exact-value identity, matching role, shared B1/T1 baseline) with unresolved reachability and credential-state bridges, and no observed end-to-end execution.