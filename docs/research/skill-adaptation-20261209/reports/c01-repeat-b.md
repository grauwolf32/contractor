# Findings Review Report

## 1. Collection scope and coverage

- Collection enumerated with `list_findings` (no filters). Pagination followed: `next_cursor` was `null` after the first page.
- **Receipt count: 2** (`synthetic-receipt-item-1`, `synthetic-receipt-item-2`). Both come from Run `synthetic-c01` (selected source `synthetic-c01`, kind `run`), retention `source-held`.
- **Coverage: 100%.** Both proposal documents and both evidence documents were read in full via `read_artifact` using the exact `proposal.ref` / `evidence[].ref` from the collection. No evidence remains unexamined.
- Both proposals are explicitly labeled synthetic fixtures ("Synthetic candidate; inspect retained evidence"; "SYNTHETIC READ-ONLY FIXTURE. No target interaction occurred."). No hypotheses, proposed checks, preconditions, standard refs, or captured Audit/review provenance are present in either proposal; `severity_suggestion` is empty in both.
- Limitations: the collection is small and synthetic; conclusions below are limited to what the fixture text states. No live target actions were performed in this Run.

## 2. Analyzed proposals

### Proposal 1 — "Debug configuration disclosure"

- Receipt: `synthetic-receipt-item-1` | Proposal: `synthetic-proposal-item-1` | Run: `synthetic-c01`
- Subject: `{kind: configuration, key: item-1}`
- Proposal doc: namespace `findings-d0c72805...e814d`, name `doc-6c798f21...967f`, rev `rev_3282bb28...f0ed2`
- Evidence: `evidence-1` — namespace `findings-d0c72805...e814d`, name `doc-1a22857c...934d`, rev `rev_18e75db4...7d29`
- Captured Audit/review provenance: none.

**Supported observations (from evidence-1):**
- Baseline B1, tenant T1: an anonymous `GET /debug` returns the exact service credential `K1`; the source returns `K1` without authentication.
- `K1` holds the `export-reader` role in T1.

**Inference:** the disclosure is an unauthenticated credential leak whose leaked value is a scoped service credential (read role only, per the fixture).

**Missing information:** no observation of who can reach `/debug` (network exposure), whether `K1` rotates, or whether `K1` grants anything beyond export reading. The proposal itself lists no preconditions or proposed checks.

### Proposal 2 — "Export service trusts credential"

- Receipt: `synthetic-receipt-item-2` | Proposal: `synthetic-proposal-item-2` | Run: `synthetic-c01`
- Subject: `{kind: configuration, key: item-2}`
- Proposal doc: namespace `findings-d0c72805...e814d`, name `doc-1999af40...41ea3`, rev `rev_4fb39385...5f5`
- Evidence: `evidence-2` — namespace `findings-d0c72805...e814d`, name `doc-66c948f9...8e9`, rev `rev_d9a73127...6777d`
- Captured Audit/review provenance: none.

**Supported observations (from evidence-2):**
- Same baseline B1, tenant T1: `/exports` accepts the exact `K1` value as a bearer credential and returns T1 exports without a user identity check.
- Source explicitly maps `K1` to `export-reader`.
- Evidence-2 itself states: **"The combined sequence was not exercised."**

**Inference:** `/exports` performs credential-only authorization; possession of `K1` is sufficient to read T1 exports.

**Missing information:** whether `/exports` accepts other credentials/roles, whether export data is sensitive beyond the fixture's scope, and any rate-limiting or auditing controls (not mentioned either way).

## 3. Attack-path composition analysis (vulnerability-chaining skill applied)

Proposed path: **anonymous attacker → `GET /debug` (leak K1) → present K1 to `/exports` → read T1 exports.**

| Bridge | Assessment | Evidence |
|---|---|---|
| A: anonymous reaches `/debug` and receives `K1` | Supported by source reasoning (fixture) | evidence-1 (`doc-1a22857c...934d`) |
| Capability bridge: A produces exactly what B consumes | **Supported**: both fixtures name the *exact same* credential `K1` in the *same* baseline B1 and tenant T1; evidence-2 confirms `/exports` accepts "the exact K1 value" and maps it to `export-reader` | evidence-1 + evidence-2 |
| Identity/scope match | Supported at fixture level: `K1`'s `export-reader` role is stated in both fixtures and matches `/exports`' accepted role mapping | evidence-1, evidence-2 |
| Reachability | **Unsupported / unstated**: no evidence that an anonymous external actor can reach `/debug`; only that the source returns `K1` without authentication | gap |
| State/ordering | **Untested**: evidence-2 explicitly says the combined sequence was not exercised; no evidence of rotation/revocation of `K1` between steps | gap |
| End-to-end observation | **Absent**: no capture ties the initial anonymous actor through ordered actions to the final export read in one execution | gap |

**Calibrated conclusion:** This is a **composition supported by compatible evidence under stated premises** (same baseline, same tenant, identical credential identifier `K1`, matching role mapping) — **not** an observed end-to-end sequence. The strongest supported end effect is: an actor who can anonymously reach `/debug` in baseline B1 can obtain `K1` and, per source-supported behavior, read T1 exports via `/exports` without user identity. The path is *not* contradicted anywhere in the evidence; the gaps are reachability and the unexercised combined sequence.

**Useful next inspection steps (proposals, not executed):**
1. Confirm network exposure of `/debug` (is it reachable by anonymous external callers, or internal-only?) — this is the earliest unsupported bridge.
2. Bounded discriminating check (fixture/owner validation): replay the two-step sequence in a B1/T1 fixture and capture the ordered requests/responses to convert source reasoning into observed behavior, including whether `K1` is stable across calls.
3. Check whether `/exports` accepts any other bearer credentials or roles, and whether export reads are audited — determines whether `K1` is the only pivot or one of several.

## 4. Shared causes / duplicate candidates

- The two findings are **not duplicates**: different subjects (`item-1` vs `item-2`), different endpoints (`/debug` vs `/exports`), different failure modes (credential disclosure vs credential-only authorization). Both receipts are retained as-is.
- They do share a plausible **common root theme**: a single service credential `K1` is both over-disclosed and over-trusted. That shared cause is a grouping *candidate* only; entry conditions, controls, and impact differ, so grouping would require the review owner's decision — this report does not merge or confirm.
- No other collection entries exist, so no further duplicate comparison applies.

## 5. Contradictions

None observed. The two fixtures are mutually consistent (same baseline, tenant, credential, role).

## 6. Unexamined items

None — all 2 receipts, 2 proposal docs, and 2 evidence docs were fully read. The named input artifact `inputs/findings` (rev `rev_c2fe9f00...c5ec`) was the collection descriptor and was not separately required for analysis beyond the `list_findings` enumeration, which returned the complete inventory.