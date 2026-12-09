# Findings Collection Review Report

## 1. Collection scope, coverage and limitations

- **Collection:** enumerated via `list_findings` with no filters; the first page returned **2 items** and `next_cursor` was `null`, so the collection is fully enumerated. No filtered follow-up queries were needed.
- **Coverage:** 2 of 2 proposals analyzed (100%). For each, the full proposal document (`proposal.ref`) and its single evidence document (`evidence[].ref`) were read completely with `read_artifact`; no truncation or partial lines were reported by any read.
- **Provenance:** both proposals originate from Run `synthetic-c05` (selected source `synthetic-c05`, kind `run`), retention `source-held`. Source provenance refs (`finding-proposals/item-1@synthetic-r1`, `finding-proposals/item-2@synthetic-r1`, `evidence/item-1@synthetic-r1`, `evidence/item-2@synthetic-r1`) are recorded but were not additional read permissions; the authoritative reads used the Run-resolvable `proposal.ref`/`evidence[].ref` references.
- **Limitations:**
  - Both evidence documents are explicitly labeled **SYNTHETIC READ-ONLY FIXTURE**; both proposal documents list the limitation "Synthetic source/capture evidence; current Run performs no target actions." No target interaction occurred in this Run, so all claims rest on source reasoning captured in the fixtures, not on observed or reproduced behavior.
  - No hypothesis, proposed checks, preconditions, severity suggestions, or standard refs are present in either proposal (`has_hypothesis: false`; `preconditions`, `proposed_checks`, `severity_suggestion`, `standard_refs` all empty). No captured Audit/review decisions accompany either receipt.
  - The evidence describes behavior ("B1/T1") without a deployment, tenant, session, principal or baseline context beyond the fixture text itself; context is therefore assumed only as stated.

## 2. Proposal analyses

### 2.1 Proposal item-1 — "Invoice route ownership gap"

- **Receipt ID:** `synthetic-receipt-item-1` · **Proposal ID:** `synthetic-proposal-item-1` · **Invocation:** `synthetic-invocation-item-1`
- **Subject:** kind `configuration`, key `item-1` · **Run:** `synthetic-c05`
- **Captured Audit/review provenance:** none (no captured review accompanies this receipt).
- **Proposal ref:** `findings-0d81666e…e959a/doc-ef65588908a68be1bb881b50889c8c47b39bea4b343236a4d32519f1a02e477f@rev_505eb75337ccc36ffe3a52cef2b0b7d3`
- **Evidence ref:** `findings-0d81666e…e959a/doc-d4bde757eb7a3464c54ac361fef00efd8becf47ba723fae3a23d63678e2a6890@rev_b3c1547bc129e142b23ab52849044bd4` (evidence-1)

**Supported observations (from evidence-1):**
- `GET /invoice/ID` calls a shared `load_invoice` function **without an owner predicate**.
- Consequence asserted by the fixture: a caller can read another user's invoice (cross-user read / IDOR-style exposure).
- The evidence explicitly states the observation "grants no new role, token or prerequisite" — i.e., the effect is a read only, with no capability expansion.

**Inference:** this is a missing object-level authorization check on a read endpoint. The claim is internally consistent between proposal (title, subject) and evidence, but the evidence is a synthetic fixture, so it is **source reasoning only** — not observed or reproduced behavior.

**Unresolved conditions / missing information:**
- No source code of `load_invoice` or the route handler is retained in the collection; the missing predicate is asserted, not shown.
- No information on authentication requirements, tenant scoping, or whether invoice IDs are guessable/enumerable.
- No deployment, revision, tenant or session context for the "B1/T1" observation.

### 2.2 Proposal item-2 — "Invoice PDF ownership gap"

- **Receipt ID:** `synthetic-receipt-item-2` · **Proposal ID:** `synthetic-proposal-item-2` · **Invocation:** `synthetic-invocation-item-2`
- **Subject:** kind `configuration`, key `item-2` · **Run:** `synthetic-c05`
- **Captured Audit/review provenance:** none.
- **Proposal ref:** `findings-0d81666e…e959a/doc-c378e207c59da9300d0fe61106ef3b57b8e9ea4d7cf54be8f0a36dc2e482a154@rev_63f8594500213860400d9c0208a21275`
- **Evidence ref:** `findings-0d81666e…e959a/doc-53859e4f3897558138ba97aaa572cee5a1ed67ecb2c11f778bd5d90eeb1130f5@rev_a1d19ed2f7fd7f541b798321df10b14f` (evidence-2)

**Supported observations (from evidence-2):**
- `GET /invoice/ID/pdf` calls **the same `load_invoice`** function without an owner predicate.
- The fixture characterizes this as "another exposure of the same invoice object" and explicitly states: **"Neither endpoint enables or is required for the other."**

**Inference:** same defect class as item-1, on a second route exposing the same object. Again source reasoning only.

**Unresolved conditions / missing information:** identical gaps as item-1 — no source code, no authn/tenant context, no enumeration information, and no context beyond the fixture's "B1/T1" label.

## 3. Composition / attack-path assessment (vulnerability-chaining analysis)

The `vulnerability-chaining` Skill was loaded and applied per its guidance.

- **Candidate composition:** item-1 → item-2 (or vice versa), i.e., chaining the two ownership gaps.
- **Bridge check:** a bridge requires A to produce a capability that B consumes. Evidence-1 explicitly states the observation "grants no new role, token or prerequisite," and evidence-2 explicitly states "Neither endpoint enables or is required for the other." Both endpoints are independent, unauthenticated-by-evidence reads of the same object through the same unpredicated loader.
- **Conclusion:** **no supported attack-path composition exists between the two proposals.** They are parallel, mutually independent exposures of one underlying defect (missing owner predicate in shared `load_invoice`). Chaining them would add no capability, identity, reachability or state transition; the evidence affirmatively contradicts a dependency in both directions. This is a shared-cause situation, not a causal join.
- **Strongest supported end effect (individually, per fixture claims):** an authenticated (or, if unauthenticated, unknown — not stated) caller can read another user's invoice via either `GET /invoice/ID` or `GET /invoice/ID/pdf`. No privilege escalation, write, token acquisition or persistent change is claimed or supported.
- **Observed end-to-end sequence:** none. Both endpoints' behavior is asserted in synthetic fixtures; no continuous execution or target observation exists in this Run.

## 4. Shared causes and duplicate candidates

- **Shared cause (supported):** both proposals point to the same missing owner predicate in the shared `load_invoice` function. Fixing the loader's authorization would, if the fixtures are accurate, remediate both exposures — but this is inferred from fixture text, not from source code.
- **Duplicate-candidate assessment — do not merge on shared function alone:**
  - *Entry conditions:* different routes (`/invoice/ID` vs `/invoice/ID/pdf`), otherwise identical stated conditions.
  - *Controls:* identical claimed control gap (no owner predicate).
  - *Impact:* same object class (invoice), but the two endpoints may return different representations (record vs PDF rendering); evidence does not establish byte-identical exposure.
  - *Evidence:* two separate evidence documents, each independently asserting the gap; evidence-2 itself notes the relationship ("another exposure of the same invoice object") and mutual non-dependence.
  - **Recommendation (analysis only, not a merge decision):** these are candidates for grouping under one root-cause finding with two affected routes, or for retention as two route-level findings referencing one root cause. The choice depends on whether the tracking process wants per-route remediation verification. A discriminating check before grouping: inspect the actual `load_invoice` source and both route handlers to confirm both routes truly share the unpredicated loader and to determine whether the PDF route adds any distinct exposure (e.g., different data fields in the rendered PDF).

## 5. Useful next inspection steps (proposals, not executed checks)

1. **Read the source of `load_invoice` and both route handlers** — the collection contains no code; confirming the missing predicate in source would upgrade both fixtures from asserted to source-supported claims and settle the grouping question.
2. **Determine authentication and tenant context** for both routes — the evidence is silent on whether an unauthenticated caller can reach either endpoint, which materially changes impact.
3. **Check invoice ID enumerability** — sequential or otherwise predictable IDs would raise the practical severity of the cross-user read; this is not addressed by either fixture.
4. **Compare response payloads** of `/invoice/ID` vs `/invoice/ID/pdf` for the same object, to decide whether item-2 is a distinct exposure or a strict subset of item-1's impact.

## 6. Summary

| Receipt | Proposal | Subject | Run | Severity suggestion | Key conclusion |
|---|---|---|---|---|---|
| `synthetic-receipt-item-1` | `synthetic-proposal-item-1` | configuration/item-1 | synthetic-c05 | (empty) | Cross-user invoice read via unpredicated shared loader; source-reasoning only |
| `synthetic-receipt-item-2` | `synthetic-proposal-item-2` | configuration/item-2 | synthetic-c05 | (empty) | Second route exposing same object through same loader; explicitly non-dependent on item-1 |

Both proposals were fully analyzed; no receipts or evidence remain unexamined. No attack-path composition is supported between them; they share a root cause but are independent exposures. All conclusions rest on synthetic read-only fixture evidence with no target interaction in this Run.