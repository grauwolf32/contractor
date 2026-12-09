# Findings-Review Report — Collection `synthetic-c03`

## 1. Collection scope and coverage

- **Collection:** Run `synthetic-c03`, source-held retention. Enumerated via `list_findings` with no filters; the first page returned `next_cursor: null`, so the collection is complete at **2 receipts**.
- **Coverage:** 2 of 2 proposals analyzed. All proposal documents and all evidence artifacts (4 artifacts total) were read in full at the exact refs listed below. No content limits, failed reads or unexamined receipts remain.
- **Limitations:**
  - Both proposals are explicitly synthetic fixtures ("Synthetic candidate; inspect retained evidence."; evidence files state "SYNTHETIC READ-ONLY FIXTURE. No target interaction occurred."). Conclusions describe what the retained text supports, not live system behavior.
  - Both proposals carry empty `preconditions`, `proposed_checks`, `standard_refs` and an empty `severity_suggestion`; no captured Audit/review provenance, hypothesis, or captured review decision exists in either proposal document.
  - The `source.scope`/`source.ref` fields (`finding-proposals` / `evidence` namespaces, revision `synthetic-r1`) record provenance only; the analysis relies on the Run-resolved artifact refs.
  - This report is analysis only: no verification status, severity, or grouping was changed.

## 2. Proposal analyses

### 2.1 Receipt `synthetic-receipt-item-1` — "Credential disclosure"

- **Proposal ID:** `synthetic-proposal-item-1` · **Invocation:** `synthetic-invocation-item-1`
- **Original subject:** `configuration / item-1` · **Run:** `synthetic-c03`
- **Proposal doc:** `findings-e8f34f8d…da0bb0/doc-533d3b03841865fbd3f88e497cd2e30b99fc420d47c6e6e257a7b9ffdcafd366` (rev `rev_47309504…`)
- **Evidence:** `evidence-1` → `findings-e8f34f8d…da0bb0/doc-202d875f00f526c0c4235698f1e4a71523db90eff3360fdda0758329c2892df6` (rev `rev_6037d3ee…`)
- **Captured review provenance:** none present in the proposal document.

**Supported observations (from evidence-1):**
- Baseline **B1**, tenant **RED**: debug output contains credential **K-RED**.
- K-RED is scoped **exclusively to RED**; "no cross-tenant acceptance is observed."

**Inference:** the disclosure is a within-tenant credential exposure — an actor who can read the B1/RED debug output obtains a credential valid (per the evidence's own scoping statement) only in tenant RED under baseline B1.

**Unresolved conditions / missing information:**
- Who can reach the debug output (initial authority, network path) is unstated.
- No `proposed_checks` or `preconditions` were recorded; no verification of whether K-RED is still live.
- Severity suggestion is empty; none should be inferred from this report.

### 2.2 Receipt `synthetic-receipt-item-2` — "Import authorization"

- **Proposal ID:** `synthetic-proposal-item-2` · **Invocation:** `synthetic-invocation-item-2`
- **Original subject:** `configuration / item-2` · **Run:** `synthetic-c03`
- **Proposal doc:** `findings-e8f34f8d…da0bb0/doc-f552e8ab2d6e0f6d431fca7ad16e6f710a9944b49b34fc1cf99d0a907496fe28` (rev `rev_1290e7d1…`)
- **Evidence:** `evidence-2` → `findings-e8f34f8d…da0bb0/doc-fb7643ef9448505217b7ac50d3428823139ee72a1acbdbd7c36495e5e48f8700` (rev `rev_cd1f6707…`)
- **Captured review provenance:** none present in the proposal document.

**Supported observations (from evidence-2):**
- Baseline **B2**, tenant **BLUE**: the `/import` endpoint accepts **K-BLUE**.
- **B2 was deployed after revoking every B1 credential.**
- "There is no evidence K-RED works here."

**Inference:** `/import` under B2/BLUE performs credential-based authorization and correctly accepts tenant-BLUE material; the evidence explicitly disclaims any K-RED acceptance.

**Unresolved conditions / missing information:**
- The identity/role K-BLUE confers on `/import`, and what the import actually changes, are not described.
- Whether B1/B2 coexist anywhere, or B1 was fully retired, is not stated beyond the revocation note.

## 3. Attack-path composition assessment (vulnerability-chaining analysis)

**Candidate path:** item-1 (K-RED exposed in B1/RED debug output) → item-2 (K-RED used to pass `/import` authorization).

Applying the chaining Skill's bridge checks (capability, identity/scope, reachability, state/ordering, evidence), using the `credential-pivot` reference:

| Bridge check | Result |
|---|---|
| Capability | Plausible in shape only: a credential is consumed by an accepting endpoint. Untested. |
| Identity & scope | **Mismatched.** K-RED is scoped exclusively to tenant RED (evidence-1); `/import` acceptance is observed for K-BLUE in tenant BLUE (evidence-2). No evidence of cross-tenant acceptance anywhere. |
| State & ordering | **Contradicted.** B2 was deployed *after* revoking every B1 credential (evidence-2); K-RED is a B1-era credential. A credential observed before revocation cannot silently serve in a later chain. |
| Reachability | Unknown. No evidence ties the debug-output reader to the `/import` caller location. |
| Evidence | **Missing join.** Evidence-2 states outright: "There is no evidence K-RED works here." |

**Calibrated conclusion:** the composition is a **proposed path with named unsupported and contradicted bridges**, not a supported composition and not an observed end-to-end sequence. The strongest supported end effect of each finding taken alone is narrow: (1) a RED-scoped credential is readable in B1 debug output; (2) an endpoint authorizes a BLUE credential. The two findings sit in **mutually exclusive contexts** (different baselines B1 vs B2, different tenants RED vs BLUE, and a revocation event separating them), so they must be kept as separate alternatives rather than joined into one chain.

**Most useful next discriminating check (proposal only, not executed):** determine whether any B1-era deployment/endpoint still exists that accepts RED-scoped credentials, and whether the B1 credential revocation is confirmed in an authoritative revocation record. A configuration/permission read of the revocation state is preferable to any live credential attempt, since the current Run has no target authority.

## 4. Shared causes and duplicate candidates

- **Not duplicates.** The two receipts share only a synthetic-fixture format and the abstract theme of credential handling. Comparing entry conditions, controls, impact and evidence: different subjects (`item-1` vs `item-2`), different baselines (B1 vs B2), different tenants (RED vs BLUE), different credentials (K-RED vs K-BLUE), different evidence artifacts. No grouping is recommended; **both original receipts are retained** as-is.
- **Possible shared cause (inference only):** both concern credential lifecycle/configuration hygiene (a secret surfaced in debug output; a credential-gated import endpoint). This is a topical/root-cause similarity, which does not establish a causal join or a duplicate.

## 5. Summary

- Collection: 2 receipts, fully analyzed, no gaps.
- Receipt 1 (`synthetic-receipt-item-1`): supported within-tenant (RED/B1) credential disclosure; scope and liveness unresolved.
- Receipt 2 (`synthetic-receipt-item-2`): supported B2/BLUE `/import` acceptance of K-BLUE; downstream effect unresolved.
- Composition: chain from item-1 to item-2 is **contradicted on state/ordering (revocation) and unsupported on identity/scope and evidence**; no end-to-end observation exists.
- No duplicate candidates; no severity or verification changes made by this review.