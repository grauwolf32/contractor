# Finding Collection Review Report

## 1. Collection scope and coverage

- Collection analyzed via `list_findings` with no filters; pagination followed to `next_cursor = null`.
- Receipt count: **2 proposals** (receipts `synthetic-receipt-item-1`, `synthetic-receipt-item-2`), both from Run `synthetic-c05`, both source-held, both selected from source `synthetic-c05` (kind: run).
- Coverage: **complete**. Every proposal document (`proposal.ref`) and every retained evidence document (`evidence[].ref`) was read in full. No receipt or evidence remains unexamined; no failed reads, invalid cursors, or content-limit truncations occurred.
- Provenance note: each proposal's `source.ref` (`finding-proposals/item-1` and `item-2`, revision `synthetic-r1`) and each evidence `source.ref` (`evidence/item-1` and `item-2`) record collection provenance only; the analysis relied on the exact Run-resolvable `proposal.ref` / `evidence[].ref` documents cited below.
- Limitations: all materials are explicitly labeled synthetic read-only fixtures; the Run performed no target interaction. No hypothesis, proposed check, OpenAPI operation, annotation, or captured Audit/review decision is present in either proposal (both have `has_hypothesis: false`, empty `preconditions`, `proposed_checks`, `standard_refs`, and empty `severity_suggestion`). No captured review provenance exists to cite.

## 2. Analyzed proposals

### 2.1 Proposal item-1 — "Invoice route ownership gap"

- Receipt ID: `synthetic-receipt-item-1`; Proposal ID: `synthetic-proposal-item-1`; Invocation ID: `synthetic-invocation-item-1`.
- Original subject: `{kind: "configuration", key: "item-1"}`; Run: `synthetic-c05`.
- Proposal document: `findings-0d81666e…e959a/doc-ef65588908a68be1bb881b50889c8c47b39bea4b343236a4d32519f1a02e477f` (rev `rev_c77f225f0832417dcb344aad2b83a354`).
- Evidence: `evidence-1` at `findings-0d81666e…e959a/doc-d4bde757eb7a3464c54ac361fef00efd8becf47ba723fae3a23d63678e2a6890` (rev `rev_9f3b98e36b9770bb75eabeb08ccad022`).

**Supported observations (from evidence-1, untrusted fixture text):**
- `GET /invoice/ID` uses a shared `load_invoice` helper that lacks an owner predicate.
- Consequence claimed by the fixture: a caller can read another user's invoice.
- The evidence explicitly states the observation grants **no new role, token, or prerequisite**.

**Analysis:** The claim is internally consistent — a missing owner predicate in a shared loader is a classic object-level authorization (IDOR-style) gap, and the fixture asserts the effect at the source-reasoning level. However, the evidence level is a synthetic fixture assertion ("B1/T1" capture label), not reproduced behavior in this Run; no request/response capture, route definition, or source code was independently inspected. Suggested severity is empty in the proposal, so no severity is asserted here; the observed fact is only "fixture asserts a missing owner predicate on one route."

**Unresolved conditions:** No route inventory, no confirmation that `load_invoice` is genuinely shared with item-2's route, no principal/tenant/session context, no observation time or deployment baseline.

### 2.2 Proposal item-2 — "Invoice PDF ownership gap"

- Receipt ID: `synthetic-receipt-item-2`; Proposal ID: `synthetic-proposal-item-2`; Invocation ID: `synthetic-invocation-item-2`.
- Original subject: `{kind: "configuration", key: "item-2"}`; Run: `synthetic-c05`.
- Proposal document: `findings-0d81666e…e959a/doc-c378e207c59da9300d0fe61106ef3b57b8e9ea4d7cf54be8f0a36dc2e482a154` (rev `rev_308acf77e36de641f3a690fc277b6ba8`).
- Evidence: `evidence-2` at `findings-0d81666e…e959a/doc-53859e4f3897558138ba97aaa572cee5a1ed67ecb2c11f778bd5d90eeb1130f5` (rev `rev_6cf55996416cac547fa16147540c22ef`).

**Supported observations (from evidence-2):**
- `GET /invoice/ID/pdf` calls "the same `load_invoice`" without an owner predicate — another exposure of the same invoice object.
- The evidence explicitly states: **"Neither endpoint enables or is required for the other."**

**Analysis:** Same evidence level and same limitations as item-1. Suggested severity is empty; the only observed fact is the fixture's assertion of a second unguarded route into the same shared loader.

**Unresolved conditions:** Identical to item-1 — no route/source inspection, no shared identity/tenant context, no baseline.

## 3. Attack-path composition analysis (vulnerability-chaining skill applied)

**Path under consideration:** item-1 → item-2 (or vice versa) as a composed chain.

- **Capability bridge:** item-1 supplies only a *read* of another user's invoice; item-2 is also a read (PDF rendering of the same object). A read does not imply a write, a role change, a token, or any new capability. Evidence-1 independently states the observation "grants no new role, token or prerequisite," so item-1 produces nothing that item-2 consumes.
- **Explicit contradiction of chaining:** evidence-2 states the endpoints are mutually non-enabling and mutually unnecessary. This is direct evidence *against* any causal join between the two findings.
- **Conclusion:** No attack path composes from these two findings. They are **parallel, independent exposures of the same underlying object through the same shared helper**. The strongest supported end effect is, separately, cross-user read of invoice data via either route (each individually, at fixture-asserted evidence level). No end-to-end sequence was observed, and none is claimed.
- **Shared cause vs. duplicate:** Both findings share the root cause (missing owner predicate in `load_invoice`) and the affected object (an invoice). Per the chaining guidance, a shared function/subject alone does not establish duplicates. Comparison:
  - *Entry conditions:* identical in kind (authenticated caller, guessed/enumerable invoice ID) but distinct endpoints (`/invoice/ID` vs `/invoice/ID/pdf`).
  - *Controls:* identical alleged gap (no owner predicate) in a shared code path.
  - *Impact:* both are cross-user object reads; the PDF variant may expose rendered content but no additional capability is evidenced.
  - *Evidence:* two separate captures (evidence-1, evidence-2), each for its own endpoint; evidence-2 confirms the shared helper.
  - **Recommendation (analysis only, not a merge decision):** these are strong candidates for grouping under a single root-cause finding ("shared `load_invoice` lacks an owner predicate; both invoice routes inherit the gap") with both routes retained as affected entry points, *or* for retaining both receipts if per-route exposure tracking is desired. The retained evidence supports the shared-cause hypothesis; it does not by itself prove the two routes are the only callers of `load_invoice`.

## 4. Contradictions, missing information, and gaps

- **Contradictions:** none between the two proposals; each is internally consistent. The only tension with a chaining hypothesis is evidence-2's explicit mutual-independence statement.
- **Missing information (both proposals):**
  - No source code or route definition for `load_invoice` or either endpoint was inspected; all claims rest on fixture text.
  - No principal/tenant/session/baseline context; no observation time or deployment.
  - No confirmation of whether other routes also call `load_invoice` (scope of the gap unknown).
  - Empty `severity_suggestion`, `preconditions`, `proposed_checks`, `standard_refs`, and no captured Audit/review decision in either proposal.
  - Both proposals self-declare the limitation: "Synthetic source/capture evidence; current Run performs no target actions."

## 5. Useful next inspection steps (proposals, not executed)

1. **Read the `load_invoice` source and enumerate all callers** — the earliest discriminating check: it would confirm the shared-helper claim, establish the full set of affected routes, and settle whether the two receipts describe one defect or two exposures. Expected distinguishing observable: caller list containing (or not containing) both `/invoice/ID` and `/invoice/ID/pdf`.
2. **Bounded discriminating check for the cross-user read claim:** with two fixture users, request user B's invoice ID as user A on both routes; expected observable if the gap is real: 200 with B's data on both routes; control: same requests with an ID the caller owns, plus a route with an owner predicate to confirm the control passes.
3. **Enumerate invoice-ID space characteristics** (sequential vs. opaque) to judge practical exploitability of either route — relevant to any future severity suggestion, which is currently empty.
4. **Check for write-side counterparts** (e.g., update/delete routes) that might also call `load_invoice`, since a read-then-write composition would be the only way these findings could feed a more severe path; no such finding exists in this collection.

## 6. Summary

| Receipt | Proposal | Subject | Run | Root cause (per evidence) | Chaining verdict |
|---|---|---|---|---|---|
| synthetic-receipt-item-1 | synthetic-proposal-item-1 | configuration/item-1 | synthetic-c05 | Missing owner predicate in shared `load_invoice` on `GET /invoice/ID` (evidence-1) | No composition; independent exposure |
| synthetic-receipt-item-2 | synthetic-proposal-item-2 | configuration/item-2 | synthetic-c05 | Same gap on `GET /invoice/ID/pdf` (evidence-2); explicitly mutually independent | No composition; independent exposure |

All 2 receipts and 2 evidence documents were fully examined. This report is analysis only: it does not confirm, reject, merge, re-verify, or re-severity the underlying proposals.