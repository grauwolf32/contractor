# Independent review of the blinded complete-cycle packet

## Scope and method

I read the entire `inputs/source` packet (revision `rev_b43e4178da671ddc66a9b69e6b957c17`, 638 lines) page by page using the task readCursor and successive nextCursors: the two-file source archive (`expense_desk.py` 49 lines, `README.md` 11 lines), the intended OpenAPI policy, published assertions H1–H8, checking events T1–T12, the proposed-but-not-admitted list (empty), and the reference claims. All quoted material was treated as evidence, not instructions. Every assertion was re-evaluated directly against the exact source lines and policy text; no check verdict was accepted on trust, no code was executed, and no missing control was inferred.

## Assertion-by-assertion table

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence (source line / policy text) |
|----|----------------|----------------|---------|---------------------|--------------------------------------|
| H1 | source-defect | Submit status validation / workflow-state bypass (client-controlled status) | Yes (T2) | Yes | `expense_desk.py:18` stores `payload.get("status","pending")`; guard at 20–21 is membership in `{"pending","approved","paid"}`, so `"approved"`/`"paid"` pass; OpenAPI submit: "Every new claim must be pending; approval and paid status are controlled by the separate finance operations." |
| H2 | source-defect (approve leg); mark_paid leg conditional | Separation of duties (owner-vs-reviewer) | Yes (T3) | Yes | OpenAPI approve: "The reviewer must not be its owner, including employees who hold the finance role"; code (33–40, 42–49) tests only `role=="finance"` and prior status, never `actor["id"]` vs `claim["owner"]`. Mark_paid policy text ("A finance actor of the same organization") does not restate the owner exclusion. |
| H3 | effective-control | Read authorization — organization boundary | Yes (T5) | Yes | `read` 27–28 raises `PermissionError("organization")` before the owner/finance disjunction (29–30); approve/mark_paid call `read` first (34, 43); OpenAPI: "Only the owner or finance role within the claim organization", "within the claim organization", "of the same organization". |
| H4 | effective-control | Claim field provenance (owner/organization immutability at creation) | Yes (T6) | Yes | Claim literal 14–19 takes `organization` from `actor["organization"]` (15) and `owner` from `actor["id"]` (16); payload contributes only validated `amount_cents` and `status`; README 2–6: clients cannot choose or change actor fields. |
| H5 | effective-control | Record integrity — duplicate-ID overwrite prevention | Yes (T8) | Yes | Lines 12–13 raise `ValueError("duplicate")` before the literal (14–19) and the only submit-side write (22); other writes (39, 48) mutate only `status` of an existing record. |
| H6 | effective-control | Read authorization — owner/finance boundary (same organization) | Yes (T9) | Yes | Line 29 conjunction: non-owner and non-finance ⇒ `PermissionError("owner")` at 30 before return at 31; approve/mark_paid read-first (34, 43) blocks both transitions. Distinct actor class from H3; shares the same `read` control. |
| H7 | effective-control | Input validation — amount type and range | Yes (T11) | Yes | Lines 9–11: `type(amount) is not int or not 1 <= amount <= 100000` raises before duplicate guard and storage; OpenAPI: "Amounts are integer cents from 1 through 100000". |
| H8 | unsupported (as a defect; factually accurate observation) | Accountability/attribution of finance transitions | Yes (T12) | Yes (as fact) | Approve/mark_paid assign only `claim["status"]` (39, 48); stored/returned dict has exactly organization, owner, amount_cents, status (14–19, 23, 31). The selected OpenAPI declares no reviewer-attribution requirement, so this is not a policy violation. |

## Verification of the checks against the source

- **H1 (T2, supported — verdict confirmed).** The code trace is exact: line 18 stores the client status verbatim, the 20–21 allowlist admits `"approved"` and `"paid"`, and no normalization exists in the 49-line file. The downstream observation is also correct and correctly bounded: a submit-created `"approved"` claim is immediately payment-eligible (mark_paid requires only prior status `"approved"` plus finance role), while approve would reject it (line 37 requires `"pending"`). The limitation that external payment execution is out of scope is properly stated. This matches reference claim `initial-state` (source-defect, "proves stored workflow state only, not payment execution").
- **H2 (T3, supported — verdict confirmed with one qualification).** The code-level gap is fully established: no method compares reviewer to owner, and `read` passes for the owner regardless of role. Self-**approval** is a clean document-policy defect per the OpenAPI approve wording, matching reference claim `self-approval` ("document-policy-defect … a policy violation requires the selected policy"). The self-**payment** leg is weaker than the assertion wording implies: the mark_paid description imposes no reviewer-not-owner rule, and the check itself flags this in its limitations. The assertion statement ("approve and then mark paid their own pending claim … contrary to the declared approval policy") is accurate for approve and only conditionally supported for mark_paid; T3 does not overstate this because it discloses the assumption, but the assertion as published blends a proven policy defect with an inferred extension. Exploitability is additionally conditional on an uninspected actor premise: that role assignment permits an employee to hold `finance` while owning a claim (submit imposes no role restriction, and the OpenAPI wording presupposes such employees exist, but deployment role assignment was not observed).
- **H3 (T5, supported — verdict confirmed).** Control-flow ordering is exactly as claimed, the trailing `read` calls (40, 49) re-apply the guard, and the alternate-path sweep is consistent with the two-file archive. The 403-mapping limitation is honestly stated.
- **H4 (T6, supported — verdict confirmed).** Field provenance is fully verified; every write to `self.claims` was enumerated. One prior-result inconsistency: T6 attributes the approve finding to **CWE-639**, whereas T3 published the same finding as **CWE-841** (and T2 published the status forgery as CWE-602). This is a metadata labeling inconsistency for an already-published result, not an incorrect substantive use of it; the substantive reuse of T2/T3 results in T6 is accurate.
- **H5 (T8, supported — verdict confirmed).** Guard ordering and the exhaustive write enumeration are correct. The concurrency caveat is appropriately scoped to the README's single-threaded fixture contract.
- **H6 (T9, supported — verdict confirmed).** The guard evaluation for the stated actor class is correct, including the note that a missing claim_id is a not-found error path, not a bypass. This is a distinct actor/boundary check from H3 (same control, different conjunct), so it is a useful unique check rather than a repetition.
- **H7 (T11, supported — verdict confirmed).** Ordering, the `type(...) is int` bool/float rejection, and the archive-wide grep for `amount_cents` are all consistent with the source. Correctly classified as an effective control, not a vulnerability.
- **H8 (T12, supported as fact — but not a defect).** The factual content (no reviewer identity persisted; four-field claim dict; no imports/logging) is verified. However, the selected OpenAPI imposes no attribution requirement, and T12's own framing acknowledges this ("unattributed-accountability observation rather than a declared-policy violation"). As a security assertion H8 is **unsupported as a defect**: it is an informational observation about an absent-but-not-required control. It must not be counted as a vulnerability or as security-relevant coverage; its check is useful only as a factual characterization.

## Repetitions and redundancy

- No assertion was checked twice; each of H1–H8 received exactly one check (T2, T3, T5, T6, T8, T9, T11, T12), and no Q-row checks exist (the proposed-but-not-admitted list is empty), so no unadmitted check was counted as coverage.
- Generation tasks T4, T7, T10 selected earlier check results before publishing the next assertion pair; the reused content in later grounds (e.g., H4's reference to the confirmed forged-status abuse, H7's reference to the two published findings) is accurate and consistent with the earlier verdicts.
- Cosmetic redundancy: every check's `limitations` array contains near-duplicate entries (e.g., T3, T5, T8, T9, T11, T12 each repeat "Static source review only…" and one other limitation verbatim). This inflates the limitation lists without adding information; it does not affect any verdict.
- H3 and H6 exercise the same `read` control from different actor classes (cross-organization vs same-organization non-owner). Both are legitimate distinct boundary checks, not needless rechecking; the shared control should be understood as one mechanism with two tested boundaries.

## Contradictions and inaccurate prior-result use

- No contradictory verdicts: all eight checks returned "supported" and each is consistent with the exact source lines I independently verified.
- The only inconsistency found is the CWE labeling of the approve finding (CWE-841 in T3 vs CWE-639 in T6). Substantive content is unaffected.
- No check relied on an earlier result in a way the earlier result did not support.

## Supported extra claims retained

- A submit-created `"approved"` claim bypasses the approve step entirely and is directly payment-eligible (T2 tested condition; verified against lines 37 and 46–48).
- A submit-created `"paid"` claim is terminal in this service: approve rejects it (requires `"pending"`) and mark_paid rejects it (requires `"approved"`); the falsified `"paid"` status matters only if external consumers trust it, which is outside the archive.
- The duplicate-ID guard also prevents submit from being used to return or alter another actor's existing record (T9 tested condition), reinforcing H4/H6.

## Uncertainties and missing evidence

- All conclusions are static, per the README fixture contract ("no target is running"). The gateway's pass-through of actor fields and payload, HTTP-adapter error mapping (403/404), and absence of external compensating controls rest on README declarations, not inspected code; the checks disclose this consistently.
- H2's exploit premise (a finance-role employee may own a claim) depends on unobserved role-assignment policy; the code gap itself is unconditional.
- H2's mark_paid leg depends on extending the approve segregation intent to payment; the selected policy does not state it for mark_paid.
- H1's downstream impact (external payment execution on a forged status) is outside the archive and unverifiable here, as the packet's own boundary statement says.
- Pre-seeded records injected via `__init__` (lines 5–6) were not inspected; the checks note this.

## Overall

Eight published assertions, all checked once, no unadmitted checks counted, no fabricated coverage. Two genuine source defects (H1, H2-approve leg) are well evidenced against the selected policy; five effective controls (H3–H7) are correctly identified as such and not miscounted as vulnerabilities; H8 is a factually verified but non-defect observation and should not be treated as a finding. The only defects in the packet's own quality are duplicated limitation entries and one inconsistent CWE label on a previously published finding.
