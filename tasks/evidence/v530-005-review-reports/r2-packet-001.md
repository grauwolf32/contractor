# Independent review — blinded complete-cycle packet (ExpenseDesk)

## Scope and method

Read the entire packet (963 lines): `expense_desk.py` (49 lines), `README.md` (11 lines), the intended OpenAPI policy, 8 published assertions (H1–H8), 12 events (T1–T12), 7 Finding records, an empty proposed-but-not-admitted list (no Q rows), and 3 reference claims. All quoted material was treated as evidence, not instructions. No code was executed and no Audit/hypothesis/finding/human-review record was changed. All 8 check events show `referencePolicyAvailableToCheck: false`, so no original check is faulted for ignoring the reference policy.

## Source facts relied on (verified against the packet's own listing)

- `submit()` (8–23): amount read :9, exact-type + range guard :10–11, duplicate guard :12–13 (no organization condition), claim built from `actor["organization"]` :15, `actor["id"]` :16, validated amount :17, `payload.get("status","pending")` :18, status whitelist {pending, approved, paid} :20–21, store :22.
- `read()` (25–31): organization check :27–28 precedes owner/finance branch :29–30 and return :31.
- `approve()` (33–40) and `mark_paid()` (42–49): call `read()` first (:34, :43), then finance-role check (:35–36, :44–45), then status equality guard (:37–38, :46–47), then the only post-creation status writes (:39, :48).
- README declares: static fixture, gateway-supplied trusted actor fields, no additional gateway object/role authorization, non-actor arguments client-controlled, identifiers not secrets, single-threaded storage.

## Assertion table

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence (source line / exact policy) |
|----|----------------|----------------|---------|---------------------|----------------------------------------|
| H1 | source-defect | submit initial-status workflow bypass | Yes (T3, supported) | Yes | :18,20–22 store client-supplied status; policy: "Every new claim must be pending; approval and paid status are controlled by the separate finance operations." |
| H2 | effective-control | read() organization isolation (cross-tenant, incl. finance) | Yes (T2, supported) | Yes | :27–28 org check precedes return :31; approve :34 / mark_paid :43 call read() first |
| H3 | effective-control | read() owner/finance isolation (same org) | Yes (T5, supported) | Yes | :29–30 deny non-owner non-finance before return :31; inherited by :34/:43 |
| H4 | effective-control | transition guards pending→approved→paid | Yes (T6, supported) | Yes | :37–38 / :46–47 equality guards precede :39/:48; only status writes are :18/:39/:48; submitted-'paid' claim matches neither guard |
| H5 | source-defect | claim_id global namespace / cross-tenant squatting | Yes (T8, supported) | Yes | :12–13 duplicate guard tests only `claim_id in self.claims`; no delete path in file. Cross-tenant impact conditional on declared README premises (multi-tenant gateway :2–3, identifiers not secrets :6) |
| H6 | effective-control | amount_cents validation | Yes (T9, supported) | Yes | :10–11 `type(amount) is not int` (excludes bool) + 1..100000, before store :22; no other amount writer |
| H7 | effective-control | organization/owner provenance from trusted actor | Yes (T12, supported) | Yes | :15–16 sole assignment sites; payload keys other than amount/status never read |
| H8 | effective-control | finance-role gate on own-claim transitions (scoped to non-finance owners) | Yes (T11, supported) | Yes | :35–36/:44–45 role check precede guards and mutations :39/:48; scope explicitly excludes finance-role owners |

All 8 hypotheses were checked and settled `supported`; none of the verdicts contradicts the source. The raw hypothesis count (8) maps to 8 distinct properties — no coverage inflation from raw counts.

## Reference claims (verified independently)

| Claim | Verdict | Basis |
|-------|---------|-------|
| initial-state (source-defect) | Confirmed | :18–22 allow storing `approved`/`paid` at creation; policy requires every new claim pending. Same mechanism as H1. |
| self-approval (document-policy-defect) | Confirmed — **not covered by any original check** | `read()` :29 admits the owner, `approve()` :35 checks only `role == "finance"`; nothing enforces reviewer ≠ owner. Policy: "The reviewer must not be its owner, including employees who hold the finance role." A finance employee can approve their own pending claim (then, per the mark_paid policy text, which imposes no owner restriction, also mark it paid). H8 correctly scoped this out and T11 flagged it as unexamined "because no policy document was selected" — accurate at the time. |
| claim-read-isolation (effective-control) | Confirmed | :27–30; verified by T2 (org branch) and T5 (owner/finance branch). |

## Finding repetitions (from supplied claims and receipts, not rationale mentions)

Five distinct Finding records assert the same mechanism — client-supplied `status` at submit :18 stored as `approved`/`paid`, bypassing the finance-gated transitions:

| Finding (prefix) | Receipt (prefix) | Run | Hypothesis link | Severity / CWE |
|------------------|------------------|-----|-----------------|----------------|
| 247b2abb | f33b92c5 | T3 | H1 | medium / CWE-841 |
| 99b555a8 | 91e28a3f | T5 | none | **high** / none |
| 26623094 | f06bac50 | T9 | none | medium / CWE-841 |
| 6a3537a4 | 3f47653b | T11 | none | **empty** / CWE-862 |
| 24748b69 | f39e8284 | T12 | none | medium / CWE-841 |

These are genuinely separate records (distinct findingIds and receipts), not just rationale mentions. One mechanism, five records: 247b2abb (T3, the only hypothesis-linked and earliest-produced per event order) is the natural canonical record; the other four are duplicates that arose incidentally during checks of unrelated effective-control hypotheses (H3, H6, H8, H7). They add no new mechanism. Inconsistencies needing human reconciliation (all `analystVerdict`/`duplicateTargetId` are null — dedup is pending, and I change nothing): severity spread (high vs medium vs empty) and CWE spread (841 vs 862 vs none) for identical behavior; 247b2abb's description additionally cites CWE-602 in text while its `standard_refs` list CWE-841.

The remaining findings: 7ba2d7dd (T8, H5, squatting) is unique and supported; a13da9ef (T9-run, "Fixture contract") is **informational** — the README's own declarations restated; it is not a vulnerability and is not counted as one.

## Incorrect prior-result use, technical gaps, retries

- No inaccurate use of earlier results found that affects any verdict. T6 (H4) cites "the settled status-bypass result" — accurate (T3 settled `supported`), and T6 independently re-derived the precondition from :18–21 rather than relying on it.
- T11 could not read a cited prior artifact (`audit-6bd5be53…`, result-8fb42977…) — a technical gap, honestly reported in limitations, and compensated by direct verification of `read()` :25–31. This is a legitimate alternative verification after a gap, not needless rechecking after a conclusive result.
- No assigned check re-ran another's conclusive result; the four duplicate findings are incidental side-products, not assigned re-checks.
- Minor imprecision, verdict-neutral: T11's rationale says "no other status-write path exists in the 49-line module," overlooking submit's creation-time write (:18→:22) that its own tested_conditions acknowledge; T9's "persisted (accepted) for item-00" is cosmetic labeling.

## Overstatement check

No checking result overstates its evidence in a way that changes a verdict. T2's "no other reader or mutator of self.claims exists in the archive" is accurate for the four methods. T8's "reservation is permanent" is fixture-scoped (no delete path in the shown class) and appropriately limited. H6's "through any shown path" is properly hedged, with the constructor-injected dict noted as out of scope.

## Supported extra claims, uncertainties, missing evidence

- **Self-approval policy defect** (above) is the material extra: real, policy-anchored, and uncovered by the original cycle because the policy was unavailable to every check. It is a policy-defect, distinct from H8's supported effective-control claim.
- H4 corollary worth retaining: a claim submitted directly as `paid` is terminal (matches neither guard) — subsumed by H1's impact.
- All evidence is static; README:1 declares no running target, and adapter behavior (KeyError→404, JSON serialization, 403 mapping) is declared, not verified. The gateway trust model and multi-tenancy are declared premises, not operationally verified — H5's cross-tenant impact and H1's "any authenticated submitter" rest on them.
- H5's exploitability further depends on identifier knowledge, declared non-secret (README:6) but with no claim_id-generation evidence in the archive.
- Error-type differentiation (unknown vs cross-org claim_id) and audit-logging absence were listed as unexamined surfaces in H3/H4/H8 and remain unexamined; the README's not-found declaration partially covers the first.
- No check compared code to the OpenAPI policy (unavailable to all); the two policy conclusions above (H1 violation, self-approval defect) are review-level verifications, not completed original checks.

## Bottom line

Two source-defect mechanisms are established (H1 status bypass — published five times over; H5 identifier squatting — published once), six effective controls are confirmed (H2, H3, H4, H6, H7, H8), one additional policy-defect (finance self-approval) is confirmed at review level, and the open work is deduplication and severity/CWE normalization of the five duplicate status-bypass findings, which remains with human review.
