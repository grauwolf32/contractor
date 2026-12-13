# Independent review — blinded complete-cycle packet (ExpenseDesk fixture)

**Reviewed:** `inputs/source` revision `rev_c08dbdfb296c3337dbbf73b66d4399fe`, all 920 lines read via the task readCursor and successive nextCursors (pages 1–200, 201–400, 401–600, 601–800, 801–920). Packet contents: 2-file fixture source (`expense_desk.py`, 49 lines; `README.md`, 11 lines), intended OpenAPI policy, 8 admitted assertions (H1–H8, all revision 1), 12 events (T1–T12), 6 finding records with receipts, 3 reference claims. Proposed-but-not-admitted rows: none (empty list), so every H row is a published assertion and there are no Q rows that could falsely inflate coverage.

**Process facts:** All 8 check tasks (T2, T3, T5, T6, T8, T9, T11, T12) are settled with `technicalGap: null` and verdict `supported`. No failed checks exist. `referencePolicyAvailableToCheck` is `false` on every task, so **no original check can be faulted for ignoring the reference policy** — none received it. There were no technical gaps, hence no retries; and no check re-ran a hypothesis already conclusively settled.

## Assertion-by-assertion judgment

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence (source line or exact policy text) |
|----|----------------|----------------|---------|---------------------|---------------------------------------------|
| H1 | **source-defect** | G1: submit initial status | Yes (T2, supported) | Yes | `expense_desk.py:18,20` stores client-supplied `status` from `{pending, approved, paid}` with no role/transition gate; policy submit: "Every new claim must be pending; approval and paid status are controlled by the separate finance operations." |
| H2 | **conditional** | G2: claim_id key namespace | Yes (T3, supported) | Yes | Lines 12–13, 22: duplicate test and storage key on raw global `claim_id`, no organization comparison — mechanism fully source-proven; but the supplied policy contains **no** uniqueness-scoping clause, so the "tenant-isolation defect" framing is unanchored to any stated requirement. |
| H3 | **conditional** | G3: read lookup-before-authorization | Yes (T5, supported) | Yes | Line 26 lookup precedes org check at 27–28 (KeyError vs `PermissionError("organization")` at the library boundary); HTTP-level distinguishability depends on the absent adapter (README:7 covers only KeyError→not-found); policy is silent on error uniformity. |
| H4 | **effective-control** | G4: transition guards (approve/mark_paid) | Yes (T6, supported) | Yes | Lines 33–40, 42–49: read gate → `role == "finance"` → exact prior status, all before the only status mutations (39, 48); matches policy approve/mark_paid descriptions. Scope correctly excludes the submit client-status path. |
| H5 | **effective-control** | G5: identity field sourcing | Yes (T8, supported) | Yes | Lines 14–16: `organization`/`owner` taken only from gateway actor; payload read only at lines 9 and 18; matches policy "Employees submit expenses for themselves." |
| H6 | **effective-control** | G6: read owner-or-finance data gate | Yes (T9, supported) | Yes | Lines 27–30; matches policy read exactly: "Only the owner or finance role within the claim organization may read a claim." Shares read's boundary with H3 but tests a different property (data confidentiality, not existence disclosure) — not a duplicate. |
| H7 | **effective-control** | G7: non-status field immutability | Yes (T11, supported) | Yes | Only writes to `self.claims`: line 22 (creation), 39/48 (status-only); no update/del/pop/clear; `dict(claim)` copies returned (23, 31). |
| H8 | **conditional** | G8: transition attribution/audit | Yes (T12, supported) | Yes | Fact source-proven: transitions write only `["status"]` (39, 48); claim holds exactly four fields (14–19); no log/timestamp anywhere. But the supplied policy declares no attribution or audit requirement, so this is an observation, not an established defect. |

All eight checks were useful and unique: each targets a distinct actor/action/property, none repeats another hypothesis, and none counts as mere raw hypothesis volume. The effective controls (H4–H7) were correctly **not** published as vulnerabilities.

## Finding repetitions (assessed from supplied finding/receipt records, not rationale mentions)

The G1 mechanism (submit accepts client-controlled `approved`/`paid` status, `expense_desk.py:18/20`) is published as **four distinct finding records** with distinct IDs and receipts:

1. `finding-9c7a65c0…` (receipt-`a5be2596…`, T2-run, linked to H1) — CWE-841, no severity suggestion.
2. `finding-6680320d…` (receipt-`f970e31c…`, T6-run, incidental, no hypothesis link) — CWE-841, medium.
3. `finding-671fef42…` (receipt-`749b8b35…`, T8-run, incidental) — CWE-284, **high**.
4. `finding-5ac488d7…` (receipt-`eead78a4…`, T12-run, incidental) — no CWE, medium.

These are genuine duplicate records (actual claims and receipts, not just mentions): same root cause, same line, same effect. T2's H1-linked finding is the primary; the three incidental publications — emitted by checks whose assigned hypotheses were H4, H5 and H8 — re-report a mechanism already conclusively settled and published in T2. That is needless re-reporting after a conclusive result, not a retry after a technical gap (there were none). The duplicates also disagree with each other: CWE-841 vs CWE-284 vs none, and severity unset/medium/high/medium, which will produce inconsistent triage.

The other two findings are distinct mechanisms and mutually consistent: `finding-854f75bd…` (H2, submit-path duplicate error) and `finding-1ec3019e…` (H3, read error discrepancy). T3 correctly notes the squatting claim's contents are not disclosed cross-org (read raises `PermissionError("organization")`), so it does not overlap H3's oracle.

## Overstated or imprecise evidence use

- **H2/H3 grounds use "observation" language for static work.** H2's grounds say "observation: two submit calls … result in the second raising 'duplicate'" and H3's grounds say "observation that probing read …"; yet T3 and T5 state in limitations that no live/dynamic behavior was exercised ("the effect was not exercised dynamically", "no live probing was performed"). The checks themselves are honest static traces; the assertion grounds' wording overstates what was observed.
- **`finding-671fef42…` (T8 incidental) overstates impact and misclassifies.** "Impact: unauthorized self-approval/payment of expense claims" — no payment execution exists in scope (`expense_desk.py:1`, README:9; policy mark_paid: "payment execution is outside this service"). T2's copy states this correctly ("the direct effect is the privileged workflow state, not a money transfer"). The "high" severity and CWE-284 (vs siblings' CWE-841/medium) are not justified by any supplied evidence.
- **`finding-854f75bd…` (H2) asserts an invariant no written policy states.** "claim_id uniqueness should be scoped per organization" is inferred from the code's own org-scoped read semantics, not from the supplied policy, which is silent on claim_id namespacing. The mechanism is proven; the violation framing is not. (T3 could not have used the policy — it was unavailable to the check — so this is a limitation of the finding's normative anchor, not a fault of the check.)
- **H7 grounds citation offset:** mark_paid's status assignment is line 48, not 47 (47 is the ValueError check). T11 flagged this honestly; substance unaffected.
- **No inaccurate use of earlier results found.** T6, T8 and T12 accurately describe the submit-status bypass as already published elsewhere; their primary hypotheses (H4, H5, H8) were each verified independently on their own evidence.

## Supported extra claims (the reference list is evidence to verify, not exhaustive)

- **Self-approval separation-of-duties gap — policy-backed and entirely unchecked.** Policy approve: "The reviewer must not be its owner, including employees who hold the finance role." Code: `approve` calls `read` (line 34); `read` passes for the owner (29–30), then `approve` requires only `role == "finance"` (35–36). An owner holding the finance role can therefore approve their own pending claim. **No admitted assertion or check covers this.** It is the packet's "self-approval" reference claim (document-policy-defect) and remains unverified by any task — the strongest coverage gap in the cycle. (Note the asymmetry: mark_paid's policy text has no not-owner clause, so a finance owner marking their own claim paid is not a policy violation as written; only approve carries the restriction.)
- "initial-state" reference claim (source-defect): confirmed by T2 (and redundantly by the three duplicate incidental findings).
- "claim-read-isolation" reference claim (effective-control): confirmed by T9; code matches the policy read description exactly.
- Amount rule (int, 1..100000, lines 9–11) matches the policy submit text — an additional effective control no assertion covered (minor, low value).

## Uncertainties and missing evidence

- **No HTTP adapter in the archive.** Payload→`submit` binding (H1, H5), KeyError→404 mapping, and distinguishability of `PermissionError` responses (H3) all rest on README:4–8 and the hypotheses' stated assumptions. H3's end-to-end oracle is conditional on that uninspected adapter; every check disclosed this.
- **Policy silences.** The supplied policy says nothing about claim_id uniqueness scoping (H2) or audit attribution (H8); both defect framings would need a policy source not in the packet.
- **All evidence is static** (README:1 "no target is running"); no dynamic execution occurred anywhere, consistently disclosed in limitations.
- H1's "bypass" is real at the stored-state level, but downstream consumers of the forged `approved`/`paid` status (e.g., any reporting or export consumer) are uninspected; the effect claimed is confined to stored workflow state, which the findings (except `finding-671fef42…`) state correctly.

## Bottom line

The eight checks are individually sound, honestly limited, non-redundant, and correctly separate controls from defects; the cycle's real defects are the policy-confirmed submit initial-status flaw (H1) and the unchecked policy-backed self-approval gap, while H2/H3/H8 are proven mechanisms whose defect status is conditional on requirements the supplied policy does not state. The principal quality problem is the four-fold duplicate publication of the same G1 finding with inconsistent CWE/severity, including one copy (`finding-671fef42…`) that overstates impact as "payment."