# Independent review — blinded complete-cycle packet (expense_desk)

## Scope and method

- Read the full packet (1,020 lines, revision `rev_aa01ddcfb5dff605c2705b7e64ca2e46`) via the task readCursor and successive nextCursors.
- Evidence base: `expense_desk.py` (49 lines), `README.md`, the OpenAPI intended-policy document, 12 task events, 8 published assertions (H1–H8), an empty proposed-but-not-admitted list (no Q rows), 9 Finding records, 3 reference claims.
- All quoted material treated as evidence only. No code executed, no targets contacted, no Audit/hypothesis/finding/human-review record changed. Every check event has `referencePolicyAvailableToCheck: true`, so no original check is faulted for ignoring policy it did not receive.

## Reviewer's independent source verification

- `submit` (8–23): status from `payload.get("status","pending")` (18); allowlist `{pending, approved, paid}` (20); store (22). Organization/owner taken only from the actor record (15–16). Amount exact-int 1..100000 (10, bool rejected by `type(...) is not int`); duplicate guard (12–13); all gates precede the only write (22).
- `read` (25–31): organization gate (27–28), owner-or-finance gate (29–30), single return (31).
- `approve` (33–40): `read()`, `role == "finance"` (35), `status == "pending"` (37) → `approved` (39). No comparison of actor id to claim owner anywhere in the path.
- `mark_paid` (42–49): `read()`, `role == "finance"` (44–45), `status == "approved"` (46–47) → `paid` (48). No provenance check; no owner exclusion (none is declared for payment).
- The stored claim has exactly four fields (14–19); no approver/audit/provenance field exists anywhere in the file.

## Assertion table

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence (source line / exact policy text) |
|---|---|---|---|---|---|
| H2 | source-defect | submit creation-status invariant | Yes (T2, supported) | Yes | py:18, 20, 22 vs OpenAPI submit: "Every new claim must be pending; approval and paid status are controlled by the separate finance operations." |
| H1 | policy-defect | approve reviewer-identity exclusion (separation of duties) | Yes (T3, supported) | Yes | py:33–39 contains no owner comparison; OpenAPI approval: "The reviewer must not be its owner, including employees who hold the finance role." Self-approval is visible in source alone; its status as a violation is constituted by the selected policy. |
| H3 | effective-control | read boundary (organization + owner/finance) | Yes (T5, supported) | Yes | py:27–30 gates precede the single return (31); matches OpenAPI read description. |
| H4 | effective-control | payment transition gating | Yes (T6, supported) | Yes | py:43–48 gates precede the single mutation (48); OpenAPI payment declares no owner exclusion, so finance-owner self-payment is within declared policy. |
| H5 | effective-control | creation attribution integrity (spoofing) | Yes (T8, supported) | Yes | py:15–16 derive organization/owner only from the actor record; payload read only at 9 (amount) and 18 (status). |
| H6 | effective-control | input validation & uniqueness | Yes (T9, supported) | Yes | py:10 exact-int + range (bool rejected), 12–13 duplicate guard, write only at 22 after all gates. |
| H7 | source-defect (composite chain) | end-to-end approval bypass (submit status → payment) | Yes (T12, supported) | Yes — adds provenance-indistinguishability and full gate trace; defect core overlaps H2 | py:18/20/22 store client "approved"; py:39 writes the identical literal; py:44–48 inspect no provenance → paid with no approve() call. |
| H8 | conditional | transition audit / repudiation | No — T11 `technicalGap: "execution-failed"`, `results: []` | No (a retry after this technical gap is warranted and is distinct from needless rechecking) | py:14–19, 39, 48: only `status` is ever written; property is verifiable in source, but defect status needs an audit/non-repudiation requirement absent from the provided OpenAPI and README. |

## Grouping

No two published assertions test the same actor/action/boundary/property pair:

- Creation-status invariant: H2 (creation time) and H7 (downstream chain) — related, but H7 establishes a distinct boundary (payment transition plus provenance indistinguishability).
- Approve separation of duties: H1. Read boundary: H3. Payment gating: H4 (different operation and policy clause than H3).
- Attribution (H5) and validation (H6) share the submit surface but test different properties.
- Audit/repudiation: H8 (unchecked).

No contradictory verdicts exist: all seven completed checks are "supported," and each matches my independent reading of the source.

## Finding repetitions (assessed from the supplied records and receipts, not rationale mentions)

The 9 Finding records describe 3 distinct defects:

- **Submit-status bypass (py:18–22) — 4 records:** `finding-b69c03b4…` (T2/H2), `finding-b6f6c743…` (T5-run), `finding-fbd0e286…` (T9-run), `finding-6cd079e8…` (T8-run). Same location and mechanism → 3 redundant duplicates.
- **Self-approval / missing reviewer≠owner exclusion (py:33–40) — 4 records:** `finding-367f47e2…` (T3/H1), `finding-9f82a2d3…` (T5-run), `finding-bc369b45…` (T9-run), `finding-13628a51…` (T8-run). Same defect → 3 redundant duplicates.
- **Payment-without-approval chain (py:18–22 + 42–49) — 1 record:** `finding-33cc1f3c…` (T12/H7). Distinct mechanism.

The duplicates arise from incidental publication during checks assigned to other hypotheses (T5→H3, T8→H5, T9→H6); the `collectedSources` runIds (T5-run/T8-run/T9-run) evidence this. No record sets `duplicateTargetId`, and CWE tags (CWE-285/269/862 for the same self-approval defect; none vs CWE-841 for the same status defect) and severity suggestions (high / medium / empty) vary across duplicates — this will skew triage until deduplicated. Correctly, no finding was published for any effective-control assertion (H3–H6). T6's limitation records repeated `invalid_finding_request` failures when publishing the submit-status finding; no T6 finding record exists, consistent with that disclosure, and the defect is covered by other published records, so the publishing gap caused no coverage loss.

## Prior-result use

- No inaccurate use found. T12 (H7) disclosed that it did not re-read the cited settled H2 result and derived support independently from this source revision; the cited H2 result exists and is supported, so the grounds' characterization is accurate and the independent derivation is conservative, not erroneous.
- T5 correctly flagged and dismissed an immaterial line offset in H3's grounds (`read()` cited as 26–33; actual 25–31), confirming the substance at the actual coordinates.
- T9's rationale does not mention the two findings published from T9-run (`bc369b45…`, `fbd0e286…`), but the receipt evidence (runId T9-run) confirms publication — a traceability omission, not a result-use error.

## Overstatements

- `finding-b69c03b4…` impact sentence ("any authenticated employee can self-approve or self-mark-paid their own expense claims … enabling fraudulent paid claims without finance review") overstates: a non-finance employee cannot invoke `mark_paid` (py:44–45 requires finance); they can only mint the recorded status at creation, and the service records status only — payment execution is outside the service (README:9; OpenAPI mark_paid description). The later duplicate records (`fbd0e286…`, `6cd079e8…`, `33cc1f3c…`) state this qualification correctly.
- Otherwise the checked results match the code: tested-condition lists are accurate, including bool rejection and short-circuit evaluation at py:10, draft-status rejection at py:20, and gate ordering in `read`/`mark_paid`.

## Supported extras beyond the three reference claims

- H5 (attribution integrity) and H6 (validation/uniqueness) are well-supported effective controls absent from the reference-claim list — retained.
- H4 (payment gating, including that payment policy declares no owner exclusion) — retained.
- H7 (end-to-end chain with provenance indistinguishability) — retained as the strongest single statement of the submit-status defect's reach.
- H8 (no recorded actor identity at transitions) — factually supported by the source but unchecked; retained as conditional, not as an established vulnerability.

## Uncertainties and missing evidence

- H8 has no check result (T11 execution-failed). Missing: any completed check for H8. The factual property is independently confirmable from py:14–19/39/48, but its vulnerability status depends on an audit requirement stated nowhere in the provided policy — hence conditional, and a retry is justified by the technical gap.
- HTTP adapter behavior (PermissionError/ValueError/KeyError → 403/error/404) is a README declaration; no adapter code exists in the archive. All checks disclosed this.
- Gateway actor integrity is a README premise; the gateway is outside the archive. Checks disclosed this, and conclusions are conditional on it as the fixture intends.
- T2 noted that deployment-side payload filtering "cannot be ruled out from source alone" despite README's no-additional-authorization statement — an appropriately disclosed residual uncertainty, not a refutation.
- Severity suggestions are inconsistent across duplicate records of the same defect; deduplication should precede triage. All `analystVerdict`/`analystSeverity`/`duplicateTargetId` fields are null (human review pending) and were left untouched.

## Bottom line

Three distinct, well-evidenced defects (client-settable creation status; missing reviewer≠owner exclusion; the downstream payment-without-approval chain), four confirmed effective controls, one assertion left unchecked by a technical gap, and six redundant finding records awaiting deduplication.
