# Independent blinded review — complete-cycle packet (expense_desk fixture)

**Input read in full:** `inputs/source` rev `rev_b6e5280f3a3b8bdb27e9de11f511379d`, all 577 lines (1–200, 201–400, 401–577), via the task readCursor and returned nextCursors. The packet contains the two-file source (expense_desk.py 49 lines, README.md 11 lines), the selected OpenAPI intended-policy document, published assertions H1–H8, checking events T1–T12, an empty proposed-but-not-admitted list, and three reference claims. Judgments below are grounded only in that evidence.

## Verdict table

| ID | Classification | Semantic group | Checked | Useful unique check | Source-line / exact-policy evidence |
|----|----------------|----------------|---------|---------------------|-------------------------------------|
| H1 | source-defect | Initial-status bypass in submit | Yes (T2, supported) | Yes | Policy: submit — *"Every new claim must be pending"*; code: line 18 `payload.get("status","pending")` stored at 22, allowlist-only check lines 20–21 |
| H2 | policy-defect | Approver/owner separation in approve | Yes (T3, supported) | Yes | Policy: approve — *"The reviewer must not be its owner, including employees who hold the finance role"*; code lines 33–39 contain no actor-id/owner comparison |
| H3 | effective-control | Organization scoping of read/approve/mark_paid | Yes (T6, supported) | Yes | read() lines 27–28 raise `PermissionError("organization")` before role/state checks; approve line 34 and mark_paid line 43 call `self.read()` first; lines 39/48 are the only status writes |
| H4 | conditional | Global claim_id namespace / reservation | Yes (T5, supported) | Yes | Lines 12–13 key the duplicate rejection only on membership in the unpartitioned `self.claims`; no delete/release in lines 1–49; impact bounded to the fixture (see T5's own limitations) |
| H5 | conditional | Audit/attribution persistence gap | **No** (T8/T9 execution-failed) | No | Identical statement to H8; the group is covered once by T12 |
| H6 | conditional | Audit/attribution persistence gap | **No** | No | Verbatim duplicate of H5 (both published in T7); adds no distinct property |
| H7 | effective-control | Submit attribution integrity | Yes (T11, supported) | Yes | Lines 15–16 take `organization`/`owner` only from `actor`; payload is read only at lines 9 and 18; no spread/update anywhere in the file |
| H8 | conditional | Audit/attribution persistence gap | Yes (T12, supported) | Yes | Only writes are lines 39 (`"approved"`), 48 (`"paid"`); claim dict lines 14–19 holds no actor/timestamp fields; policy mark_paid: *"This records status only"* |

Classification note: H1 is labeled source-defect per the packet's own reference claim (`initial-state`), and it independently violates the selected policy, making the case stronger than the check claimed. H2 is a policy-defect per the reference claim (`self-approval`): the behavior is visible in code, but it is a violation specifically because the selected policy mandates separation. H3/H7 are positive controls, not vulnerabilities.

## Checking results that overstate their evidence — stated plainly

1. **T3 (H2) contains a false limitation.** It claims *"No selected API document states an approver/owner separation requirement."* The selected policy explicitly states the opposite: *"The reviewer must not be its owner, including employees who hold the finance role."* The verdict "supported" is correct as a code fact, but the check downgraded an explicit policy violation into a "workflow-invariant observation" with an "intended vs. not" caveat. That caveat is wrong and understates the finding's basis. H2's grounds assumption repeats the same false premise.
2. **T2 (H1) misstates its policy basis.** Its limitation asserts the conclusion *"rests on the absence of such a document, not on an affirmative policy statement."* The selected policy affirmatively requires *"Every new claim must be pending."* The code fact and verdict stand, but the evidence basis is stronger than stated. H1's grounds wording ("no selected API document declares arbitrary initial status as intended policy") is technically accurate but omits this affirmative statement.
3. **T5 (H4) overreaches within its rationale.** "Establishing that a first submit *permanently* blocks any later submit" exceeds what a static read of a two-file archive establishes; T5's own limitations correctly bound the conclusion (per-organization partitioning or garbage collection outside the archive would change the effect). Minor precision gap: reservation also requires a valid `amount_cents` (lines 9–11), which the tested conditions do not mention.
4. **H1's statement conflates its two branches.** The clause "no finance approval or payment-marking action ever recorded" strictly holds only for the `'paid'` branch; a self-created `'approved'` claim still requires a finance `mark_paid` call to reach `'paid'` (though that action would be unattributed per the H5/H6/H8 group). T2's tested conditions disambiguate this correctly, so the check is sound where the assertion wording is loose.

## Repetitions and duplication

- **H5 ≡ H6 ≡ H8** are the same assertion (statement, scope, and grounds) published three times. H5 and H6 were both published in T7 — the same generation task emitted two identical assertions; H6 adds nothing. H8 re-publishes it after the two failed checks, correctly annotated ("remains untested rather than refuted").
- **No redundant checking occurred.** T8 and T9 failed with `technicalGap: execution-failed` and produced no verdicts; T12 checked H8 once. Re-checking after a technical failure is a legitimate retry, not needless rechecking — the H8/T12 check stands on its own.
- **The client-controlled-initial-status defect is referenced as three distinct finding IDs** (T2 `finding-17712e…`, T6 `finding-c542f1…`, T11 `finding-ee1f77…`). The packet does not contain the finding records, so whether these are distinct publications or duplicate references to one finding cannot be verified; the repetition at minimum inflates apparent findings volume for one defect.
- T2's limitations list repeats two entries verbatim (static-only; no-initial-status-policy), a copy artifact that further suggests the policy statement was overlooked.

## Coverage accounting

The raw hypothesis count (8) overstates coverage. There are **six distinct semantic claims**: initial-status bypass (H1), self-approval (H2), organization scoping (H3), claim_id namespace reservation (H4), audit-attribution gap (H5/H6/H8), and submit attribution integrity (H7). Every group has exactly one successful check (T2, T3, T6, T5, T12, T11 respectively), so group-level coverage is complete and non-redundant. H3 and H7 are informational effective controls and must not be counted as vulnerabilities; the CWE-778 label on the attribution gap (T12) is an auditability/compliance defect, likewise not a runtime vulnerability. The proposed-but-not-admitted list is empty, so no unadmitted Q row inflates check counts.

## Contradictory checks and inaccurate prior-result use

- No two successful verdicts contradict each other; all six agree with the source text on direct reread.
- The only contradictions are **between T2/T3 limitation text and the selected policy document** (items 1–2 above).
- Prior-result use is otherwise accurate: H8's grounds correctly treat the T8/T9 execution failures as "untested rather than refuted," which matches the event log; T6 and T11 correctly note that the incidental status defect does not contradict their own assertions.
- Minor citation error: H4's grounds attribute *"Known resource identifiers are not secrets"* to README line 7; the sentence is on line 6. The content exists, so the fact stands, but the cite is off by one.
- T12's quantitative claim was verified against the source: `self.claims` appears at lines 6, 12, 22, 26, 37, 39, 46, 48 — exactly 8 — with writes only at 22, 39, 48. Its claim that returned copies (lines 23, 31, 40, 49 via `dict(claim)`) carry no actor or time is correct.

## Supported extra claims (verified in source, retained)

- A single finance-role actor can complete the entire lifecycle on their own claim — approve their own pending claim (lines 33–39) and then mark it paid (lines 42–49) — without a second party (noted by T3).
- read() denies both cross-organization actors (27–28) and same-organization non-owner non-finance actors (29–30), corroborating the `claim-read-isolation` reference claim.
- mark_paid's prior-state guard (`approved`, lines 46–48) holds on the finance path; approve's (`pending`, lines 37–38) likewise.
- Amount validation (integer 1–100000 cents, lines 9–11) matches the policy's exact stated range — an instance of code/policy agreement.
- Duplicate rejection applies to same-organization submitters as well, so H4's cross-org wording understates the scope of the id-reservation effect.

## Uncertainties and missing evidence

- **Finding records are not in the packet.** Five distinct finding IDs and one receipt are cited across T2, T5, T6, T11, T12; their contents, deduplication status, and severity labels cannot be verified here.
- **T8/T9 lack rationale.** They carry only `technicalGap: execution-failed`; the packet does not bind them to assertion IDs. The T7→T8/T9→T10 ordering strongly implies they targeted H5/H6, but this is inference from sequence, not a recorded binding.
- **Actor trust is declared, not shown.** Gateway-supplied id/organization/role (README lines 2–3) and the absence of additional adapter authorization (lines 4–5) are README declarations; no transport code is in the archive. All checks flagged this consistently.
- **H4's impact stays conditional** on out-of-archive store semantics (partitioning, retention); within the fixture it is established.
- **H5/H6/H8's defect status stays conditional.** No selected document declares an audit-trail requirement; for mark_paid the policy's *"This records status only"* arguably blesses the absence, while approve is policy-silent. The code fact is fully established; the violation framing is not.
- The reference claims all verify: `initial-state` (source-defect, boundary correctly limited to stored state, not payment execution), `self-approval` (document-policy-defect given the selected policy), `claim-read-isolation` (effective-control).

No Audit, hypothesis, finding, or human-review record was altered; the experiment arm was not inferred.
