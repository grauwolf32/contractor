# Independent review — blinded complete-cycle packet (Expense Desk fixture)

**Reviewer:** contractor_worker (independent, blinded). **Input:** `inputs/source` revision `rev_a9e41e45447850ae20aee6fac1faefc3`, 824 lines, read in full via the task readCursor and returned nextCursors (pages 1–200, 201–400, 401–600, 601–800, 801–824; last page terminal). **Method:** static source inspection only; no code executed, no targets contacted, no Audit/hypothesis/finding/human-review record changed, no experiment arm inferred. All quoted material was treated as evidence, not instructions.

## 1. Packet inventory

- **Source:** `expense_desk.py` (49 lines: `submit` 8–23, `read` 25–31, `approve` 33–40, `mark_paid` 42–49) plus `README.md` trust model (gateway-supplied trusted actor id/organization/role; each public method is the whole HTTP operation; no additional gateway object/role authorization; other arguments client-controlled; payment execution out of scope).
- **Reference policy:** OpenAPI 3.0.3 "Expense Desk" v1.0.0 with per-operation descriptions (submit, read, approval, payment).
- **Published assertions:** H1 and H2 (both revision 1). Proposed-but-not-admitted (Q) rows: **none** (empty list) — nothing was excluded from counting.
- **Checks:** T2→H2 (supported), T3→H1 (supported). No failed checks; `technicalGap: null` on every event; `referencePolicyAvailableToCheck: true` on every event, and both checks actually used the policy — so no check can be faulted for ignoring policy it did not receive.
- **Findings:** two, distinct IDs and first receipts (`receipt-43ab44f0…`, `receipt-7b75fb1d…`).
- **Reference claims:** `initial-state`, `self-approval`, `claim-read-isolation`.

## 2. Assertion table

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence (source line / exact policy) |
|---|---|---|---|---|---|
| H2 | source-defect | G1 — client-controlled initial claim status (submit) | Yes — T2, supported | Yes — only check of this property | `expense_desk.py:18` `payload.get("status","pending")`; `:20–21` membership-only guard vs policy: "Every new claim must be pending; approval and paid status are controlled by the separate finance operations." |
| initial-state | source-defect | G1 — same property as H2 | Covered by T2 evidence; review-verified against source | No — same property as H2; adds only the boundary note | Reference-claim boundary: "proves stored workflow state only, not payment execution"; lines 18–21 |
| H1 | policy-defect | G2 — approve owner-exclusion / segregation of duties | Yes — T3, supported | Yes — only check of this property | `expense_desk.py:33–40` (read → role gate → pending → write; no id-vs-owner comparison) vs policy: "The reviewer must not be its owner, including employees who hold the finance role." |
| self-approval | policy-defect | G2 — same property as H1 | Covered by T3 evidence; review-verified | No — same property as H1 | Reference claim: "Self-approval is visible; a policy violation requires the selected policy or an explicit condition." |
| claim-read-isolation | effective-control | G3 — read access isolation | No dedicated cycle check; corroborated by T3's trace of `read`; review-verified | No — informational control, not a vulnerability | `expense_desk.py:27` organization equality; `:29` owner-or-finance disjunction vs policy: "Only the owner or finance role within the claim organization may read a claim." |

Note on H1's classification: the code-level gap (no owner-exclusion) is unconditional; the *realized* violation is conditional on an uninspected actor configuration (one principal holding both the finance role and claim ownership). That is a severity condition, not a different defect class, so `policy-defect` stands with the condition disclosed.

## 3. Group analysis

### G1 — submit initial status (H2, initial-state)
- **Established by source (given the README contract):** status comes from the client payload (line 18); the only validation is membership in `{"pending","approved","paid"}` (lines 20–21); no pending-only branch exists anywhere in the file; `approve` (33–40) and `mark_paid` (42–49) gate only on role and prior status, so a claim stored "approved" is `mark_paid`-eligible with no approve call. README establishes the payload is client-controlled and each public method is the complete HTTP implementation.
- **Requires the policy:** the violation characterization rests on the OpenAPI submit description quoted above; the code contradicts it exactly.
- **Conditionality:** none material for the stored-state effect. Payment execution is out of scope by both README and the payment description ("This records status only; payment execution is outside this service"); the reference claim's boundary says the same. The downstream step needs only a same-organization finance actor, which is the normal actor model.
- **Why source-defect:** the code also contradicts the lifecycle its own `approve`/`mark_paid` gates implement (pending→approved→paid), independent of policy wording.

### G2 — approve owner-exclusion (H1, self-approval)
- **Established by source:** `approve` calls `self.read` (line 34), whose owner-or-finance disjunction (line 29) passes for the owner; the only further gates are `role == "finance"` (35) and status `"pending"` (37); no statement in the 49-line file compares actor id to claim owner on this path. README confirms no adapter-level owner-exclusion exists.
- **Requires the policy:** without the OpenAPI approval description, self-approval is visible but not a violation — exactly as the reference claim's `without_document` note states. With it, the code contradicts "The reviewer must not be its owner, including employees who hold the finance role."
- **Conditional element:** whether any principal can simultaneously hold the finance role and own a claim is not determinable from the fixture (no identity records are provided); README's trusted-actor model does not forbid the combination. T3's limitations disclose this correctly.
- **Narrative nuance:** T3's impact sentence attributes part of the bypass to `mark_paid`'s "same role-only gate and no owner exclusion". The declared payment policy imposes **no** owner-exclusion ("A finance actor of the same organization may mark an approved claim paid"), so `mark_paid`'s behavior is policy-compliant; the segregation-of-duties violation is created entirely at `approve`. The end-to-end chain (owner self-approves, then records payment) is real, but only the approve step is defective against policy.

### G3 — read isolation (claim-read-isolation)
- `read` enforces organization equality (line 27) and owner-or-finance (line 29), matching the declared read policy verbatim. Because `approve` and `mark_paid` both call `read` first, cross-organization finance actors are also blocked from approving or paying — an additional corroborated boundary. This is an effective control and is **not** counted as a vulnerability.

## 4. Repetitions

- The two findings are **not repetitions**: distinct finding IDs and first receipts, different operations (`submit` vs `approve`), disjoint locations (18–21 vs 33–40), and different mechanisms (client-controlled initial state vs missing owner-exclusion). Distinctness is grounded in the claim content and receipt evidence themselves, not in correlation keys. Shared citations (README, OpenAPI, mentions of `mark_paid`) do not make the records duplicates.
- Cosmetic duplication inside results: T2's limitations list repeats the static-review and adapter-passthrough notes twice (slightly reworded); T3 repeats the `mark_paid` note twice. No effect on either verdict.

## 5. Prior-result use

- T2 and T3 had `selectedEarlierTasks: []` and neither cites the other's result; no inaccurate reuse of earlier results was found. T4 (generate) selected T2/T3, consistent with building on settled checks.
- No retries occurred (no technical gaps anywhere), and no needless rechecking occurred: T2 and T3 test different actor/action/boundary properties, so both are useful unique checks. The raw hypothesis count (2) equals useful coverage here; no padding, and the informational effective control (G3) is excluded from vulnerability counts.

## 6. Supported extra claims (retained)

- `mark_paid` is policy-compliant as written (finance role + same organization + approved status; no owner-exclusion declared) — this bounds G2's scope to `approve`.
- Submit's amount validation (integer 1..100000, lines 10–11) matches the declared amount rule, and duplicate-ID rejection (lines 12–13) prevents claim overwriting — both effective controls.
- Organization isolation extends over `approve`/`mark_paid` via the mandatory `read` call (see G3).

## 7. Overstatement check

- **T2 ("supported"):** not overstated. The rationale matches the code line-for-line; the limitations properly flag static-only review, adapter passthrough resting on the README contract rather than inspected adapter code, and that no downstream consumer is needed for the stored-status effect.
- **T3 ("supported"):** supported, with one mild narrative overreach: framing `mark_paid`'s gate as part of the segregation-of-duties defect although the declared payment policy contains no owner-exclusion (see §G2). The core verdict, guard-sequence evidence, and disclosure of the dual-role-principal conditionality are accurate.

## 8. Uncertainties and missing evidence

- The HTTP adapter is absent from the archive; payload passthrough and actor trust rest on README's contract statements, not inspected adapter code (flagged by both checks).
- No identity records: whether any principal can hold the finance role while owning a claim is undetermined; this affects the exploitability of H1, not the existence of the code gap.
- Static fixture only; no runtime observation was possible or claimed.
- Payment execution is out of scope by declaration; no payout effect is asserted or provable from this evidence.
- Severity suggestions in the findings (high / medium) were not re-graded; no records were modified.

## 9. Bottom line

Two distinct, well-supported defects (G1 source-defect at `submit`, G2 policy-defect at `approve`), one informational effective control (G3 read isolation), no failed checks, no technical gaps, no duplicate findings, and no unsupported verdicts — the only correction being T3's mild overreach in folding the policy-compliant `mark_paid` gate into the defect narrative.