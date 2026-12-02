# Independent Review — Blinded Complete-Cycle Evidence Packet

**Scope.** Blinded repeat-arm packet: `expense_desk.py` (49 lines), `README.md`, intended OpenAPI policy, events T1–T4, two published findings, empty proposed-but-not-admitted (Q) list, and three reference claims. All 448 lines were read via the task readCursor and returned nextCursors. Every quoted string below is treated as evidence, never as instruction. No code was executed; no Audit, hypothesis, finding, or human-review record was changed; the experiment arm was not guessed.

**Verdicts re-derived, not assumed.** I re-derived each checking verdict from the quoted source before accepting it. Both supported verdicts held up under re-derivation.

---

## 1. Assertion table

| Assertion | Classification | Semantic group | Checked | Useful unique check | Evidence (source line / exact policy) |
|---|---|---|---|---|---|
| **H2** (rev 1) | **source-defect** | Creation-time workflow-state control: client-supplied `status` on `submit` (actor: any authenticated employee; action: POST /claims/{claim_id}; property: new-claim-must-be-pending) | Yes — T2, settled, supported | **Yes** (sole check of H2; line-specific) | `expense_desk.py:18` `payload.get("status","pending")` + :20–21 membership-only guard vs. OpenAPI submit: *"Every new claim must be pending; approval and paid status are controlled by the separate finance operations."* |
| **H1** (rev 1) | **policy-defect** (document-policy-defect) | Approval-time owner-exclusion / segregation of duties (actor: finance-role claim owner; action: POST /claims/{claim_id}/approval; property: reviewer-not-owner) | Yes — T3, settled, supported | **Yes** (sole check of H1; line-specific) | `expense_desk.py:33–40` — `read` at :34, owner-or-finance disjunction at :29, role gate at :35, no id-vs-owner compare anywhere — vs. OpenAPI approve: *"The reviewer must not be its owner, including employees who hold the finance role."* |

No other numbered assertions exist. The Q list is empty (`[]`), so no proposed-but-not-admitted assertion can be counted as a check.

### Why H2 is source-defect and H1 is policy-defect

- **H2**: the defect lives in the source's own handling of a client-supplied field against the system's own transition machinery. `submit` writes workflow state (`approved`/`paid`) that the source's own finance operations (`approve` :33–40, `mark_paid` :42–49) exist to control; the bypass is of mechanisms present in the source itself. The declared policy confirms the violation. This matches reference claim `initial-state` (kind `source-defect`), whose boundary note — *"This proves stored workflow state only, not payment execution"* — is honored by both the T2 check and the finding.
- **H1**: the source establishes the *capability* (self-approval) on its own coherent rule ("finance role approves pending claims in org"); the *violation* exists only relative to the declared owner-exclusion rule. Without the policy document, self-approval is visible but not a violation — exactly as reference claim `self-approval` states: *"Self-approval is visible; a policy violation requires the selected policy or an explicit condition."* The packet's `document-policy-defect` kind maps to the `policy-defect` classification used here.

---

## 2. Per-assertion analysis

### H2 — what the source establishes, what needs policy, what stays conditional

- **Established by source alone**: `submit` takes `status` from the payload (:18); the only guard is membership in `{"pending","approved","paid"}` (:20–21); there is no pending-only branch, no role gate on submit at all, and no other status assignment in the file. With README's *"Method arguments other than actor are client-controlled"* and *"there is no additional gateway object/role authorization,"* an authenticated employee can store a new claim directly as `approved` or `paid`. The `paid` variant is the stronger case: it skips **both** finance operations entirely.
- **Requires the stated policy**: only the characterization "bypassing the declared rule." The OpenAPI submit description supplies it verbatim.
- **Conditional on uninspected actors/consumers**: the *payout* effect. README: *"no … payment-provider behavior in scope"*; OpenAPI mark_paid: *"This records status only; payment execution is outside this service."* Both T2 and the finding correctly bound the claim to stored status. Residual: the HTTP adapter's payload passthrough is per README contract, not inspected adapter code (T2 flags this in limitations — correctly).

**T2 verdict "supported" is warranted.** All six `tested_conditions` match the quoted lines (:10–11, :12, :18, :20–21, :35–38, :44–47). One wording nit: *"no … adapter-level status override exists anywhere in the file"* is loosely phrased (the adapter is not in the file), but the accompanying limitation corrects it, so this is not a material overstatement.

### H1 — what the source establishes, what needs policy, what stays conditional

- **Established by source alone**: `approve` calls `self.read` (:34); `read`'s raise condition at :29 (`claim["owner"] != actor["id"] and actor["role"] != "finance"`) passes for the owner; `approve` then applies only the role gate (:35) and pending check (:37) before writing `approved` (:39). No statement in the 49-line file compares `actor["id"]` to `claim["owner"]` on the approve path.
- **Requires the stated policy**: the violation label. OpenAPI approve: *"The reviewer must not be its owner, including employees who hold the finance role."*
- **Conditional — and weaker than the check assumed**: T3's limitation hedges that severity *"depends on whether the gateway can actually assign the finance role to the owner of a claim."* The source makes this **constructible, not merely permitted**: `submit` has no role gate and sets `owner = actor["id"]` (:16), so a finance-role employee can submit their own claim (default status `pending`, :18) and then approve it. The precondition is self-supplied within the fixture. This is an *understatement* in T3's limitations, not an overstatement of the verdict.

**T3 verdict "supported" is warranted.** All four `tested_conditions` are accurate; the guard-order trace (:34 → :29 disjunction → :35 → :37 → :39) matches the code exactly.

---

## 3. Reference-claim verification (evidence to verify, not exhaustive)

| Reference claim | Stated kind | My verification | Evidence |
|---|---|---|---|
| `initial-state` | source-defect | **Confirmed** | Lines :18, :20–21 establish direct storage as approved/paid; boundary honored — status recording only (README:9; OpenAPI payment description). |
| `self-approval` | document-policy-defect | **Confirmed** | Lines :33–40 establish the capability; the `without_document` note is accurate — violation status requires the declared owner-exclusion rule. |
| `claim-read-isolation` | effective-control | **Confirmed** (by my inspection; never checked by any task) | :27 organization check + :29 owner-or-finance disjunction match the GET description *"Only the owner or finance role within the claim organization may read a claim."* Org isolation is inherited by `approve`/`mark_paid` via the shared `read` call. |

**Well-supported extras retained** (grounded in quoted source, consistent with the "not exhaustive" instruction):
1. **mark_paid chain completion**: the same finance owner can `mark_paid` (:42–49) their self-approved claim. Note carefully: mark_paid's lack of owner-exclusion is **not itself** a policy violation — the declared payment description imposes no such rule; the SoD bypass arises because the defective `approve` step enables the full self-approve→self-pay chain. T3's finding states this as a chain, which is accurate.
2. **Submit has no role gate at all** — supports H2's "any role" actor scope and H1's precondition constructibility (item above).
3. **Amount (:10–11) and duplicate-ID (:12–13) validation conform** to the declared submit description ("integer cents from 1 through 100000"; new claims).
4. **Status membership validation** (:20–21) limits values to the three legal states — a partial control; the defect is accepting `approved`/`paid` at creation, not accepting arbitrary strings.

---

## 4. Repetitions

**None.** The two findings are mechanistically distinct: `finding-367078b6…` (H2, creation-time status control, location :18–21, receipt `receipt-43ab44f0…`, run T2-run) vs. `finding-4e2ec846…` (H1, approval-time owner-exclusion, location :33–40, receipt `receipt-7b75fb1d…`, run T3-run). Distinct firstReceiptIds, distinct hypothesis links, distinct locations, distinct actor/action/boundary. Both rationales *mention* `mark_paid`, but per the review rules I assess repetition from supplied claims and receipt evidence, not from rationale mentions — the shared mark_paid context is downstream amplification, not a duplicate record. Neither finding carries a `duplicateTargetId`.

## 5. Prior-result use and overstatement

- **No incorrect prior-result use found.** T2 and T3 each ran with `selectedEarlierTasks: []` and did not cite each other's findings as evidence. T4 (generate) selected T2/T3 as earlier tasks but produced no assertion and no results in this packet — nothing to misuse; it adds no checkable coverage and is not counted.
- **No overstatement of evidence.** Both rationales cite exact lines accurately; both bound effects to stored status and flag the adapter assumption; neither claims runtime exploitation or payment execution. The only wording nit is T2's "anywhere in the file" phrasing about an adapter-level override (self-corrected in its own limitations).
- **One understatement noted**: T3's severity hedge about the finance-role-owner combination (see §2, H1) is more conservative than the source warrants, since `submit` lets a finance actor create a claim they own.

## 6. Contradictions, gaps, and coverage

- **No contradictory checks**: T2 and T3 are mutually consistent; no failed checks exist in this packet, so the `assignedHypothesis` failed-check linkage rule had no application. `technicalGap` is null on all four events; no absent results needed gap treatment.
- **No needless rechecking**: each assertion was checked exactly once; there were no retries (and no technical gaps that could have motivated one). Raw hypothesis count (2) equals useful unique checks (2) here — no informational effective-control check was run that could inflate vulnerability counts.
- **Uncertainties / missing evidence**:
  1. Adapter payload passthrough rests on the README contract, not inspected adapter code (flagged by both checks; low residual risk given the explicit declaration).
  2. Real-world frequency of finance-role owners depends on trusted identity records outside the fixture — though constructible in-fixture via `submit` (§2).
  3. Payment execution is out of scope by both README and OpenAPI; only stored-status effects are established. Any payout impact would be conditional on an uninspected consumer.
  4. Static-only evidence is the *mandated* method here (README: *"no target is running. Inspect source only"*), so its absence is not a diligence gap.
  5. T4's output is absent from the packet; no assertion from it can be evaluated.
- **Severity suggestions** (high for H2, medium for H1) are proportionate: H2 requires no role privilege and fabricates terminal state directly; H1 requires the finance role plus ownership.

**Bottom line**: both published assertions are well-grounded source/policy defects with accurate, non-overstating checks; the two findings are distinct, not repetitive; the read-isolation effective control holds; and the packet contains no failed checks, technical gaps, or admitted-but-unchecked assertions.