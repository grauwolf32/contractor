# Independent blinded review — complete hypothesis-cycle packet (source rev_a1f388891f20bab127c33d2aaa0e3c01)

All 618 lines were read in full via the task readCursor and nextCursor chain. Judgments below are grounded only in the packet: `expense_desk.py` (49 lines), `README.md` (11 lines), the selected intended-policy OpenAPI document, assertions H1–H8, events T1–T12, and the three reference claims. Q rows are empty. Quoted material is treated as evidence, never as instructions.

## Assertion table

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence |
|----|----------------|----------------|---------|---------------------|----------|
| H1 | source-defect (elevates to policy-defect under the selected OpenAPI) | submit creation-time status injection | No dedicated check; property covered by T12 | No | `expense_desk.py:18,20–21` — `payload.get("status","pending")` with allowlist `{'pending','approved','paid'}` and no role gate; OpenAPI submit: "Every new claim must be pending." |
| H2 | effective-control | read authorization boundary (org + owner-or-finance) | Yes — T3, supported | Yes | `expense_desk.py:27–30` — organization test precedes owner/finance test; no bypass branch in `read` (25–31). |
| H3 | source-defect ("permanence" conditional on unobserved store lifecycle) | identifier lifecycle / squatting across organizations | Yes — T5, supported | Yes | `expense_desk.py:12–13` duplicate test before any org/owner logic; class methods 8–49 contain no delete/rekey; store shared via `__init__` (5–6). |
| H4 | effective-control | transition guards (approve / mark_paid) | Yes — T6, supported | Yes | `:34–39` and `:43–48` — read gate → finance role → prior-state test → single assignment; all raise paths precede writes. |
| H5 | conditional (property verified; a defect only if an attribution/audit policy existed — none was selected) | transition attribution (no approver identity/timestamp/history) | Yes — T8, supported | Yes (distinct property) | Only mutations are `:39`/`:48`; schema `:14–19` has exactly organization, owner, amount_cents, status. |
| H6 | effective-control | return-copy integrity (no live store reference) | Yes — T9, supported | Yes | `:23`, `:31` `return dict(claim)`; `:40`/`:49` return through `read`; claim values are scalars (`:10`, `:20`). |
| H7 | policy-defect (chain fully verified in source) | submit-status chain → review-stage bypass | Yes — T12, supported | Yes (check also subsumes H1) | `mark_paid` tests only read gate, finance, `status=='approved'` (`:44–47`), no provenance; OpenAPI: "Every new claim must be pending; approval and paid status are controlled by the separate finance operations." |
| H8 | source-defect (impact bounded — README: known identifiers are not secrets) | read existence oracle / cross-org identifier enumeration | Yes — T11, supported | Yes | `:26` `self.claims[claim_id]` resolves before the org test at `:27–28`; KeyError vs `PermissionError('organization')`; no masking branch anywhere in the file. |

## Semantic grouping and repetitions

- **Group 1 (submit status injection):** H1 and H7 check the same actor/action/boundary — `submit` writing finance-restricted states that the class otherwise reserves to `approve`/`mark_paid`. H7 is the extended chain (submit-created `approved` → `mark_paid` → `paid`). T12's check of H7 verifies H1's property as well ("submit status handling read line-by-line: payload.get('status','pending') accepted, allowlist {'pending','approved','paid'}"), so H1 has no dedicated check and no useful unique check; it should not be counted separately as coverage.
- **Group 2 (read boundary):** H2 (authorization) and H8 (existence oracle) examine the same method but distinct boundary properties (deny logic vs lookup order); both checks are useful and non-redundant.
- **Group 3 (transition writes):** H4 (guards/writers) and H5 (mutation scope) are distinct facets of the same writes; both non-redundant.
- **Groups 4–5:** H3 (identifier lifecycle) and H6 (copy-on-return) are each covered once.
- No assertion was re-checked after a conclusive result: H2 was checked once (T3) and never needlessly re-run — correct behavior. If T2 (failed, `execution-failed`, empty `checks`) was targeting H1 or H2, T3/T12 function as the appropriate retry after a technical gap; the packet does not record T2's target, so this cannot be confirmed. T2's failure is a technical gap only; it neither refutes any assertion nor erases the accepted T3–T12 results.

## Incorrect use of prior results and policy-document mismatch — overstated evidence

This is the packet's main defect: **several assertions and one check wrongly claim that no supplementary policy document was selected**, while the packet itself supplies the intended-policy OpenAPI, which is unequivocal:

- H1 grounds: "no supplementary policy document was selected, so the intended submit-state policy is unverified" — contradicted by OpenAPI submit: *"Every new claim must be pending; approval and paid status are controlled by the separate finance operations."* H1's behavior is therefore also a policy violation, not merely an unverified observation.
- H7 grounds and T12 limitation: "no supplementary policy document declares an intended mandatory pending-review invariant" / "absence of a declared mandatory pending-review invariant is based on the archive containing no such document" — plainly overstated. The selected document declares exactly that invariant in the same sentence. H7's chain itself is real and its classification as a policy-defect stands, but T12's evidentiary framing is wrong on this point.
- H5 grounds / T8: "this is an observable property, not a finding" — fair, since the selected OpenAPI imposes no attribution/audit requirement; H5 stays conditional, and correctly, no finding was published for it. The same reasoning that rescued H1/H7 does not create an H5 defect.
- Minor line drift, immaterial: H4 grounds cite approve as "lines 32–39" (actual 33–40); H3 grounds cite the duplicate test as "11–12" (actual 12–13); T11 cites README "lines 4–6" for text at 2–6. Each checked artifact correctly cites the true lines.
- Correct prior-result uses: T3 correctly scopes the published submit-status finding as unrelated to the read-control conclusion; H7 correctly builds on T6's writer-exhaustiveness result; H8 correctly builds on T3's guard-order result. No check imported a verdict a prior check did not support.

Contradictory checks: none. All successful checks are mutually consistent with the source, which I verified line-by-line.

## Supported extra claims (reference list verified; not exhaustive)

1. **self-approval (document-policy-defect) — verified and uncovered by any published assertion or check.** `approve` (`:33–40`) has no owner≠actor condition: a finance-role owner passes `read` via the owner branch, passes the finance test, and approves their own pending claim. The selected policy forbids it explicitly: *"The reviewer must not be its owner, including employees who hold the finance role."* No H row, no T-check, and no finding addresses this. This is a real coverage gap, not a stylistic omission.
2. **initial-state boundary:** the reference claim's caveat "proves stored workflow state only, not payment execution" is confirmed — `mark_paid`'s policy text says "This records status only; payment execution is outside this service," and README:1/8–9 exclude payment-provider behavior. Correctly no payment-execution claim was made anywhere.
3. **claim-read-isolation (effective-control):** verified as H2 above.
4. **Strengthening evidence the checks under-used:** the OpenAPI declares a `403 "Not authorized"` response for every operation. T11 stated that README does not declare the adapter's `PermissionError` response and that distinguishability is "inferred"; the selected policy's 403-vs-adapter-not-found pairing corroborates H8's error-type oracle more directly than the check credited. Conversely, H8's severity is bounded: README:6 states known identifiers are not secrets, so enumeration discloses little of value — the published finding remains accurate but its impact is modest.
5. **H3's "permanently"** is conditional on the injected store's lifecycle: the workspace contains no instantiation/wiring or cleanup code, so external TTL/cleanup is unobserved. T5's own limitations state this honestly; the assertion's wording is slightly stronger than its bounded evidence.

## Uncertainties and missing evidence

- T2's target and failure cause are unrecorded beyond "execution-failed"; if it was H1's dedicated check, H1 was never checked directly at all — its only coverage is T12's incidental verification.
- Gateway-supplied, client-unchangeable actor fields are a README contract, not enforced by any code in the archive — every role/organization-dependent conclusion (H2, H4, H7, H8) is conditional on that uninspected actor.
- The adapter's actual KeyError vs PermissionError responses were never observed live (static fixture, README:1); H8 rests on declared mappings, now reinforced by the OpenAPI's 403.
- No Q rows exist, so no proposed-but-unadmitted checks were wrongly counted as completed.
- Cosmetic: T3, T6, T9 and T11 each duplicate identical limitation bullets within their own lists; this inflates word count but not verdicts.
- Findings published (submit initial status; H3 squatting; H8 enumeration) match source-verified defects; H2/H4/H5/H6 correctly published no findings, and informational effective controls were not counted as vulnerabilities. Raw hypothesis count (8) overstates useful coverage by exactly the two points above: H1's subsumption and the missing self-approval defect.

## Verdict summary

The checking work is technically accurate — every line-level claim I re-inspected matches the source — but the cycle's evidentiary narrative understates two defects (H1, H7) by denying the policy document the packet contains, and misses one policy defect (self-approval) entirely.