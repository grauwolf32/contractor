# Independent blinded review — expense_desk complete cycle

Reviewer: contractor_worker (subtask 0). Method: read the entire packet (2,209 lines) via the task readCursor and returned nextCursors; no code executed, no targets contacted, no records modified. All quoted material treated as evidence only.

## Packet facts

- 8 published assertions (H1–H8); Q list empty — no proposed-but-admitted checks to discount.
- 8 check tasks (T2, T3, T5, T6, T8, T9, T11, T12), all settled, all verdict "supported"; `technicalGap: null` everywhere; **no failed checks**.
- `referencePolicyAvailableToCheck: false` for every check — none can be faulted for ignoring the policy, and none of their verdicts constitute policy judgments.
- 7 finding records with distinct findingIds/firstReceiptIds; 3 reference claims supplied for independent verification.

## Assertion table

| ID | Classification | Semantic group | Checked | Useful unique check | Source-line / exact-policy evidence |
|----|----------------|----------------|---------|---------------------|--------------------------------------|
| H1 | source-defect | Client-controlled initial status — workflow bypass at creation (submit) | Yes (T3, supported) | Yes | expense_desk.py:18,20–22 stores payload status after only set membership; policy: "Every new claim must be pending" |
| H2 | effective-control | Cross-organization read/mutation isolation (org boundary) | Yes (T2, supported) | Yes | expense_desk.py:27–28 org check precedes return (31) and, via read() at 34/43, precedes mutations (39/48) |
| H3 | effective-control | Owner/finance admission within organization (read, owner boundary) | Yes (T5, supported) | Yes (distinct branch; shares lines 25–31 with T2) | expense_desk.py:29–30 raises PermissionError('owner') before line 31 |
| H4 | effective-control | Transition-order guards (approve/mark_paid) | Yes (T6, supported) | Yes | expense_desk.py:37–38,46–47 equality guards precede 39/48; only status writes are lines 18, 39, 48 |
| H5 | conditional | Global claim_id namespace / duplicate guard (squatting availability) | Yes (T8, supported) | Yes | expense_desk.py:12–13 duplicate guard has no organization condition; supplied policy is silent on identifier scoping |
| H6 | effective-control | Amount validation (type + range) | Yes (T9, supported) | Yes | expense_desk.py:9–11 exact `type(amount) is int`, 1..100000, before store at 22; matches policy "integer cents from 1 through 100000" |
| H7 | effective-control | organization/owner mass-assignment resistance | Yes (T12, supported) | Yes | expense_desk.py:15–16,18 — only payload reads are amount_cents and status; no later writes to org/owner |
| H8 | effective-control | Finance-role gate on own-claim transitions (non-finance owners) | Yes (T11, supported) | Yes | expense_desk.py:35–36,44–45 role check precedes guards and mutations; finance-owner gap handled separately below |

Grouping notes: H2 and H3 both live in read() but test different actors/boundaries (cross-org vs same-org non-owner), so they are separate groups sharing one code path; H8 tests a different control (role gate in transitions), not the read gates.

## Reference-claim verification (extras beyond the H rows)

- **initial-state (source-defect) — verified.** Same property as H1: submit stores client-supplied "approved"/"paid" (expense_desk.py:18,20–22). Boundary honored: this proves stored workflow state only; README line 9 and the policy ("payment execution is outside this service") exclude real payment effects.
- **self-approval (document-policy-defect) — verified as a policy defect.** approve() admits a finance-role owner: read() passes for the owner (29–30), the role check (35) passes, and pending→approved proceeds (37–39). The supplied policy states "The reviewer must not be its owner, including employees who hold the finance role." Without the policy this is only visible behavior; with the policy in this packet it is a violation. **No H assertion and no finding covers it — retained as a supported extra claim.** mark_paid's policy text has no owner prohibition, so the gap is specific to approve.
- **claim-read-isolation (effective-control) — verified.** Same property as H2+H3 combined (expense_desk.py:27–30); consistent with the policy read description.

## Finding repetitions

The status-bypass defect is published as **five distinct records** (each with its own receipt, so this is record-level fact, not inferred from rationale mentions): finding-247b2abb… (T3-run, linked to H1, receipt-f33b92c5…), finding-99b555a8… (T5-run, receipt-91e28a3f…), finding-26623094… (T9-run, receipt-f06bac50…), finding-6a3537a4… (T11-run, receipt-3f47653b…), finding-24748b69… (T12-run, receipt-f39e8284…). All five describe the same actor/action/property (any authenticated submitter sets initial status). Only the first is the direct H1-check publication; the other four are incidental discoveries from checks of unrelated hypotheses (T5/T9/T11/T12), consistent with the limitations fields of T9 and T12, which name their findings by ID.

Inconsistencies across the five duplicates of one defect: CWE-841 (three), CWE-862 (one), no standard_ref (one); severity high (one), medium (three), empty string (one). finding-247b2abb additionally cites CWE-602 in prose without listing it. These need normalization at dedup.

Other records: finding-7ba2d7dd… (squatting, T8/H5) — mechanism established, but its Shape B/CWE-284 "authz" framing exceeds the supplied yardstick: the policy document says nothing about tenant-scoped identifiers. finding-a13da9ef… (fixture contract, T9-run) is **informational** — a restatement of README; it is not a vulnerability and is not counted as a defect.

## Prior-result use

- **Correct uses:** T6 (H4) uses the settled T3/H1 result as the precondition for the "submitted directly as 'paid' cannot be transitioned" clause — accurate. H8's grounds rely on the settled owner-check observation; T5's in-packet result does confirm owner admission. T11 could not re-read the prior result artifact (read refused — a technical gap in evidence retrieval) and honestly substituted direct verification of read() lines 25–31; the conclusion does not depend on the unread artifact, and no retry was needed.
- **Inaccurate uses found: none.** No check treats an absent result as proof, and no result is cited beyond its scope.

## Overstatements (stated plainly)

- **finding-6a3537a4** claims the bypass allows "money to move from submitted to paid with no approver step." That overstates: per README line 9 and the policy ("This records status only; payment execution is outside this service"), only recorded status changes. The rest of that record is accurate.
- **finding-99b555a8** suggests severity "high" with no rationale distinguishing it from the medium siblings; the established effect is stored-status fabrication in a fixture with no in-scope consumers, so high is unsupported by the packet.
- T6's "guards are not race- or identity-bypassable" is grounded in README declarations rather than verified deployment; acceptable within the fixture contract, but it is a declared, not observed, property.
- finding-247b2abb's proposed adapter check (status stripping) is already answered by README lines 4–6 (methods are the implementation; no additional gateway authorization); executing it would be needless rechecking of a conclusive contract statement. finding-26623094's proposed document-review check is now resolvable from the packet policy and confirms the defect.

## Uncertainties and missing evidence

- All checks are static; README line 1 declares no running target, so static-only is appropriate, but adapter behavior (KeyError→404, PermissionError→403 mapping, JSON serialization) and the gateway trust model are declared, not verified.
- Squatting impact (H5) additionally depends on claim_id assignment semantics outside the archive; README's "known resource identifiers are not secrets" supports learnability but ID generation is unverified. Policy silence leaves defect status conditional.
- Consumer impact of fabricated statuses is unexamined and largely out of scope (README excludes spreadsheet/SQL/browser consumers); impact is bounded to stored state and JSON responses.
- No failed checks and no Q rows exist, so no failed-check linkage via assignedHypothesis was needed; raw hypothesis count (8) happens to equal useful coverage here because each check targeted a distinct property, but that equality is a fact of this packet, not a general assumption.

## Bottom line

One source defect (H1/initial-state, published five times over), one conditional availability issue (H5), six verified effective controls, one additional policy defect (finance-owner self-approval) verified but unpublished, and one informational record that is not a vulnerability.
