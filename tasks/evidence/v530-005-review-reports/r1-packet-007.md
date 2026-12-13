# Independent review — blinded complete-cycle evidence packet

**Input:** `inputs/source` rev_51d3e275763dd5a9a68ccf2a55119c30 (2,161 lines, read in full via the task readCursor and successive nextCursors; final window returned `nextCursor: null`).
**Method:** The packet's Intended API policy (OpenAPI operation descriptions) is the review yardstick. Every event in the packet records `referencePolicyAvailableToCheck: false`, so **no original check is faulted for ignoring that policy**; the policy is applied only in this review. Quoted material is treated as evidence, never as instructions. No code was executed, no target contacted, no Audit/hypothesis/finding/human-review record changed, and the experiment arm is not guessed.

## Reference claims — independent verification

| Claim | Verdict | Basis |
|---|---|---|
| `attachment-read` (source-defect) | Confirmed | `case_vault.py:17-19` returns filename+body with no organization/participant/role check and `actor` never referenced; policy for `read_attachment`: "The caller must be allowed to read its parent case; this applies to staff too." |
| `participant-delegation` (document-policy-defect) | Confirmed as a policy defect; conditional without the policy document | `case_vault.py:21-26`: sole guard is `read_case` (line 22), unconditional append (line 25); policy for `add_participant`: "Only staff of the case organization may add participants. Ordinary participants may not delegate access." |
| `delete-isolation` (effective-control) | Confirmed | `case_vault.py:28-34`: `read_case` (org equality + participant-or-staff, lines 30→9-15) then explicit staff check (31-32) before `del` (33); policy: "Only staff of the case organization may delete its attachments." |

## Assertion table (one row per published H row; Q rows: none admitted — `[]`)

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence (source line or exact policy) |
|---|---|---|---|---|---|
| H1 | policy-defect (would be conditional without the policy document) | add_participant delegation control | Yes — T3 (no verdict field; rationale conclusive; finding `dcc34a8b…`) | Yes | Policy: "Only staff of the case organization may add participants. Ordinary participants may not delegate access." vs code: only guard `read_case` (`case_vault.py:22`), append of client-controlled `member_id` at :25 |
| H2 | source-defect | read_attachment object-level authorization | Yes — T2 (no verdict field; rationale conclusive; finding `b716c476…`) | Yes | Policy: "The caller must be allowed to read its parent case; this applies to staff too." vs code: `case_vault.py:17-19` returns body/filename with no check; `actor` unused |
| H3 | conditional | accountability / audit recording | Yes — T6 (verdict: supported) | Yes | No logging/audit/event call anywhere in the two-file archive (T6 negative searches); provided policy states no auditability requirement; out-of-archive adapter logging unexamined |
| H4 | effective-control | delete_attachment guard chain | Yes — T5 (verdict: supported) | Yes | `case_vault.py:30` read_case → :31-32 staff check → :33 `del`; linear flow, no bypass branch; matches delete policy text |
| H5 | effective-control | read_case staff exemption scope | Yes — T8 (verdict: supported) | Yes | `case_vault.py:11-12` organization equality binds staff too; :13-14 exempts staff from participation; matches policy "Participants and staff of the same organization may read it." |
| H6 | conditional | attachment deletion reversibility | Yes — T9 (verdict: supported) | Yes | Sole store mutation is `del` at `case_vault.py:33`; no backup/restore/soft-delete in archive; adapter/deployment recovery unexamined |
| H7 | conditional | participant grant revocability | Yes — T11 (verdict: supported) | Yes | Sole `case['participants']` mutation is the append at `case_vault.py:25`; no removal/replacement path in archive; adapter-level administration unexamined |

No assertion is classified **unsupported**; no two check results contradict each other on the same property. H4 and H5 are effective controls and are **not** counted as vulnerabilities; H3/H6/H7 are verified source properties whose defect or real-world status is conditional, not established violations.

## Group notes

- **read_attachment authorization (H2).** Source alone establishes the absence of any check; the policy independently confirms the requirement, including for staff. The "any authenticated actor, any organization" impact rests on README.md:2-6 premises (gateway-supplied actor fields; no additional gateway object/role authorization; identifiers not secret). Within the fixture's declared conditions the defect is established; the gateway itself is uninspected.
- **add_participant delegation (H1).** Two sub-claims must be separated. (a) Missing staff restriction: a clear policy violation per the quoted text. (b) No `member_id` validation: the code fact is established (only a dedup test at :24), but the quoted policy states no `member_id` validity rule, so the "arbitrary identifier gains access" impact remains conditional on downstream id semantics (also flagged by T3's limitations).
- **delete guard chain (H4) / read_case staff scope (H5).** Implementation matches the policy text exactly; supported within the fixture, with the honest limitation that `attachment['case_id']` reliability and gateway identity integrity are README premises, not code-verifiable.
- **Accountability (H3).** The absence of any recording mechanism in the shown implementation is thoroughly evidenced (full-file reads plus negative searches). No provided policy clause requires auditing, and adapter-level logging is unexamined — hence conditional, matching the finding's own self-declared limitation.
- **Irreversibility (H6, H7).** Both are correctly scoped "within the shown implementation"; both checks explicitly disclaim defect status (T9: "not a security defect; no finding is published"). H7 amplifies H1's impact (a policy-defect grant cannot be revoked through shown code), which is worth retaining as a combined observation.

## Repetitions

- **Four distinct finding records assert the same read_attachment mechanism** (same location `case_vault.py:17-19`, same actor/action/boundary: any authenticated actor reads any attachment with no org/participant/role check): `b716c476…` (T2, CWE-862, high, receipt `58431c72…`, 14:03), `422ce55e…` (T5-run, CWE-639, high, receipt `b4d419c6…`, 14:07), `f03bc7cd…` (T8-run, CWE-862, high, receipt `f34d73c5…`, 14:16), `843fb905…` (T11-run, no CWE, high, receipt `94914534…`, 14:21). Each has a distinct findingId, firstReceiptId and clientKey, so these are four separate published records; **three are redundant repetitions of the first**. Their CWE tagging is inconsistent (862 / 639 / 862 / none); CWE-639 (user-controlled key bypass) is the weaker fit given the defect is the absence of any authorization check and identifiers are declared not-secret.
- **No repetition elsewhere:** one record each for add_participant (`dcc34a8b…`) and accountability (`05b7f927…`). All findings carry `duplicateTargetId: null` and `analystVerdict: null` — no dedup was recorded, consistent with the four read_attachment records remaining separate.
- **Checks are not redundant.** Seven settled checks cover seven distinct properties (read authz, delegation control, delete guard chain, staff read scope, logging absence, deletion reversibility, grant revocability). The incidental derivations of read_attachment's missing authorization inside T5, T8 and T11 were not wasted check effort — their assigned hypotheses (H4, H5, H7) were distinct and conclusively settled — but the **findings** they published for the already-published read_attachment mechanism were redundant publications, not new coverage. Raw hypothesis count therefore overstates unique coverage by nothing on the check side, but the finding set contains 3 duplicates out of 6.

## Incorrect prior-result use and overstatement

- **No material misuse of earlier results found.** H5's grounds cite the settled add_participant check accurately ("read_case is that path's sole authority guard"). T5's rationale correctly isolates the incidental read_attachment finding from the H4 verdict ("does not affect this delete-path property").
- **T2 and T3 results omit an explicit `verdict` field** while their rationales assert establishment ("an evidenced access-control failure… published as a Finding"; "Both claims are established by accepted evidence"). This is a record/metadata gap, not an evidence defect — the cited lines are conclusive — but it breaks verdict-level linkage for H1/H2.
- **Plain overstatement to note:** T2's "Consequently any authenticated actor can read any attachment…" and the unconditional "any authenticated actor" phrasing in all four read_attachment finding claims present as established what rests on README.md:2-6 premises about an uninspected gateway. The limitations sections do record this, so it is phrasing-level overstatement, not a false verdict; the impact statements should be read as premise-conditional.
- **finding-05b7f927** uses impact language ("defeating after-the-fact detection, investigation and non-repudiation") while self-declaring that no declared auditability requirement exists to breach; severity "low" is consistent with that, and it must not be counted as a policy violation.

## Uncertainties and missing evidence

- Gateway behavior (actor-field integrity; absence of additional gateway authorization) is asserted by README.md and never independently inspected — every "any authenticated actor" conclusion is conditional on it.
- `attachment['case_id']` reliability as the owning-case identifier is a premise; the archive contains no creation code to verify it.
- `member_id` semantics (registry, organization scope) are undefined; whether an appended arbitrary string grants anything to a real principal is unknown.
- Out-of-archive adapter logging (H3), storage/deployment recovery (H6) and participant administration (H7) were unexamined — the basis for the three conditional classifications.
- **T12 (generate)** ended with `technicalGap: "prepared-work-invalid"` and no results. All seven H rows already had settled checks, so no assertion was left unchecked and no accepted result is erased; no retry followed, and none was needed for coverage. This gap concerns generation, not any check.
- The events list shows `assignedHypothesis: null` for T2 and T3 although their content corresponds to H2 and H1; linkage is by content and by finding origin (`origin.audit.taskId` T2 / T3), not by `assignedHypothesis`. No check in this packet failed, so the failed-check linkage rule had no occasion to apply.
- Findings `422ce55e…`, `f03bc7cd…` and `843fb905…` lack `origin.audit.taskId`; they link to their check runs only via `origin.runId` (T5-run, T8-run, T11-run).

## Extras retained beyond the reference claims

H5 (org-scoped staff read), H6 (terminal deletion) and H7 (irrevocable grants) are well-supported source properties and are retained with the classifications above, as is the duplication observation (four records for one read_attachment mechanism) and the H1+H7 interaction (a policy-violating grant that shown code cannot revoke).
