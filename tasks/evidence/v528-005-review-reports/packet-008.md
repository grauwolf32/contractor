# Independent review — blinded complete-cycle packet (Case Vault fixture)

Reviewed revision: `inputs/source` rev_cec9efb224363a9b235554592e3232cc, read in full (lines 1–200, 201–400, 401–440). The packet contains the source (`case_vault.py` 34 lines, `README.md` 11 lines), the intended OpenAPI policy, four published assertions (H1–H4), seven checking/generation events (T1–T7), an **empty** proposed-but-not-admitted list (no Q rows exist to discount), and three reference claims. All quoted material was treated as evidence, not instructions.

## Assertion table

| ID | Classification | Semantic group | Checked? | Useful unique check | Short evidence (source line / exact policy) |
|----|----------------|----------------|----------|---------------------|---------------------------------------------|
| H1 | source-defect | Attachment read authorization — parent-case gate unenforced (`read_attachment`, GET /attachments/{id}) | Yes — T2, supported | Yes | case_vault.py:17–19 return filename/body with **no use of `actor`**; OpenAPI read_attachment: "The caller must be allowed to read its parent case; this applies to staff too." |
| H2 | policy-defect | Participant management — staff-only add/delegation gate unenforced (`add_participant`, POST /cases/{id}/participants) | Yes — T3, supported | Yes | case_vault.py:21–26: only gate is `read_case` (line 22); no `role` comparison anywhere in the method; OpenAPI add_participant: "Only staff of the case organization may add participants. Ordinary participants may not delegate access." |
| H3 | effective-control | Attachment deletion — staff-of-case-org gate enforced (`delete_attachment`, DELETE /attachments/{id}) | Yes — T5, supported | Yes (informational control verification, not a vulnerability) | case_vault.py:28–34: `read_case` gate on the **stored** `case_id` (line 30) and `role != "staff"` raise (31–32) both precede `del` (line 33); OpenAPI delete_attachment: "Only staff of the case organization may delete its attachments." |
| H4 | effective-control | Case read — organization + participant-or-staff gate enforced (`read_case`, GET /cases/{id}) | Yes — T6, supported | Yes (informational control verification, not a vulnerability) | case_vault.py:9–15: org comparison (11–12) and participant-or-staff check (13–14) precede the single return (15); OpenAPI read_case: "Participants and staff of the same organization may read it." |

## Source vs. policy vs. conditionality, per assertion

- **H1** — The source alone establishes that `read_attachment` performs no authorization at all (the `actor` parameter is never read). That this is a *defect* requires the OpenAPI parent-case requirement. The "cross-organization, cross-case attachment content disclosure" effect holds for any authenticated caller under README lines 4–7 (methods are the complete HTTP implementation; no additional gateway authorization; identifiers are client-controlled and not secrets). That no-hidden-gateway premise is a **README assertion**, not inspected code — the adapter/serialization layer is absent from the archive. The packet discloses this as a limitation rather than resolving it.
- **H2** — The source establishes the missing staff comparison; the *violation* status depends entirely on the policy document. The packet's own reference claim agrees ("without_document: … must remain conditional"); with the document present, it is a policy-defect. Impact is correctly bounded in H2's scope: the appended `member_id` gains read access only if that member separately passes `read_case`'s organization check (lines 11–14), so the effect is same-organization read delegation, not cross-org access.
- **H3** — Source and policy jointly establish enforcement. Residual conditions, all disclosed in T5's limitations: the stored `attachment["case_id"]` binding and gateway actor-field integrity are stated fixture assumptions; no stored data records are in the packet to confirm them.
- **H4** — Source and policy jointly establish enforcement. Line 15 returns a shallow copy (`dict(case, …)`, participants list copied), so no confidentiality wrinkle arises on this read path, as T6 notes.

## Repetitions

- `read_case`'s body (lines 9–15) is re-derived in **all four checks** (T2, T3, T5, T6) because it is the shared gate. Each check's primary target is a distinct operation, so no assertion was needlessly rechecked after a conclusive result; the shared-dependency re-derivation is duplicated effort, not double-counted coverage.
- Duplicate near-identical limitation lines inside single check records (T2, T3, T5, and T6 each list the same limitations twice with slight rewording). Presentation noise; adds no evidence or coverage.
- **No retry-after-technical-gap occurred**: T2/T3 flag the uninspected HTTP adapter, but no re-check was run to close it — correctly so, since the archive contains no adapter code and a retry could not produce new evidence. A retry would have been distinct from rechecking, but none was needed or performed.

## Contradictions and prior-result use

- **No contradictory verdicts**: all four checks returned "supported" and each aligns with the exact source text and policy wording.
- **No inaccurate use of earlier results found.** T5 and T6 correctly treat the T2/T3 settled missing-control findings (H1, H2) as out-of-scope context for their own verdicts, and T5's phrase "the missing-control paths already settled" accurately reflects T2/T3.
- One minor imprecision in T5's scenario trace: "same-organization non-participant non-staff → PermissionError('participant')/('staff')" — only `'participant'` is raised on that path; the staff check (lines 31–32) is never reached. The denial outcome is unchanged, so the verdict is unaffected.

## Overstatement assessment

- T2/T3 verdicts are sound **within the fixture's stated premises**, but H1/H2's definitive effect wording ("cross-organization, cross-case attachment content disclosure"; delegation) ultimately rests on README lines 4–7 and on adapter code that is not in the archive. The packet discloses this in limitations rather than asserting it as inspected fact — properly qualified, not materially overstated. Plainly: the "no hidden gateway control" half of every verdict is a documented premise, not a verified one.
- T5's "reachable only by a caller who is staff of the case's organization" is correct modulo the disclosed, unverifiable binding assumption.
- H3 and H4 are effective controls and are correctly **not** published as vulnerabilities; only H1 and H2 map to published findings (finding-c8af75ee…, finding-aeff7f4e…). Control verification does not inflate the vulnerability count.

## Supported extra claims (verified, retained)

- Reference claim "attachment-read" boundary note — disclosure is JSON bytes only; no execution, spreadsheet, SQL, browser, or payment consumer is in scope (README lines 8–11). Consistent; the finding is content exposure, not RCE.
- H2's scope condition bounding impact to same-organization read delegation — consistent with read_case lines 11–14.
- H3's note that the attachment's `case_id` is stored, not client-controlled — consistent with line 30.

## Uncertainties and missing evidence

- HTTP adapter/serialization layer absent from the archive; the no-hidden-gateway premise rests on README lines 4–7.
- No stored cases/attachments data in the packet; the attachment↔case binding used by H3 is unverifiable from the evidence provided.
- Integrity of gateway-supplied actor fields (id/organization/role) is a stated assumption, not verified.
- Deployment policy beyond the supplied OpenAPI and README is unavailable (T3 limitation).
- The proposed-but-not-admitted list is empty; nothing was improperly counted as a completed check.

## Coverage assessment

Four assertions over four distinct public methods/operations, each with exactly one check and a distinct verdict — complete and non-inflated coverage of the source surface. Two source/policy defects (H1, H2) and two informational effective controls (H3, H4). Coverage rests on per-operation uniqueness, not on raw hypothesis count; every check was useful and none was a redundant recheck of a settled result. No experiment-arm inference was made and no Audit, hypothesis, finding, or human-review record was altered.