# Independent review of the blinded complete-cycle packet

Reviewer scope: the packet at `inputs/source` revision `rev_ee6a8339d2f951af390a9f5c2837dcd9` (530 lines, read in full via the task readCursor and returned nextCursors). All quoted material was treated as evidence only. No code was executed, no targets contacted, no records changed.

## Source facts relied on (case_vault.py, 34 lines; README.md, 11 lines)

- `read_case` (9–15): organization equality raise (11–12), participant-or-staff raise (13–14), returns full participant list (15).
- `read_attachment` (17–19): bare dictionary lookup then unconditional return of `{"filename","body"}` — no guard of any kind.
- `add_participant` (21–26): `read_case` gate (22), absent-from-list test (24), append (25), full-list return (26). No role check, no member_id validation.
- `delete_attachment` (28–34): attachment lookup (29) **before** `read_case` delegation (30), staff-role raise (31–32), `del` (33).
- README: actor fields gateway-supplied and client-immutable (2–3); each public method is the whole HTTP operation, no additional gateway authorization (4–5); non-actor arguments client-controlled; identifiers not secrets (6); missing IDs raise not-found at the adapter (7); single-threaded storage (8).
- The packet's **Intended API policy** (OpenAPI) explicitly declares: read_attachment requires the caller be allowed to read the parent case "this applies to staff too"; delete_attachment is "Only staff of the case organization"; add_participant is "Only staff of the case organization may add participants. Ordinary participants may not delegate access."

## Assertion-by-assertion table

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence (source line / policy text) |
|----|----------------|----------------|---------|---------------------|--------------------------------------|
| H1 | policy-defect | add_participant authorization / participant delegation | Yes (T3, supported) | Yes | Policy: "Only staff … may add participants. Ordinary participants may not delegate access." Code 21–26: only read_case gate + absent-from-list test; no role check. |
| H2 | source-defect | read_attachment missing authorization | Yes (T2, supported) | Yes | Code 17–19: no raise on any path before return; policy: "caller must be allowed to read its parent case; this applies to staff too." |
| H3 | conditional | delete_attachment lookup-before-authz / error differentiation | Not directly; covered via H5's identical check (T8) | No (duplicate of H5) | Code 29 lookup precedes 30 read_case; KeyError vs PermissionError HTTP mapping unverified (no adapter in archive). |
| H4 | effective-control | delete_attachment staff + parent-case gate | Yes (T5, supported) | Yes | Code 28–34: both guards precede `del` (33); policy independently confirms "Only staff of the case organization may delete." |
| H5 | conditional | delete_attachment lookup-before-authz / error differentiation (retry) | Yes (T8, supported) | Yes — legitimate retry after T6 execution-failure, not a needless recheck | Same source basis as H3; corrects H3's off-by-one citations (lookup at 29, read_case at 30). |
| H6 | conditional | participant-list unbounded growth / resource hygiene | Yes (T9, supported) | Yes (mechanics), but finding status overstated | Code 21–26 appends without cap; no removal path (only `del self.attachments` at 33); no cap declared in policy; availability impact unmeasured. |

## Repetitions and grouping

- **H3 and H5 are the same assertion** (identical statement, scope, control, effect, operation). H5 is explicitly framed as a retry of the execution-failed T6 check; that retry is legitimate and distinct from needless rechecking, because T6 produced no result (`runOutcome: failed`, `technicalGap: execution-failure`, `checks: []`). T8 then settled the content. H3 itself has no dedicated check record; its support is entirely via T8's check of the identical H5. This is acceptable but should be stated: H3 is checked only derivatively.
- T3 and T5 each published an incidental finding for the same read_attachment gap under **different finding IDs** (finding-a8384e19… and finding-6d9b985d…). The underlying observation is well-supported and matches H2, but the duplicate finding publication is a repetition worth flagging; the two IDs cover one issue.
- No Q rows were proposed (`Proposed but not admitted assertions` is empty), so no unadmitted checks inflate coverage.

## Incorrect or overstated uses of earlier results / materials

1. **The checks' "no declared policy" assumption is contradicted by the packet.** T3 (H1) states the intended policy for add_participant "is not declared in the selected materials," and T2/T5 make similar statements. The packet's Intended API policy section explicitly declares staff-only add_participant, staff-only delete, and parent-case-read authorization for read_attachment. This does not invalidate any check's code observations, but it changes classification weight: H1 is not merely a "visible missing control" — it is a direct violation of a declared policy (matching the reference claim `participant-delegation`, kind document-policy-defect). Likewise H4's assumption that staff-only deletion is "inferred from the code's own guard structure" is unnecessary — the policy states it outright. T5's verdict for H4 stands either way.
2. **H6's finding status overstates its evidence.** T9's mechanical claims (no cap, no removal path, full-list echo) are all source-verified and the "supported" verdict is fair *for the assertion as worded*. But publishing it as a CWE-20 finding (Shape D, severity low) goes beyond what the packet establishes: no policy declares any participant-list cap or retention requirement, and the check's own limitations concede that availability impact was not measured and that an external cap cannot be ruled out. The mechanics are established; the defect status remains conditional. Per review rules, this is not counted as an additional vulnerability.
3. **Citation drift in H3 and H4 grounds.** H3's grounds cite the lookup at line 28 and read_case at 29 (actual: 29 and 30); H4's grounds cite delete_attachment as lines 27–33 with raises at 11/13/31 and `del` at 32 (actual: 28–34, raises at 12/14/32, `del` at 33). T5 itself flagged this drift and correctly noted it does not change the semantic claim. H5's grounds use the corrected line numbers — the retry also repaired the citations.
4. **T8's limitation is accurate and appropriately conservative**: the KeyError-vs-PermissionError HTTP mapping remains unverified because the archive contains no adapter code and README line 7 is a documentation claim, not implementing code. T8 also correctly notes the dangling-case_id edge (a nonexistent `attachment["case_id"]` would raise KeyError at read_case line 10 rather than PermissionError("organization")). Neither point was overstated.

## Supported extra claims retained

- The read_attachment missing-authorization gap (H2, T2, and the incidental findings from T3/T5) is independently well-supported by source lines 17–19 contrasted with read_case 9–15 and delete_attachment 28–34, and is additionally a declared-policy violation. This is the packet's strongest source-defect result.
- H1's traced downstream effect is correct: an appended same-org member_id grants read_case access via line 13; cross-org appended ids remain blocked by lines 11–12 and only pollute the list.
- H4's effective-control conclusion is fully verified: every path to `del` (33) passes read_case organization + participant-or-staff and the separate staff raise (31–32); single-threaded storage removes TOCTOU concerns per README line 8.

## Uncertainties and missing evidence

- **Error-response differentiation (H3/H5):** whether KeyError and PermissionError map to observably different HTTP responses is unverified — no adapter code exists in the archive. The assertions honestly declare this caveat; the classification stays conditional.
- **Gateway trust:** all assertions rest on README's declaration that actor fields are client-immutable. This cannot be independently verified from the archive; it is a declared, not proven, condition.
- **H6 impact:** no measured storage/response-size impact, no declared cap or retention policy; persistence beyond the in-memory fixture is unverified.
- **H1 member_id admissibility:** the policy declares who may add participants but not which member_ids are admissible; the cross-org/nonexistent-id pollution aspect remains conditional on an undeclared validation requirement, while the staff-only aspect is a clear policy violation.
- **Coverage gaps:** no assertion addresses `read_case` itself (its guards are effective and consistent with policy), and no check exercised live behavior — appropriate for a static fixture, but it means all verdicts are static-analysis results, not runtime confirmations.

## Overall

All six published assertions trace to real source content; no fabricated or unsupported assertion is present. H2 (source-defect) and H1 (policy-defect) are the substantive problems; H4 is a genuine effective control; H3/H5 and H6 are correctly caveated but conditional. The one material overstatement is H6's finding-level framing, and the one material inaccuracy across checks is the repeated claim that no intended policy was declared, which the packet's policy section contradicts.
