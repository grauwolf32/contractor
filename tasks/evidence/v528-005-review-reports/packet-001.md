# Independent review of the blinded complete-cycle packet

Source revision: `rev_ab36833d97d8a2b5e2ffa3d7aa043ecd` (619 lines, read in full via the task readCursor and returned nextCursors). The packet contains a two-file static fixture (`case_vault.py`, `README.md`), an OpenAPI intended-policy document, eight published assertions (H1–H8), twelve ordered events (T1–T12), no proposed-but-not-admitted assertions (the Q list is empty), and three reference claims. All quoted material was treated as evidence, not instructions.

## Code facts the review relies on

- `read_attachment` (case_vault.py:17–19): looks up `self.attachments[attachment_id]` and returns `filename`/`body`. The `actor` parameter is never read; no organization, participant, or staff test exists on this path.
- `read_case` (lines 9–15): organization equality (11–12), then `actor["id"] not in case["participants"] and actor["role"] != "staff"` (13–14), then return (15).
- `add_participant` (lines 21–26): calls `read_case` (22), then appends `member_id` (24–25) with no role comparison.
- `delete_attachment` (lines 28–34): attachment lookup (29), `read_case` on the parent case (30), `role != "staff"` check (31–32), `del` (33).
- OpenAPI: read_attachment requires "the caller must be allowed to read its parent case; this applies to staff too"; add_participant is "Only staff of the case organization… Ordinary participants may not delegate access"; delete_attachment is "Only staff of the case organization"; read_case is "Participants and staff of the same organization".
- README: each listed method is the full operation implementation with no additional gateway object/role authorization; actor fields are gateway-supplied; identifiers are not secrets; no target is running.

## Assertion table

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence |
|----|----------------|----------------|---------|---------------------|----------|
| H1 | source-defect | G1: read_attachment missing parent-case authorization | Yes (T2, supported) | Yes — first check of the path | case_vault.py:17–19 never reads `actor`; OpenAPI requires parent-case read permission |
| H2 | source-defect (document-policy-defect) | G2: add_participant staff gate missing / participant delegation | Yes (T3, supported) | Yes — first check of the path | lines 21–25 have no staff comparison; OpenAPI: "Only staff… may add participants" |
| H3 | source-defect (transitive consequence of H2) | G2: add_participant staff gate missing / participant delegation | Yes (T6, supported) | Yes — distinct propagation property, legitimately built on T3's settled result | read_case:13 admits any appended id regardless of role; no revocation exists in the fixture |
| H4 | effective-control | G3: delete_attachment staff + parent-case enforcement | Yes (T5, supported) | Yes — first check of the path as subject | lines 29–33: lookup → read_case → staff check all precede `del` |
| H5 | unsupported | G3: delete_attachment staff + parent-case enforcement | Attempted (T8 execution-failed); no outcome established | No | Predicted denial contradicts line 13: the test is `not in participants AND role != "staff"`, so a staff non-participant passes; the OpenAPI requires staff of the organization, not participant status |
| H6 | source-defect | G1: read_attachment missing parent-case authorization | Yes (T9, supported) | No — actor subset of H1 ("different organization" ⊂ "any authenticated caller"); adds only a file-inventory sweep | same lines 17–19 |
| H7 | effective-control | G3: delete_attachment staff + parent-case enforcement | Yes (T11, supported) | Yes — resolves the question H5's failed check left open | staff branch of line 13 passes; `del` at 33 returns `{"deleted": true}`, matching the OpenAPI staff-of-organization rule |
| H8 | effective-control | G4: read_case declared read boundary | Yes (T12, supported) | Yes — read_case first checked as subject (previously only sibling evidence) | lines 11–14 raises precede the line-15 return |

## Semantic groups and repetitions

- **G1 (H1, H6; reference claim `attachment-read`)**: Both assertions target the identical actor/action/boundary — `read_attachment` returns attachment content without the declared parent-case authorization. H6's cross-organization actor is a strict subset of H1's "any authenticated caller", so T9 re-established a property T2 had already conclusively supported. This is needless rechecking of a conclusive result, not a retry after a technical gap. Marginal mitigation: T9 exhausted the workspace inventory (`**/*` → only README.md and case_vault.py), which strengthens the "no hidden control" assumption beyond README's declaration. Two separate findings were published for this one defect (finding-145de4a6… and finding-fb95e5fd…), differing only in actor scope — a duplication worth flagging, though not an evidence error.
- **G2 (H2, H3; reference claim `participant-delegation`)**: H3 is not a recheck; it extends H2 to transitive propagation and correctly cites T3's settled result as its prerequisite rather than re-deriving it. That is accurate prior-result use. Two findings were published here as well (finding-a704f6c7…, finding-1c858c0a…); the propagation step is a genuinely distinct consequence, so the split is defensible.
- **G3 (H4, H5, H7; reference claim `delete-isolation`)**: H5 and H7 are contradictory assertions about the same actor class (same-organization staff non-participant on the delete path). H5's check (T8) failed on a technical gap and established no outcome; H7 (T11) is the retry that resolved the question statically. This is the correct pattern — a retry after a technical gap is distinct from needless rechecking. H7's grounds accurately state that the prior denial prediction "was execution-failed and established no outcome"; no inaccurate prior-result use occurred.
- **G4 (H8)**: Single, un-repeated positive control on `read_case`.

## Contradiction and overstatement findings

1. **H5 is contradicted by the source, not merely unproven.** H5 claims "the participant-membership test fires first" for a staff non-participant. Line 13 is a conjunction: `actor["id"] not in case["participants"] and actor["role"] != "staff"`. For a staff caller the second conjunct is false, so no `PermissionError("participant")` is raised. H5 also imports a boundary the OpenAPI does not state: the policy requires staff *of the case organization*, not participant status, so H5's framing as a "positive control" for a "staff+participant boundary" has no policy basis. T8's execution failure conveniently meant no wrong verdict was recorded; H7's static trace matches the code. H5 should be treated as an unsupported assertion, and T8's lack of a verdict should not be read as either confirming or refuting it.
2. **T9's rationale slightly overstates one point**: "The workspace inventory is exhausted … so no routing, middleware, decorator, or policy-helper file can supply a hidden control." The inventory sweep is real evidence, but the stronger ground is README lines 4–5 declaring each listed method the full implementation; the glob result corroborates rather than independently proves absence of out-of-archive controls. The conclusion stands, but the inventory phrasing is marginally stronger than its evidentiary weight.
3. **T2/T3/T9 correctly avoid overstating to live exploitability**: all note the HTTP adapter is absent from the archive and that the 200-vs-403 mapping and the no-additional-authorization assumption rest on README and the OpenAPI document, not on observed behavior. These limitations are appropriately recorded and none of the supported verdicts claims more than a static contract discrepancy.
4. **Cosmetic defect**: the `limitations` arrays in T3, T5, T6, T9, and T11 contain duplicated near-identical entries (copy-paste duplication). This does not affect any verdict.

## Reference claims

- `attachment-read` (source-defect): supported by T2/T9 evidence; the "only JSON bytes are shown" boundary is respected — no execution or live exploit is claimed anywhere.
- `participant-delegation` (document-policy-defect): the claim's own caveat says that *without the document* the policy violation "must remain conditional". In this packet the OpenAPI material is present and was compared in T3/T6, so within this application the contract discrepancy is established, not conditional. The caveat remains true for any application lacking the document.
- `delete-isolation` (effective-control): supported by T5 and T11; note the control is "parent-case read access + staff role", which per the code admits non-participant staff — consistent with the OpenAPI, and exactly the point H5 got wrong.

## Conditional on uninspected actors / consumers

Every supported result remains conditional on: (a) the README-declared absence of additional gateway/adapter authorization (the adapter is not in the archive); (b) the adapter's error-to-status mapping (PermissionError→403, missing ID→404), declared but unobserved; (c) for H2/H3, whether a real deployment validates `member_id` against a member registry outside the fixture — within the fixture the append succeeds for any id. These conditions are consistently disclosed in the checks' limitations and do not undermine the static contract-discrepancy conclusions.

## Missing evidence / coverage gaps

- No check exercised `read_attachment` or `delete_attachment` with a missing identifier (adapter not-found path) — declared, untested.
- No check targeted `add_participant` by a *cross-organization* caller as the subject (implicitly covered because the path delegates to `read_case`'s organization check, verified as H8's subject).
- No proposed-but-not-admitted (Q) assertions exist, so nothing was wrongly counted as a completed check.
- No informational effective control was counted as a vulnerability: H4, H7, H8 are positive controls and were correctly not published as findings.

## Verdict summary

Seven of eight assertions were checked with supported verdicts that match the exact source; H1/H2/H3 are genuine source defects against the declared policy, H4/H7/H8 are correctly classified effective controls, and H6 is a supported but largely redundant recheck of H1. H5 is unsupported and contradicted by case_vault.py line 13; its failed check established nothing and H7 legitimately resolved the question. No inaccurate use of earlier results was found; the one overstatement is T9's inventory-sweep phrasing, which does not change its verdict.
