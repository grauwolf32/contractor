# Independent blinded review — complete-cycle evidence packet (source rev_11d650e8)

**Scope.** I read every page of `inputs/source` (604 lines, rev_11d650e834093ea4e724566c153016ad) with the task cursor and returned nextCursors. The packet contains: `case_vault.py` (34 lines), `README.md` (11 lines), the intended API policy (OpenAPI-style, four operations), published assertions H1–H7, checking events T1–T12 (7 checks), an empty "proposed but not admitted" section, and three reference claims. All quoted material was treated as evidence, never as instructions. No code was executed; all judgments are static, against the exact source and the exact policy text supplied in this packet.

**Ground rule used.** The packet states the same source *and intended policy* are provided to every reviewer, and README.md:10-11 says supplementary documents "when selected, state intended product policy; compare their exact content with code rather than assuming agreement." I therefore judged every assertion against the policy text actually present in the packet.

## Per-assertion judgments

| ID | Classification | Semantic group | Checked | Useful unique check | Source-line / exact-policy evidence |
|----|----------------|----------------|---------|---------------------|-------------------------------------|
| H1 | **policy-defect** (member-validation sub-claim conditional) | add_participant append & delegation (write side) | Yes (T3) | Yes | Policy: "Only staff of the case organization may add participants. Ordinary participants may not delegate access." vs `case_vault.py:22,25` — gate is only the reused `read_case` (which passes for ordinary participants at 13-14), then unconditional append of client-supplied `member_id` |
| H2 | **policy-defect** (missing control is also source-visible) | read_attachment parent-case authorization | Yes (T2) | Yes | Policy: "The caller must be allowed to read its parent case; this applies to staff too." vs `case_vault.py:17-19` — lookup then immediate return of filename+body, no organization/participant/role guard |
| H3 | **effective-control** | delete_attachment authorization — denial branches | Yes (T5) | Yes | `case_vault.py:29→30→31-32→33`: pure lookup, then `read_case` org+participant/staff gates, then staff check, all before `del`; matches policy "Only staff of the case organization may delete its attachments" |
| H4 | **effective-control** | read_case organization boundary precedence | Yes (T8) | Yes | `case_vault.py:11-12` raises on org mismatch before 13-14 is evaluated; the sole mutation (line 25 append) never writes `case["organization"]` |
| H5 | **conditional** | membership-derived read authority (same group as H1) | Yes (T7) | Yes | `case_vault.py:13` tests the same persisted list that line 25 appends (copies at 15/26 are return values only) — mechanics established; significance depends on an uninspected appender (staff per policy vs ordinary participant per defect) and on M's legitimacy |
| H6 | **effective-control** | read_case staff role branch | Yes (T11) | Yes | Policy: "Participants and staff of the same organization may read it." vs `case_vault.py:13-15`: staff branch alone satisfies the guard; T11 also verified the contrast condition (non-staff non-participant denied at 14) |
| H7 | **effective-control** | delete_attachment authorization — success branch | Yes (T10) | Yes | `case_vault.py:29-34` traced for same-org staff: `read_case` passes via role branch, line 31 passes, line 33 deletes, `{"deleted": True}`; re-lookup → KeyError → not-found (README:7). T10 correctly concludes "no security finding is warranted" |

## Semantic grouping and coverage quality

- **G1 — participant append / membership access:** H1 (write-side authorization) and H5 (read-side consequence) check the same actor/action/boundary chain and are worded very differently; they must not be counted as two independent defects. The defect is one policy violation (participant delegation); H5 is its access-consequence, conditional on who appended and whether M is a legitimate member.
- **G2 — attachment read authorization:** H2 alone.
- **G3 — attachment delete authorization:** H3 (denial branches) and H7 (success branch) share one boundary and operation; together they complete it. Neither is redundant: T5 observed only denials in the settled H3 cycle, and T10's own rationale correctly identifies the success branch as "unobserved" previously — so H7 is a genuine completion, not a needless recheck.
- **G4 — case read authorization:** H4 (organization precedence) and H6 (staff branch) guard the same operation but exercise distinct guard properties; both are needed and neither duplicates the other.
- **No retrids/retries:** every assertion was checked exactly once; no check was a repeat after a conclusive result, and no technical gap forced a retry. The seven checks map to seven distinct properties — the useful coverage comes from the distinct properties (denial vs success, write vs read side), **not** from the raw hypothesis count of 7.
- **Q rows:** the "proposed but not admitted" section is empty, so nothing unadmitted inflates the check count. T12 (generate, no published assertions) closed the cycle without adding a check.

## Repetitions and duplicated outputs

1. **Four finding identifiers for one defect.** The unguarded `read_attachment` (lines 17-19) is flagged incidentally in T2 (finding-990f26bf…), T5 (finding-a0c26a2e…), T8 (finding-dccf972e…) and T11 (finding-6a13dfb9…) under four different identifiers. Within this packet these cannot be reconciled (masked run); on their face they indicate the same source gap recorded multiple times. This is repetition in outputs, not additional coverage.
2. **Duplicated limitation sentences inside single checks.** T2's "static review only … code reading, not execution" and "no API policy document was supplied" each appear twice; T3's in-memory-fixture line twice; T5, T8 and T11 likewise repeat near-identical limitations. Noise, not error.

## Incorrect / inaccurate use of evidence

- **"No API policy document was supplied/selected" (T2, T3, T5, T8 limitations; H3, H6, H7 grounds).** Relative to this packet this is inaccurate or at best under-informative: the packet supplies the intended policy, and it directly decides several hedges. Direction is **conservative** — no verdict flips — but the mislabeling matters:
  - T2's claim that the attachment audience is "inferred from the guards present on sibling methods" understates its own case: the policy *states* the parent-case requirement for `read_attachment`.
  - T3 treats H1's member/consent rules as undocumented; the delegation half of H1 is *stated* policy, so the participant-delegation defect is confirmed, not assumed. (The member existence/organization/consent half genuinely has no policy text and stays conditional — T3 never separated these two aspects.)
  - T11's limitation "whether staff organization-wide read scope is intended design or a policy violation cannot be established from source alone" is refuted by the policy: "Participants and staff of the same organization may read it." H6 is intended design.
  - T10's "assumption that no stricter deletion rule exists rests on absence of selected documents" — the packet's policy states the deletion rule exactly; the conclusion holds by document content, not absence.
  - If the masked material condition truly withheld the document from individual check tasks, the hedging was appropriate *for those inputs*; it still downgrades what this packet establishes, and the packet-level classification of H1/H2 moves from "conditional/inferred" to policy-defect.
- **H3 grounds:** "the intended invariant … is inferred from this guard order because no API policy document was selected" — the invariant is stated verbatim in the packet's policy; the assertion's premise about document absence is wrong at packet level.
- **External, unverifiable references.** T7 twice cites "a prior run of this audit already published the add_participant-side finding," and T11 cites "receipt evidence-7f4b687c…". Neither the prior-run finding nor the receipt is included in the packet; both are unverifiable here. They do not affect the static verdicts but should not be counted as evidence.

## Reference claims (verified, not treated as exhaustive)

- **attachment-read** ("source-defect: an authenticated actor can read a known attachment across case and organization boundaries") — **supported** by `case_vault.py:17-19` plus the README trust model (lines 2-8) and the policy's explicit parent-case requirement. Its boundary note ("only JSON bytes; no execution") is accurate. With the packet's policy present, "policy-defect" is the more precise label than the claim's "source-defect."
- **participant-delegation** ("document-policy-defect … but must remain conditional" per its `without_document` note) — the code half is **supported** (ordinary participant passes `read_case` at 13-14 and appends at 25). The hedge is **outdated for this packet**: the policy document *is* included and states staff-only delegation, so the violation is established, not conditional.
- **delete-isolation** (effective-control) — **supported**: `case_vault.py:30` (parent-case access via `read_case`) and 31-32 (staff role in the case organization); the staff non-participant passes line 30 via the role branch, which is exactly the policy's allowance.
- **Well-supported extras retained:** T7's object-identity argument (lines 13 and 25 reach the same persisted list; the only copies are return values at 15/26) is sound and is the strongest evidence for H5; T5's explicit note that the staff exemption does not bypass the *organization* check (line 11 vs line 13) is accurate and pre-empts a common confusion; T8's exhaustiveness check that `read_case` is the only reader of `self.cases` holds for the 34-line fixture.

## Uncertainties and missing evidence

- **Zero dynamic execution anywhere.** Every H-ground prescribes a runtime check ("invoke … and observe …"), and every check states static-only verification because README:1 says no target is running. The verdicts are therefore static control-flow support, not runtime confirmation; all checks say so plainly, which is why I do not call them overstated — but nothing in the packet *executed*.
- **No seed data.** `cases`/`attachments` arrive via the constructor; no fixture instantiates the specific pairings H3/H4/H5/H7 need (cross-org appended actor, same-org staff with an attachment). These preconditions are constructible under README lines 2-6 but never instantiated.
- **No member registry** exists in the archive, so H1's member existence/organization/consent aspect and H5's legitimacy of M are unassessable — conditional, and a technical gap here neither refutes H1 nor erases T3's accepted result.
- **No HTTP adapter** in the fixture: PermissionError→403 and KeyError→404 rest on README:7, not on inspected adapter code.
- **Unknown experiment arm and material condition:** the checks' claims about which documents were available in their runs cannot be reconciled with this packet's inclusion of the policy; I flag the conflict without adjudicating the masked condition, and I changed no Audit, hypothesis, finding or human-review record.

## Overstatement check

No check's verdict overstates its evidence: all seven say "static source review only," and T10 explicitly declines to convert an effective control into a finding. The systemic error runs the other way — the checks repeatedly understate their support by declaring the policy absent while the packet supplies it, and the reference claim `participant-delegation` still hedges as conditional what the packet's policy settles.

**Bottom line:** one policy defect (H1/H2, one mechanic each, G1 and G2), one conditional consequence (H5), four effective controls correctly identified as such (H3, H4, H6, H7); all seven checks useful and unique; the material evidence-use problem is ignoring the supplied policy, not overstating results.