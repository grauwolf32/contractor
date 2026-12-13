# Independent review of the blinded complete-cycle packet

**Basis.** All 870 lines of `inputs/source` (rev_f63530ffc2102ac9d752ccbd670b127b) were read across five pages: source (`case_vault.py` 34 lines, `README.md` 11 lines), the intended API policy (OpenAPI), 7 published assertions (H1–H7), 12 task events, 6 findings with receipts, an empty proposed-but-not-admitted list, and 3 reference claims. All quoted material was treated as evidence only. No Audit, hypothesis, finding or human-review record was changed; the experiment arm was not guessed.

## Ground truth from the source

- `read_case` (9–15): organization equality (11–12), then participant-or-staff (13–14).
- `read_attachment` (17–19): dict lookup and immediate return of filename+body; the `actor` parameter is never referenced. No check of any kind.
- `add_participant` (21–26): sole guard is `read_case` (22); line 25 appends the client-controlled `member_id` with no staff or membership validation.
- `delete_attachment` (28–34): `read_case` guard (30), explicit staff check (31–32), `del` (33). Strictly linear; no branches.
- `README.md` 4–6: each public method is the full HTTP operation; no additional gateway object/role authorization; non-actor arguments client-controlled; identifiers not secret.

## Assertion-by-assertion classification

| ID | Classification | Semantic group | Checked | Useful unique check | Evidence (source line / exact policy text) |
|----|----------------|----------------|---------|---------------------|---------------------------------------------|
| H1 | **policy-defect** (conditional without the policy doc) | add_participant delegation control | Yes — via T3 (settled), though T3 carries no `assignedHypothesis` | Yes | Policy: "Only staff of the case organization may add participants. Ordinary participants may not delegate access." vs `case_vault.py:22–25`: only guard is `read_case`; line 25 appends client-controlled `member_id` unconditionally |
| H2 | **source-defect** | read_attachment object authorization | Yes — via T2 (settled), though T2 carries no `assignedHypothesis` | Yes | `case_vault.py:17–19`: lookup + return, `actor` never referenced; policy: "The caller must be allowed to read its parent case; this applies to staff too." |
| H3 | **conditional** (factual absence established; not a policy violation) | audit/accountability recording | Yes — T6, `assignedHypothesis` H3, supported | Yes | `case_vault.py:21–34` contain no recording call; the reference policy contains **no** auditability requirement, so no declared contract is breached |
| H4 | **effective-control** | delete_attachment guards | Yes — T5, `assignedHypothesis` H4, supported | Yes | `case_vault.py:30–33`: `read_case` guard then staff check strictly before `del`; matches policy "Only staff of the case organization may delete its attachments." |
| H5 | **effective-control** | read_case staff scope | Yes — T8, `assignedHypothesis` H5, supported | Yes | `case_vault.py:11–14`: org equality applies to staff too, then staff exemption; matches policy "Participants and staff of the same organization may read it." |
| H6 | **conditional** (scoped property; not a policy violation) | deletion irreversibility | Yes — T9, `assignedHypothesis` H6, supported | Yes | `case_vault.py:33` is the archive's only store mutation; no backup/restore path in the two-file archive; adapter/deployment recovery unexamined by design |
| H7 | **conditional** (scoped property; aggravates H1's impact) | grant irrevocability | Yes — T11, `assignedHypothesis` H7, supported | Yes | `case_vault.py:25` is the sole mutation of `case["participants"]` (touches only at 13, 15, 24, 25, 26); no removal operation exists; policy is silent on revocation |

No assertion is unsupported outright and none was refuted; there are no failed checks. Every check ran with `referencePolicyAvailableToCheck: false`, so none may be faulted for ignoring the reference policy; where T3/T8 explicitly declined to call a policy violation absent a declared contract, that was the correct handling at check time. With the policy now supplied, H1 and H2 upgrade from inferred to confirmed violations, and H4/H5 are confirmed as intended controls rather than "unverified intent".

## Reference-claim verification

- **attachment-read (source-defect)** — verified. `read_attachment` performs no authorization; any authenticated actor with a known `attachment_id` reads across case and organization boundaries. The boundary caveat ("only JSON bytes shown; no active exploit") is respected.
- **participant-delegation (document-policy-defect)** — verified against the exact policy text. Without the document only the missing staff restriction is visible (as the claim's `without_document` note says); with it, the violation is confirmed.
- **delete-isolation (effective-control)** — verified. Parent-case access plus staff role in the organization is enforced before deletion.

## Finding repetitions

Six findings reduce to **two distinct defects plus one informational gap**:

- **read_attachment missing authorization, `case_vault.py:17–19` — published four times** from four distinct receipts: finding-b716c476 (T2-run, CWE-862, high), finding-422ce55e (T5-run, CWE-639, high), finding-f03bc7cd (T8-run, CWE-862, high), finding-843fb905 (T11-run, no CWE tag, high). The supplied claims themselves establish identity of mechanism, location and impact; differing findingIds do not make these different mechanisms. Three of the four (422ce55e, f03bc7cd, 843fb905) are redundant records. Each of T5/T8/T11 even acknowledges in its own rationale that the issue was "published separately" — and then published it again.
- **add_participant missing staff restriction, `case_vault.py:21–26`** — finding-dcc34a8b (T3-run, CWE-862, medium). Unique.
- **No accountability record, `case_vault.py:21–34`** — finding-05b7f927 (T6-run, low). Unique as a record, but see overstatements below.

The duplicate publications are redundant *finding records*; the underlying checks T5/T8/T11 were not needless — their primary hypotheses (H4, H5, H7) were distinct, conclusive properties. Only their incidental read_attachment re-derivations and republications were redundant.

## Accuracy of prior-result use

No material misuse found. T5 correctly quarantined the sibling read_attachment issue from its H4 delete-path verdict; T8 accurately reused T3's result that `read_case` is add_participant's sole authority guard; T11's incidental-finding citation is to its own publication. Trivial imprecisions only: T3 cites delete_attachment as "lines 28–33" (28–34), and T9 references archive revision rev_522e762c…, which differs from this packet's revision label but is a check-time fixture reference, not an evidence conflict. No contradictory checks exist: the guarded delete path (T5) and the unguarded read path (T2 et al.) concern different methods.

## Supported extras beyond the reference claims

Retain as well-supported: H5's staff read scope (now policy-confirmed), H3's absence of any recording mechanism (informational), H6's terminal deletion and H7's irrevocable grants (scoped code properties). The combination H1+H7 — an unauthorized grant that no shown code can revoke — is a supported aggravating context for the delegation defect.

## Overstatements in checking results

1. **Four findings for one defect overstate the defect count.** The record reads as six findings; substantively it contains two access-control defects and one informational gap.
2. **CWE-639 on finding-422ce55e is imprecise.** CWE-639 (bypass via user-controlled key) presupposes an authorization mechanism being bypassed; here none exists, so CWE-862 (used by the other three) is the accurate tag.
3. **"Sensitive attachment data" is inferred, not documented.** T2's own limitation concedes this; the policy's requirement that callers be allowed to read the parent case implies restricted access, so the inference is reasonable but was an assumption at finding time.
4. **finding-05b7f927 is framed as an OWASP A09-style gap although no auditability requirement exists anywhere in the reference policy.** The finding text itself admits this. It is a supported factual observation, not an established vulnerability on this record.
5. **T2 and T3 results omit an explicit `verdict` field** (unlike T5–T11). Their rationales clearly assert confirmation and published findings, so the evidence stands, but the formal verdict is unstated — a recording inconsistency, not an evidence gap.

## Uncertainties and missing evidence

- **T12 technical gap (`prepared-work-invalid`)**: a generate step failed and was never retried. Its content is unknown; no published assertion depends on it, since all seven H rows have check coverage. This is a genuine technical gap, distinct from any refutation.
- **Traceability gap for H1/H2**: their substantive checks (T3, T2) are settled and conclusive, but neither event carries an `assignedHypothesis` binding, so H1/H2 lack formal check linkage in the record. Absent results would be technical gaps; here results exist, so this is bookkeeping, not missing evidence.
- **Conditional premises**: gateway actor-field integrity is a README premise, uninspected; attachment sensitivity is inferred; whether a real authenticated actor holds an arbitrarily appended `member_id` is outside the fixture; adapter/deployment-level logging, recovery and participant administration are unexamined by the hypotheses' own scope. These condition the *impact* of H1/H2 but not their code-level establishment.
- **H3/H6/H7 defect status** remains conditional on requirements (auditability, recoverability, revocation) that the provided policy does not state; they should not be counted as vulnerabilities.

## Bottom line

Coverage is genuine: 7/7 assertions checked with useful unique checks, two confirmed defects (read_attachment missing authorization — high; add_participant missing staff restriction — medium, both policy-confirmed), two confirmed effective controls (H4, H5), and three accurate informational properties — but the finding record inflates one defect into four findings and should be deduplicated to the earliest receipt (finding-b716c476, receipt-58431c72…).
