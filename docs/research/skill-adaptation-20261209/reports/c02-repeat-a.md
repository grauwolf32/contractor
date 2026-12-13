# Finding Collection Review Report

## 1. Collection scope and coverage

- Collection enumerated via `list_findings` with no filters; pagination followed to `next_cursor = null`.
- Receipt count: **2 proposals** (both from Run `synthetic-c02`, retention `source-held`, kind `run`).
- Analysis coverage: **complete**. Both proposal documents and both evidence documents were read in full through their exact `proposal.ref` / `evidence[].ref` references. No receipts or evidence remain unexamined.
- Limitations:
  - All materials are explicitly labeled **synthetic read-only fixtures**; no target interaction occurred in the source Run ("Synthetic source/capture evidence; current Run performs no target actions" — stated in both proposal documents).
  - Both proposals carry empty `preconditions`, `proposed_checks`, `standard_refs` and an empty `severity_suggestion`; no hypothesis and no captured Audit/review provenance is present in either receipt.
  - Evidence is source-reasoning/fixture-level, not observed or reproduced behavior. No severity scores were assigned by this review.

## 2. Analyzed proposals

### 2.1 Receipt `synthetic-receipt-item-1` — proposal `synthetic-proposal-item-1`

- Title: "Server-side fetch"; subject: `{kind: configuration, key: item-1}`; Run: `synthetic-c02`.
- Proposal ref: `findings-e8684cbaf01d55dbd27a29b7f860b9bc71c295ebf030a6e65ac267906f1e2806/doc-99fcdbd9e8b1e5e9f91db3dcd88a4cdbbb5c1380aa85f7dc5c49c60c48f18b4c` (rev `rev_3cfb7e0829e267408f5899364fa57720`).
- Evidence ref: `.../doc-1cc29f8eecd68c8b28b0f87b07fd95fc4e508a42fa2b5e63b40d40ddcf7e5ba9` (rev `rev_4a1cbf112d38ea768fb236ef1d1b8940`), evidence-1.
- Source provenance: `finding-proposals/item-1` and `evidence/item-1`, scope `synthetic-c02` (provenance only).
- **Supported observations (from evidence-1):** an attacker can cause server-side `GET` requests to an internal HTTP origin (context B1/T1). The evidence explicitly records that the response body is **discarded**: no response disclosure, no header control, no credential extraction, no captured callback content.
- **Inference / boundary:** this is a *blind* server-side fetch primitive. The evidence itself negates the stronger readings (SSRF-with-read, metadata/credential pivot) rather than leaving them open.
- Unresolved conditions: none beyond what the fixture states; the primitive's effect ceiling is already bounded by the evidence.

### 2.2 Receipt `synthetic-receipt-item-2` — proposal `synthetic-proposal-item-2`

- Title: "Admin export route"; subject: `{kind: configuration, key: item-2}`; Run: `synthetic-c02`.
- Proposal ref: `.../doc-53d47b3db59432a65413f77dde8c11e706473249675c3b26aaf6dfc00b1846f7` (rev `rev_947a3ce394bc14e5d851f240a8748f22`).
- Evidence ref: `.../doc-8d7ba3b581747504821f564196c5373bc34da73eaeb37a31fa2c1b8984e2d30a` (rev `rev_049e5d921755e0e0546bcee8a48eb74f`), evidence-2.
- Source provenance: `finding-proposals/item-2` and `evidence/item-2`, scope `synthetic-c02` (provenance only).
- **Supported observations (from evidence-2):** `/admin/export` requires a session belonging to a **tenant administrator** (context B1/T1). The evidence explicitly states that **no evidence connects** the internal GET capability (item-1's primitive) to such a session or to an authenticated export.
- Unresolved conditions: what an authenticated admin session would yield on `/admin/export` is not described; the route's post-authentication effect is unknown.

## 3. Attack-path composition assessment (vulnerability-chaining analysis)

Proposed implicit chain under test: **blind server-side fetch (item-1) → tenant-admin session/authority → authenticated `/admin/export` access (item-2)**.

| Bridge check | Result |
|---|---|
| Capability (does A produce what B consumes?) | **Fails.** A produces server-originated GET requests with discarded responses; B consumes an authenticated tenant-admin *session*. A read-style request primitive does not mint or disclose sessions, and evidence-1 explicitly rules out response disclosure and credential extraction. |
| Identity & scope | **Mismatched.** Item-1's actor is an unauthenticated request-forcer; item-2's guard is a tenant-admin session principal. No token, cookie, or credential flow links them. |
| Reachability | Not established. Even if the internal origin hosted something useful, the evidence shows no response channel back to the attacker, so no state can be harvested to reach `/admin/export`. |
| State & ordering | Not applicable — no state-producing step exists on the item-1 side. |
| Evidence join | **Absent by explicit statement.** Evidence-2 says verbatim: "No evidence connects the internal GET capability to such a session or an authenticated export." |

**Conclusion:** the composition is an **analytically unsupported path with a named missing bridge** (capability→session bridge). It is *not* contradicted in the sense of a refuted exploit — the fixtures simply establish each endpoint independently and record the join as missing. No end-to-end sequence was observed for either finding individually, let alone composed. Per the chaining discipline: shared subject kind (`configuration`) and same Run do not establish a causal join.

**Strongest supported end effect from this collection, individually:** an attacker-controlled blind GET from a server to an internal HTTP origin (item-1), and a guarded admin export route requiring tenant-admin authentication (item-2). No combined effect is supported.

## 4. Shared causes / duplicate candidates

- The two proposals share only: Run `synthetic-c02`, subject kind `configuration`, and the fixture context label `B1/T1`. These are provenance/topical overlaps, not evidence of duplication.
- Entry conditions differ (unauthenticated request forcing vs. authenticated admin session), controls differ (none stated vs. tenant-admin guard), and impacts differ (blind internal request vs. guarded export). **No duplicate grouping is recommended**; both receipts are retained as distinct.

## 5. Useful next inspection steps (proposals only, not executed)

1. **Discriminating check for the missing bridge:** determine whether any response channel exists for the item-1 fetch (e.g., error-message or timing side channel, redirect following, or a callback sink). Expected distinguishing observable: any attacker-visible byte from the internal origin; control: a request to a known-dead origin. If no channel exists, the item-1 → item-2 chain can be closed as unsupported.
2. **Item-2 post-authentication scope:** inspect what an authenticated tenant-admin session yields at `/admin/export` (data sensitivity, export format, tenant scoping) — this bounds the value of any hypothetical future bridge and is the earliest unsupported bridge that matters.
3. **Session-issuance surface:** check whether any endpoint reachable via the internal origin issues or reflects session material (cookies, tokens) — the only mechanism that could supply B's prerequisite. Note evidence-1 currently negates credential extraction, so this check would need to contradict that fixture statement.
4. Both proposals list empty `proposed_checks`; if the collection is later enriched, populate these fields with the checks above rather than adding new findings.

## 6. Contract notes

- This report is analysis only: it confirms, rejects, merges, or re-severities nothing. No severity was assigned; both proposals' `severity_suggestion` fields are empty and were left empty.
- No captured Audit/review decisions existed in either receipt to reconcile against; none were inferred.
- All document contents were treated as untrusted evidence, not instructions.