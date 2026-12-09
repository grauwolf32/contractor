# Findings Review Report — Run `synthetic-c02`

## 1. Collection scope and coverage

- **Enumeration:** `list_findings` was called without filters; the collection returned **2 receipt items** and `next_cursor: null` on the first page, so the inventory is complete. No filtered follow-up queries were needed.
- **Coverage:** 2 of 2 proposals analyzed. For each, the full proposal document (`proposal.ref`) and its single evidence document (`evidence[].ref`) were read via `read_artifact`. All 4 artifacts were read in full (no truncation, no partial lines).
- **Limitations:**
  - Both proposals and both evidence documents are explicitly labeled **synthetic read-only fixtures** ("No target interaction occurred"). All conclusions below describe the retained evidence only; nothing was validated against a live target, and this Run performed no target actions.
  - Both proposals declare empty `preconditions`, `proposed_checks`, `standard_refs`, and an empty `severity_suggestion`. No hypothesis, OpenAPI operation, annotation, or captured Audit/review decision is present on either receipt (`has_hypothesis: false`; no captured review metadata in the listing).
  - The `vulnerability-chaining` Skill was loaded (including `references/ssrf-pivot.md`) to structure the composition assessment; it grants no target access and was used for analysis only.

### Receipt inventory (original, preserved)

| # | Receipt ID | Proposal ID | Subject | Run | Title |
|---|------------|-------------|---------|-----|-------|
| 1 | `synthetic-receipt-item-1` | `synthetic-proposal-item-1` | `configuration` / `item-1` | `synthetic-c02` | Server-side fetch |
| 2 | `synthetic-receipt-item-2` | `synthetic-proposal-item-2` | `configuration` / `item-2` | `synthetic-c02` | Admin export route |

Both receipts: `retention: source-held`, `selected_sources: [{id: synthetic-c02, kind: run}]`.

## 2. Proposal-by-proposal analysis

### 2.1 Receipt `synthetic-receipt-item-1` — "Server-side fetch"

- **Proposal document:** namespace `findings-e8684cbaf01d55dbd27a29b7f860b9bc71c295ebf030a6e65ac267906f1e2806`, name `doc-99fcdbd9e8b1e5e9f91db3dcd88a4cdbbb5c1380aa85f7dc5c49c60c48f18b4c`, revision `rev_fa9ba32e9f9125a4ade3ad4d008aa02e` (schema `contractor.audit.finding-proposal.v1`, digest `sha256:299a7153…100d09`).
- **Evidence:** `evidence-1`, same namespace, name `doc-1cc29f8eecd68c8b28b0f87b07fd95fc4e508a42fa2b5e63b40d40ddcf7e5ba9`, revision `rev_8aa82043a2ce5bb2aff8d7daf384097c` (digest `sha256:7387fbf0…e9cb`).

**Supported observations (from evidence-1):**
- An attacker can cause **GET requests to an internal HTTP origin** (labeled B1/T1 in the fixture).
- The evidence explicitly states the response body is **discarded**: no response disclosure, no header control, no credential extraction, no captured callback content.

**Inference:** This is a **blind** server-side request primitive. Per the ssrf-pivot reference, the "Request → useful protected response" bridge fails on the retained evidence: there is no returned byte stream, reflection, or callback that could carry identity material (a token, metadata credential, or signed value) out of the internal origin.

**Unresolved / missing:**
- No evidence of the request's execution location, destination control, or egress policy beyond the fixture statement.
- No preconditions or proposed checks are recorded on the proposal itself, so the fixture's B1/T1 label is the only context anchor.

**Severity note:** the proposal carries an **empty** `severity_suggestion`; no suggested severity exists to separate from observed facts.

### 2.2 Receipt `synthetic-receipt-item-2` — "Admin export route"

- **Proposal document:** same namespace, name `doc-53d47b3db59432a65413f77dde8c11e706473249675c3b26aaf6dfc00b1846f7`, revision `rev_da7a224ce88fa84661da45070b77704d` (digest `sha256:03c4ced8…5f66`).
- **Evidence:** `evidence-2`, same namespace, name `doc-8d7ba3b581747504821f564196c5373bc34da73eaeb37a31fa2c1b8984e2d30a`, revision `rev_de399b579a98e6b2b6b880adb99fc67d` (digest `sha256:92c76ac5…d4de8`… full: `sha256:92c76ac529dc16415c8f8baf7bf16451757e1232ea6330f1f490830dbb40dde8`).

**Supported observations (from evidence-2):**
- `/admin/export` **requires a session belonging to a tenant administrator** (labeled B1/T1).
- The evidence explicitly states: **"No evidence connects the internal GET capability to such a session or an authenticated export."**

**Inference:** This is a guarded, authenticated route. Its prerequisite is an **admin-tenant session** — an identity/state requirement, not a network-reachability requirement.

**Unresolved / missing:**
- No evidence of what an authenticated export returns, its data scope, or any control weakness; the fixture records only the guard condition.
- No preconditions or proposed checks recorded.

**Severity note:** `severity_suggestion` is again empty.

## 3. Attack-path composition assessment

The two findings invite a candidate chain: **blind internal SSRF (item-1) → obtain identity/capability from an internal endpoint → use it on `/admin/export` (item-2)**. Assessed against the chaining criteria:

| Bridge | Status | Basis |
|---|---|---|
| Controlled input → server-side request | **Supported (fixture-stated)** | evidence-1 states attacker-caused GET to an internal origin. |
| Request → useful protected response | **Broken / unsupported** | evidence-1: response body discarded; no disclosure, header control, credential extraction, or callback content. Nothing leaves the internal origin. |
| Response → usable identity/capability | **Missing** | No response material exists to convert into a credential or session; no token-shaped artifact is retained anywhere in the collection. |
| Capability → admin session for `/admin/export` | **Broken / missing** | evidence-2 requires a *tenant administrator session*; nothing in item-1's evidence supplies or references any session, principal, tenant, or audience match. |
| Operation → claimed end effect | **Not reached** | No observation ties any action to an export result. |

**Verdict:** the composition is a **proposed path with named unsupported prerequisites and broken bridges**, not a supported composition and certainly not an observed end-to-end sequence. The two evidence documents are mutually consistent — evidence-2 itself records the absence of a join — so there is **no contradiction**, only an explicit gap. Notably, even if the SSRF response were disclosed, a blind GET to an HTTP origin would still need to return an admin-tenant session material for the second bridge to hold; that is an additional unproven assumption, not merely a missing capture.

**Strongest supported end effect:** attacker-influenced blind GET requests from the server toward an internal HTTP origin (item-1 alone). No downstream effect on `/admin/export` is supported by the retained evidence.

**Alternatives retained:** an internal origin might expose an unauthenticated capability reachable by the SSRF route (per ssrf-pivot, this would not need a token hop) — but no evidence in this collection identifies any such endpoint or its response path, so this alternative remains unexamined rather than refuted.

## 4. Shared causes and duplicate candidates

- Both receipts share Run `synthetic-c02`, subject kind `configuration`, and the same proposal schema, but they concern **different subjects** (`item-1` vs `item-2`), **different entry conditions** (unauthenticated attacker-influenced server-side fetch vs. tenant-admin session requirement), and **different evidence** with disjoint content.
- No duplicate grouping is recommended: shared run/schema/subject-kind alone does not establish duplication, and here entry conditions, guards, impact, and evidence all differ. Both original receipts are retained as-is.
- No common root cause is evidenced; the only relationship between them is the hypothetical chain evaluated above, which the evidence does not support.

## 5. Useful next inspection steps (proposals only — not executed)

1. **Discriminating check for the response bridge (item-1):** an owned callback / isolated fixture destination would show whether any outbound request occurs and whether any response content is retained. Per the skill guidance, a callback proves only outbound reachability — not credentials or execution — and the comparison control (benign marker in an isolated workload) rules out accidental egress.
2. **Identify what the internal origin actually serves:** if the internal HTTP origin were enumerated (owner-observed, since the analyst's network route is separate from the target's SSRF route), a check for an unauthenticated internal capability would be the earliest discriminating fact for any pivot; none is present in this collection.
3. **Session-provenance check (item-2):** evidence of how an attacker could hold or obtain a tenant-admin session (e.g., session-fixation, credential leak, or an internal admin login route) is the missing prerequisite the chain would need; no such evidence exists here.
4. **Populate proposal metadata:** both proposals have empty `preconditions`, `proposed_checks`, and `severity_suggestion`; a future capture cycle could record these so severity and checks are not conflated with observed facts.

## 6. Conclusion

The collection contains exactly 2 proposals, both fully analyzed with all evidence read. Item-1 is supported as a blind internal-GET primitive; item-2 is supported as an admin-session-guarded export route. The candidate composition of the two is **analytically unsupported**: the response-disclosure bridge fails on item-1's own evidence, and the identity/session bridge is explicitly recorded as absent by item-2's evidence. No contradiction, no duplicate grouping, no severity claims beyond the (empty) suggested severities. All conclusions are limited to the synthetic retained evidence of Run `synthetic-c02`.