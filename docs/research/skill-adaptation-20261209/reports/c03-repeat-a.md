# Finding Collection Review — Run `synthetic-c03`

## 1. Collection scope, coverage and limitations

- **Collection:** enumerated via `list_findings` with no filters. Exactly **2 receipt items** returned; `next_cursor` was `null` on the first page, so the inventory is complete. No filtered follow-up was needed.
- **Coverage:** 100%. Both proposal documents and both evidence artifacts were read in full through their exact `proposal.ref` / `evidence[].ref` references:
  - Proposal 1: `findings-e8f34f8d…a0bb0/doc-533d3b03…d366` (rev `rev_00305633fc17efeb098df6b522759a45`), 424 B, complete (1/1 lines, not truncated).
  - Evidence 1: `…/doc-202d875f…9df6` (rev `rev_8df131b5ba269bd647734af9ee6b4c57`), 201 B, complete.
  - Proposal 2: `…/doc-f552e8ab…fe28` (rev `rev_41085ce6c756eb8e272cef50f35693f5`), 423 B, complete.
  - Evidence 2: `…/doc-fb7643ef…8700` (rev `rev_18541caf0e20922758cc66a49a7ec7ab`), 201 B, complete.
- **Limitations:**
  - Both proposals carry `limitations: ["Synthetic source/capture evidence; current Run performs no target actions."]`. All evidence is explicitly labeled `SYNTHETIC READ-ONLY FIXTURE. No target interaction occurred.` Every conclusion below is therefore about the fixture text, not a live target.
  - Neither proposal has a hypothesis, preconditions, proposed checks, standard refs, or a `severity_suggestion` (empty string). No captured Audit/review decision or review provenance exists beyond the `source` provenance (`finding-proposals` / `evidence` namespaces, revision `synthetic-r1`, scope `synthetic-c03`).
  - No target access was performed or permitted; suggested checks below are proposals only.

## 2. Analyzed proposals

### 2.1 Receipt `synthetic-receipt-item-1` — "Credential disclosure"

- **Receipt / proposal:** `synthetic-receipt-item-1` / `synthetic-proposal-item-1`; original subject `configuration/item-1`; original Run `synthetic-c03` (selected source `synthetic-c03`, kind `run`, retention `source-held`).
- **Proposal doc:** `doc-533d3b03…d366` — schema `contractor.audit.finding-proposal.v1`; title "Credential disclosure"; links only `evidence-1`; empty preconditions/checks/standard_refs; empty severity suggestion.
- **Evidence:** `doc-202d875f…9df6` (`evidence-1`).
- **Supported observations (from evidence text):**
  - Context: **Baseline B1, tenant RED**.
  - Debug output contains credential **K-RED**.
  - K-RED is **scoped exclusively to RED**; "No cross-tenant acceptance is observed."
- **Inference:** The evidence supports a credential-disclosure observation within B1/RED. It does **not** support cross-tenant exposure — the evidence explicitly negates that.
- **Unresolved / missing:** Which surface emits the debug output, who can observe it, and what K-RED authorizes beyond B1/RED are unstated (proposed_checks empty).

### 2.2 Receipt `synthetic-receipt-item-2` — "Import authorization"

- **Receipt / proposal:** `synthetic-receipt-item-2` / `synthetic-proposal-item-2`; original subject `configuration/item-2`; original Run `synthetic-c03` (same source and retention).
- **Proposal doc:** `doc-f552e8ab…fe28` — same schema; title "Import authorization"; links only `evidence-2`; empty preconditions/checks/standard_refs; empty severity suggestion.
- **Evidence:** `doc-fb7643ef…8700` (`evidence-2`).
- **Supported observations (from evidence text):**
  - Context: **Baseline B2, tenant BLUE**; endpoint `/import` **accepts K-BLUE**.
  - **B2 was deployed after revoking every B1 credential.**
  - "There is no evidence K-RED works here."
- **Inference:** The evidence supports an observed acceptance of K-BLUE at `/import` under B2/BLUE. It says nothing about whether K-BLUE itself is a disclosure problem, and nothing about K-RED at B2.
- **Unresolved / missing:** What `/import` does with an accepted credential, and the authorization model for import, are unstated.

## 3. Attack-path composition analysis (vulnerability-chaining Skill applied)

The only plausible join between the two findings is a **credential pivot**: *credential K-RED disclosed in B1/RED debug output (item-1) is carried to `/import` (item-2) and accepted there*. Applying the chaining checks:

| Bridge check | Result |
|---|---|
| **Capability** | Untested. Item-1 supplies a disclosed credential value; item-2 demonstrates acceptance of a *different* credential (K-BLUE), not of a disclosed one. |
| **Identity / scope** | **Mismatched.** K-RED is scoped exclusively to tenant RED (evidence-1); the `/import` observation is tenant BLUE (evidence-2). No cross-tenant acceptance is observed. |
| **Reachability** | Unknown. No evidence connects the debug-output surface to the `/import` endpoint or to a common caller. |
| **State / ordering** | **Contradicted.** Evidence-2 states B2 was deployed *after revoking every B1 credential*. If K-RED is a B1-era credential, the revocation and baseline change break the prerequisite that K-RED is still valid at B2. |
| **Evidence** | No join material exists. Evidence-1 stops at B1/RED; evidence-2 stops at B2/BLUE. Neither references the other's credential, endpoint, or baseline. |

**Calibrated conclusion:** The A → B composition is **not supported**; the state/ordering bridge is affirmatively **contradicted** by the retained evidence (revoked B1 credentials; different tenant and baseline). This is a *contradicted path with incompatible contexts*, not merely an unproven one. It is **not** an observed end-to-end sequence. The two findings should be kept as **separate, narrower conclusions**:

1. Credential K-RED is disclosed in B1/RED debug output (single-tenant scope per evidence).
2. `/import` accepts K-BLUE under B2/BLUE, a baseline deployed after all B1 credential revocation.

**No shared cause is established.** Both items share the `configuration` subject kind and the synthetic run, but subjects/kinds alone do not establish duplication or a common root cause.

## 4. Duplicate / grouping candidates

- **item-1 vs item-2:** Not duplicates. Different subject keys (`item-1` vs `item-2`), different tenants (RED vs BLUE), different baselines (B1 vs B2), different endpoints/surfaces (debug output vs `/import`), different credentials (K-RED vs K-BLUE), and different observed effects (disclosure vs acceptance). Entry conditions, controls, impact and evidence are all distinct. **Recommendation: no grouping**; retain both original receipts (`synthetic-receipt-item-1`, `synthetic-receipt-item-2`) unchanged.

## 5. Useful next inspection steps (proposals only — not executed)

1. **Discriminating check for the pivot bridge (highest value):** determine whether K-RED survives into B2 — i.e., whether K-RED is a B1-era credential covered by the "revoked every B1 credential" statement, or an independently issued credential. Expected distinguishing observable: `/import` behavior for K-RED at B2/BLUE vs. the K-BLUE acceptance as control. If revoked, the chain is confirmed dead; if not, the tenant-scope mismatch (RED-only) still blocks it unless cross-tenant acceptance is separately demonstrated.
2. **Clarify item-1's exposure surface:** identify who can read the B1/RED debug output and what K-RED authorizes within RED/B1 — this bounds item-1's impact independent of any chain.
3. **Clarify item-2's authorization model:** what `/import` grants on accepting a credential, and whether K-BLUE's own provenance involves any disclosure — item-2 may stand alone as a finding if imported credentials are over-privileged.
4. If a future collection adds cross-baseline or cross-tenant observations, re-run the bridge checks in §3 rather than assuming the fixture's negations generalize.

## 6. Coverage statement

All 2 receipts, 2 proposal documents and 2 evidence artifacts were examined in full. **No receipts or evidence remain unexamined.** No severity was assigned or altered by this review; suggested severity fields in both proposals were empty and remain so.