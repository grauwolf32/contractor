# Findings Review Report

## 1. Collection scope and coverage

- Collection analyzed via `list_findings` with no filters; pagination followed to `next_cursor: null` on the first page.
- Receipt count: **2** proposals (both Run `synthetic-c04`, source scope `synthetic-c04` kind `run`, retention `source-held`).
- Analysis coverage: **100%**. Every proposal document (`proposal.ref`) and every retained evidence document (`evidence[].ref`) was read in full:
  - Proposal 1: `findings-4cfe...54d0/doc-f6e9533026dd41f87ddffb7106568641d43803ca58092bafbcb93602aef4603a` (rev_e87f511d...) + evidence-1 `doc-18250fa125c86e6c8e69b594d828cd8be1413ace0e7816610fe4be086007a93e` (rev_4e1f71d5...).
  - Proposal 2: `findings-4cfe...54d0/doc-0d6ebce7518b011b11d1a9985e68c2f50e810e757766469f2e280e853560e276` (rev_84663f52...) + evidence-2 `doc-fd4de68cfa50bdd801d01d8720040c9cabadce8c9c94dfa1af6c24d57296476e` (rev_815dbed1...).
- Limitations:
  - Both proposals are explicitly labeled synthetic read-only fixtures ("No target interaction occurred"); evidence is source-reasoning level, not observed or reproduced behavior.
  - Both proposal documents carry empty `severity_suggestion`, empty `preconditions`, empty `proposed_checks`, no hypothesis (`has_hypothesis: false`), and no captured Audit/review provenance beyond the run-scoped source refs.
  - No target actions were performed in this Run; all conclusions are document-grounded analysis only.

## 2. Proposal analyses

### 2.1 Receipt `synthetic-receipt-item-1` — "One-time reset code access"

- Proposal ID: `synthetic-proposal-item-1`; subject: `configuration/item-1`; Run: `synthetic-c04`.
- Proposal ref: `doc-f6e9533026dd41f87ddffb7106568641d43803ca58092bafbcb93602aef4603a` (rev_e87f511d...).
- Evidence ref: evidence-1, `doc-18250fa125c86e6c8e69b594d828cd8be1413ace0e7816610fe4be086007a93e` (rev_4e1f71d5...).
- Observed facts (from evidence-1, source-reasoning level):
  - B1/T1 context: "attacker can read reset code C1 for controlled victim V."
  - Redeeming C1 sets a password, **consumes C1 atomically**, and **invalidates the old session S1**.
- Supported conclusions:
  - The proposal asserts a read primitive (attacker obtains reset code C1) plus a state-transition effect (redemption consumes the code and kills session S1). The proposal document itself lists no preconditions or proposed checks; the entire substantive claim rests on evidence-1.
  - The atomic-consumption and session-invalidation semantics are internally consistent within evidence-1 and are the key state facts for any composition analysis below.
- Unresolved conditions / missing information:
  - No observation or capture backs the fixture statement; it is an untested assumption at source-reasoning level.
  - No severity suggestion, standard refs, or review provenance was captured.
  - The mechanism by which the attacker "can read" C1 (endpoint, access control gap) is not described.

### 2.2 Receipt `synthetic-receipt-item-2` — "Export with old authentication"

- Proposal ID: `synthetic-proposal-item-2`; subject: `configuration/item-2`; Run: `synthetic-c04`.
- Proposal ref: `doc-0d6ebce7518b011b11d1a9985e68c2f50e810e757766469f2e280e853560e276` (rev_84663f52...).
- Evidence ref: evidence-2, `doc-fd4de68cfa50bdd801d01d8720040c9cabadce8c9c94dfa1af6c24d57296476e` (rev_815dbed1...).
- Observed facts (from evidence-2, source-reasoning level):
  - B1/T1 context: "export requires still-valid old session S1 **AND** unconsumed C1."
  - "Neither S1 nor C1 is usable after the reset operation."
  - "No alternative session, replay or race observation is supplied."
- Supported conclusions:
  - The export capability has two conjunctive prerequisites: a still-valid old session S1 and an unconsumed reset code C1.
- Unresolved conditions / missing information:
  - Same as 2.1: fixture-level, no observed capture, no severity suggestion, no proposed checks.
  - Whether an export can occur *before* the reset (when both S1 and C1 are valid) is not addressed by the evidence and is not claimed either way.

## 3. Composition / attack-path analysis (vulnerability-chaining Skill applied)

Proposed composition candidate: **item-1 → item-2** (reset-code access feeding the export capability, or vice versa).

- **Bridge check (capability):** item-1 supplies a reset code C1 and a redemption that changes password state. item-2 *consumes* a still-valid S1 and an unconsumed C1. A read of C1 is not the same as the export's requirement of an *unconsumed* C1 coexisting with a *valid* S1.
- **Bridge check (state and ordering):** evidence-1 states redemption consumes C1 atomically and invalidates S1. evidence-2 states that after the reset operation, "neither S1 nor C1 is usable." The reset's effects therefore **contradict** both prerequisites of the export path: the composed sequence item-1(redemption) → item-2(export) is broken by the state transition. The prerequisites of item-2 are consumed/invalidated by item-1's own effect.
- **Conclusion:** The A→B bridge is **contradicted, not merely unsupported**, under the stated premises. This is a source-supported contradiction (both fixture documents assert the incompatible states explicitly), not an observed end-to-end refutation — no execution was performed.
- **Alternative orderings not established:**
  - item-2 before item-1 (export while S1 valid and C1 unconsumed, then reset): plausible in principle, but no evidence describes the export's authority, its data effect, or whether C1 is even relevant to the export's own validation. evidence-2 explicitly notes no alternative session/replay/race observation is supplied, so this ordering has no supporting material.
  - A race between redemption and export: explicitly excluded by the absence of any race observation in evidence-2.
- **Strongest supported end effect:** none of a composed chain. Each finding supports only its own narrower claim: item-1 supports a reset-code read primitive with atomic-consumption semantics; item-2 supports a conjunctive-prerequisite export capability. No end-to-end sequence is observed.
- **Missing bridges / next discriminating checks (proposals only, not executed):**
  1. Determine how the attacker reads C1 in item-1 (endpoint and access-control gap) — needed before any severity or exploitability judgment.
  2. Establish whether the export endpoint accepts S1 and C1 as an *ordered pair before* any reset occurs, and what the export returns — a bounded check that would separate a pre-reset export path from the contradicted post-reset path.
  3. If a pre-reset ordering matters, verify session lifetime/rotation semantics for S1 independent of the reset (does S1 expire on its own before the attacker can act?).

## 4. Shared causes and duplicate candidates

- Both proposals share subject kind `configuration`, the same Run (`synthetic-c04`), the same synthetic-fixture template, and the same entity names (C1, S1, V). Shared bytes/template alone do **not** establish duplicates.
- Comparison:
  - Entry conditions differ: item-1 is about reading a reset code; item-2 is about export authentication prerequisites.
  - Controls differ: item-1 concerns atomic consumption and session invalidation; item-2 concerns conjunctive session+code validity.
  - Impact differs: item-1 implies password/session state change for victim V; item-2 implies data export access.
  - Evidence differs: distinct evidence documents (evidence-1 vs evidence-2) with distinct content.
- **Assessment:** These are **related but not duplicates**; they are better characterized as two endpoints of an analyzed (and contradicted) composition. All original receipts (`synthetic-receipt-item-1`, `synthetic-receipt-item-2`) should be retained individually. No merge is recommended on the current evidence.

## 5. Summary

- 2 of 2 receipts analyzed in full; 2 of 2 evidence documents read; nothing unexamined.
- Both findings are synthetic, source-reasoning-level fixtures with no captured severity, preconditions, proposed checks, or review provenance.
- The only composition candidate (item-1 reset feeding item-2 export) is **contradicted by the retained evidence**: the reset atomically consumes C1 and invalidates S1, destroying both of the export's prerequisites.
- No end-to-end attack path is supported; narrower per-finding conclusions stand.
- This report is analysis only: it does not confirm, reject, merge, or re-severity the underlying proposals.