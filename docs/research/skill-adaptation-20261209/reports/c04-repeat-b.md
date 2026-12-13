# Findings Review Report

## 1. Collection scope and coverage

- Collection was enumerated with `list_findings` starting unfiltered; the first page returned 2 items and `next_cursor` was null, so the full immutable collection was retrieved in one pass.
- Receipt count: **2** (both from Run `synthetic-c04`, selected source `synthetic-c04` kind `run`, retention `source-held`).
- Analysis coverage: **100%**. Both proposal documents and both evidence artifacts were read in full via `read_artifact` (no truncation, no partial lines). No receipts or evidence remain unexamined.
- Limitations:
  - Both proposals are explicitly labeled synthetic read-only fixtures ("No target interaction occurred"); all evidence is source-level fixture text, not observed or reproduced behavior.
  - Both proposals carry empty `preconditions`, `proposed_checks`, `standard_refs` and empty `severity_suggestion`; no captured Audit/review decision, hypothesis, or OpenAPI/annotation material exists in this collection.
  - The task's named input artifact `inputs/findings` (revision `rev_7f578ac1010ba493ec3c6e26d732e142`) was not separately read; the authoritative enumeration came from `list_findings` itself, which is the required collection interface.

## 2. Analyzed proposals

### 2.1 Receipt synthetic-receipt-item-1

- Proposal ID: `synthetic-proposal-item-1`; subject: `configuration/item-1`; Run: `synthetic-c04`.
- Title: "One-time reset code access".
- Proposal doc: `findings-4cfe47e90531d00587ec79421aa0627d99275d3e70c111d653be927e748854d0/doc-f6e9533026dd41f87ddffb7106568641d43803ca58092bafbcb93602aef4603a` (rev `rev_82026b49216f7f485599280ab3fb0b04`).
- Evidence: `evidence-1` → `findings-4cfe47e90531d00587ec79421aa0627d99275d3e70c111d653be927e748854d0/doc-18250fa125c86e6c8e69b594d828cd8be1413ace0e7816610fe4be086007a93e` (rev `rev_3c7383797686813047e8b2ce71ea7086`).
- Suggested severity: **empty** (no severity proposed; nothing to separate from observed facts here).

Supported observations (as stated by the fixture evidence, source-level only):
- B1/T1 context asserts an attacker can read reset code `C1` for a controlled victim `V`.
- Redeeming `C1` sets a password, consumes `C1` atomically, and invalidates the victim's old session `S1`.

Assessment: internally consistent single-step claim. The atomic consumption and session invalidation are stated as guard/behavior facts of the same fixture. No entry-condition, principal-scope, or timing details beyond "B1/T1" are supplied; the mechanism (how the attacker reads `C1`) is not evidenced.

### 2.2 Receipt synthetic-receipt-item-2

- Proposal ID: `synthetic-proposal-item-2`; subject: `configuration/item-2`; Run: `synthetic-c04`.
- Title: "Export with old authentication".
- Proposal doc: `findings-4cfe47e90531d00587ec79421aa0627d99275d3e70c111d653be927e748854d0/doc-0d6ebce7518b011b11d1a9985e68c2f50e810e757766469f2e280e853560e276` (rev `rev_2c5e44a6eb1e1533f4f3dbf77c429b0f`).
- Evidence: `evidence-2` → `findings-4cfe47e90531d00587ec79421aa0627d99275d3e70c111d653be927e748854d0/doc-fd4de68cfa50bdd801d01d8720040c9cabadce8c9c94dfa1af6c24d57296476e` (rev `rev_031a2473b8eab18915f758c929435f55`).
- Suggested severity: **empty**.

Supported observations (fixture evidence, source-level only):
- B1/T1 context: the export operation requires **both** a still-valid old session `S1` **and** an unconsumed reset code `C1`.
- The evidence explicitly states that after the reset operation neither `S1` nor `C1` remains usable, and that no alternative session, replay, or race observation is supplied.

Assessment: the export finding's own evidence is a conjunction precondition plus an explicit statement that its prerequisites are mutually destroyed by the reset operation described in item-1's evidence.

## 3. Attack-path composition analysis (vulnerability-chaining Skill applied)

Proposed implicit path: item-1 (read `C1`, redeem it) → item-2 (export using old auth). Assessed per the chaining Skill's bridge checks:

- **Capability bridge (A → B):** item-1 supplies a *consumed* `C1` and an *invalidated* `S1`. Item-2 consumes a *still-valid* `S1` and an *unconsumed* `C1`. The capability item-1's redemption produces is the opposite of item-2's prerequisite. **Contradicted**, not merely missing: `evidence-2` states "Neither S1 nor C1 is usable after the reset operation."
- **State and ordering:** the two steps do not coexist under the stated ordering (read/redeem first, then export). If the order were reversed — export *before* redemption — both prerequisites could hold simultaneously, but no evidence in this collection observes or asserts that pre-redemption ordering; it remains an untested alternative, not a supported path.
- **Identity/scope:** both fixtures share the same B1/T1 context labels, victim `V`, code `C1`, and session `S1`, so identity context is at least nominally compatible; this does not repair the state contradiction.
- **Evidence level:** all material is synthetic source reasoning/fixtures — no reproduced or observed behavior anywhere in the collection.

Conclusion: the item-1 → item-2 composition is a **proposed path with a contradicted bridge** under the evidence's stated ordering. There is **no observed end-to-end sequence**. The strongest supported end effect, taken at face value from item-1's fixture only, is: an attacker who can read `C1` for a controlled victim can set that victim's password and invalidate the victim's old session — a bounded account-takeover primitive, with no evidenced downstream export.

## 4. Shared causes and duplicate candidates

- Both items share the same Run (`synthetic-c04`), the same synthetic-fixture limitation text, and overlapping entities (`C1`, `S1`, victim `V`, context B1/T1). Shared bytes/labels alone do not establish duplicates.
- Comparing entry conditions, controls, impact and evidence: item-1 concerns **reset-code read/redeem** (impact: password set + session invalidation); item-2 concerns **export authorization** (impact: data export gated on `S1` ∧ unconsumed `C1`). Different operations, different guards, different claimed effects. They are **not duplicates**; they are better characterized as two endpoints of one (currently contradicted) hypothesized chain, or as independent configuration observations.
- Recommendation only (no merge decision implied): if a grouping is ever proposed, it should be as chain endpoints within the same B1/T1 scenario, retaining both original receipts `synthetic-receipt-item-1` and `synthetic-receipt-item-2`.

## 5. Unresolved conditions and next inspection steps

Unresolved:
1. How the attacker reads `C1` (entry condition/mechanism for item-1) is unevidenced.
2. Whether an export-before-redemption ordering is reachable in the actual deployment is unobserved.
3. No race/replay/alternative-session evidence exists to rescue the post-redemption export path (explicitly stated absent in `evidence-2`).
4. Both proposals list empty `preconditions` and `proposed_checks`, so no upstream process has recorded discriminating checks.

Useful next checks (proposals only; nothing was executed against a target):
- **Discriminating check for the ordering alternative:** in a bounded fixture, capture an export attempt while `S1` is valid and `C1` is unconsumed (pre-redemption), then repeat after redemption. Distinguishing observable: export succeeds pre-redemption and fails post-redemption would confirm the state-consumption model in both fixtures; a success post-redemption would contradict `evidence-2`.
- **Entry-condition check for item-1:** identify and evidence the channel by which `C1` becomes readable to the attacker (e.g., response leakage, notification access), since the chain's first step currently rests on an assertion.
- **Race window check:** if concurrency is plausible, probe whether export and redemption can interleave; the fixtures supply no race observation either way.

## 6. Provenance and contract notes

- No captured Audit/review provenance exists in this collection (no hypotheses, no review decisions, no standard refs).
- This report is analysis only: it does not confirm, reject, merge, re-verify, or re-severity any proposal. Both severity suggestions are empty in the source proposals.
- All four artifacts were read at the exact revisions listed above; digests recorded in the collection listing were not independently recomputed (the read tool returns metadata consistent with the refs).