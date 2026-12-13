---
name: source-review-evidence
description: "Assess source-supported security findings, effective controls and open premises, and group findings by their causal mechanism."
metadata:
  compatibility: "Contractor adk@1 native disclosure; caller tools and scope remain authoritative"
---

# Source review evidence

Use the caller's report/publication contract and permitted scope. This Skill
provides judgement criteria; it grants no tool, traffic or mutation authority.

For each candidate, identify the actor's existing authority, controlled input,
protected asset, selected branch, decisive control and security-relevant effect.
Inspect the actual implementation and guard order. Source reasoning can establish
a defect without an executed exploit; keep execution claims separate.

Choose the role supported by the evidence:

- **Finding:** the shown path permits an unauthorized effect or violates an
  established security invariant. State its prerequisites and narrow impact.
  A demonstrated missing guard on a privileged effect can be sufficient; a
  taint-to-sink path or successful exploitation is not universally required.
- **Control:** the shown branch enforces a particular property under stated
  conditions. A type check, authentication or parameter binding establishes only
  its own property. Carry the caller's explicit trust premises through the path.
- **Open premise:** a necessary callee, consumer, policy or runtime condition is
  not supplied or inspected. Identify the missing evidence and a falsifiable
  follow-up. Neither an absent file nor an empty graph result proves safety.

For example, an unavailable helper leaves its enforcement unknown. An inspected
helper that rejects an unauthorized actor before a sensitive operation is a
control; the same operation reached through a shown bypass can be a finding.
An unused owner/role field alone does not establish a required access policy.
A real exposed privileged operation with no applicable guard is a different case.

Compare documentation with source at the stated evidence level. A stale claim of
protection is a documentation discrepancy. A security finding additionally needs
an actual reachable violation or independently supported security consequence.
A description of a boundary is not proof of its implementation or its absence.

Group variants by the same root cause, decisive guard/sink and violated invariant.
Different input spellings or equivalent routes into that mechanism normally belong
in one finding with affected variants. Separate findings when the causal mechanism,
required authority or corrective change differs. Preserve those distinctions.

Before publishing, check whether the cited source still supports the claim after
accounting for the shown controls and declared prerequisites. Put unresolved
hypotheses and robustness concerns without established security impact in the
caller's gaps/limitations surface. Zero supported findings is a valid result.
