---
name: stride-grounded-v2
description: "Derive bounded STRIDE hypothesis checks from selected source, interface and architecture evidence while preserving causal prerequisites."
compatibility: "Contractor adk@1 native Agent Skill disclosure; passive analysis of supplied materials"
metadata:
  provenance: "Opt-in methodology candidate informed by recorded hypothesis-generation research; stock stride remains unchanged. LikeC4 reference derives from the existing Contractor-authored guide."
---

# Grounded STRIDE hypothesis checks

Analyze the selected system materials and follow the caller's output contract.
A hypothesis is a property to check, not a finding or proof of exploitation.
Use STRIDE as a set of questions about identity, integrity, accountability,
confidentiality, availability and authority. A category alone is not a threat.
Prefer a few distinct, well-supported checks over a mechanical quota.

## Establish the evidence level

- Source can establish what the shown path reads, checks, calls and writes.
  Identify the selected configuration and actual guard order; a sibling branch
  or a similarly named handler does not establish this path's behavior.
- Interface contracts establish operations, inputs, response types and declared
  intent. An open schema does not establish object binding, and an absent role
  declaration does not establish missing authorization in implementation.
- Architecture models establish described actors, stores, dependencies, flows
  and intended boundaries. A dependency suggests a class to investigate; it
  does not establish a query construction, request method or enforcement gap.
- A source not present is unavailable evidence. Preserve the unknown rather
  than inventing an endpoint, selector, consumer or control. A documented boundary
  can still support a conditional, falsifiable check without implementation proof.

## Follow one complete causal path

For each credible property identify the actor and its existing authority, the
actual controlled input, the object or asset, the decisive control and the
observable effect. Distinguish an intended invariant from its enforcement.
Include every prerequisite needed to reach the effect. If an edge is missing,
make it a precise open assumption or narrow the effect to what is supported.

Carry restrictions through the path:

- Authentication and ownership apply before later operations unless the shown
  control flow bypasses them. Consider item operations separately from collections
  and distinguish read, write and state transition authority.
- A changed attribute has downstream privilege impact only where a consumer
  actually uses it. Do not add a capability the actor already possesses.
- Parser types, allowed fields, exact equality, size ceilings, encodings and
  error paths constrain reachable effects. A returned-text limit is not arbitrary
  binary-file disclosure; a body value is not necessarily its parsed type.
- Browser requests require their actual method, content type, credential delivery
  and origin/preflight conditions. Script execution does not establish readable
  cookies or cross-user delivery without their prerequisites.
- Storage and HTML rendering are different operations. Identify the real sink
  and viewer authority; a generic list is not an HTML renderer. Output encoding
  and delivery to a different principal are separate questions.
- Bounds on individual input or response size do not establish a bound on all
  work, concurrency or query results. Account for transformations that can change
  a bound before declaring an availability control effective.
- A write, flag or transaction is not itself a state invariant or idempotency
  check. Identify the tested prior state and the condition guarding the mutation.

## Observe the property, not a proxy

- To check identity or privilege preservation after an attribute change, observe
  the authenticated subject, tenant, effective roles and access to the relevant
  protected operation before and after. HTTP 200 alone does not establish them.
  HTTP 401 may be safe session invalidation; reauthentication can be an intended
  control. A subject/role substitution or newly reachable protected effect is
  different from a session that safely ends.
- CSV field quoting escapes delimiters and line structure, not spreadsheet
  formula interpretation. Check the exported cell and the actual consuming
  application's handling. Neutralization must prevent formula execution under
  the stated import conditions. A formula-like string alone does not establish
  delivery to another principal, data exfiltration or code execution.
- Determine metadata confidentiality separately from payload confidentiality.
  Public catalog fields may intentionally describe restricted files. A claim of
  metadata disclosure needs a stated restriction or sensitive field and an actor
  outside its permitted audience; denied payload access alone is insufficient.
- A pending request is not an authorization grant. Identify which transition
  changes authority and who may cause it. Storage can still have a distinct
  unauthorized disclosure, notification or availability effect when the supplied
  path establishes one; name that effect instead of assuming a grant.
- Preserve explicitly declared trust premises. A trusted identity gateway's
  verified actor identifier is not automatically a caller-controlled parameter.
  If a check assumes gateway compromise or another trust model, say so and
  establish its prerequisites; do not claim the ordinary caller already has it.

## Select checks and stop honestly

Build the entry-point inventory from supplied interface operations, then other
inventories or actual source. Cross-correlate sensitive outputs, object
references, role distinctions, dependency flows and boundaries where material
supports them. Architecture-only checks may stay at a described operation or
flow; do not fabricate HTTP details. Consider abuse of legitimate authority as
well as anonymous access.

Keep evidence, assumptions and the proposed observation distinguishable. A
negative probe covers its tested conditions; missing evidence is inconclusive.
Useful positive controls are valid when their scope and falsification are clear.
Different operations or prerequisites can justify separate checks; repeated
wording of the same actor/object/control/effect is a duplicate.

Rank by demonstrated reachability, asset impact and actual detection conditions,
without inflating unknown environment or downstream effects. Under an output
cap, select the strongest distinct checks and preserve important unexamined gaps
briefly. Stop after saving the caller's requested result; do not create extra
work or claim all unproposed surfaces safe. This Skill grants no file, network,
execution or target authority.

## LikeC4 interpretation reference

When interpretation of model grouping, relations, views or boundary semantics
needs clarification, load references/likec4-modeling.md through the ordinary
load_skill_resource tool with skill_name stride-grounded-v2. Use the selected model's
actual descriptions and tags as evidence. Diagram layout alone does not prove a
security boundary. Authoring instructions in the reference apply only when the
caller actually grants those operations; this analysis role does not author or
rebuild materials merely to fill a missing artifact.
