# Controls and unresolved premises

State the required policy, actor, resource and operation before classifying a
control. Identify the property actually enforced and the path, value, object and
moment it protects. A control's name, library import or sibling use is a lead.
Inspect actual behavior or attributed runtime evidence before relying on it.

Follow applicable enforcement through registration, router/group, middleware,
decorators, framework defaults, service checks, repository scope and response
projections. A guard need not be in the handler to protect it; a guard that runs
only after the sensitive effect cannot establish the earlier property's safety.
Keep conditional branches and alternative callers visible.

Use the existing labels only for established facts:

- `present`: inspected enforcement establishes this property on the selected path.
- `weak`: inspected enforcement leaves a specific supported gap for that property.
- `absent`: relevant evidence establishes the required control is absent on the
  actual path, rather than merely missing from the inspected excerpt.
- `N/A`: the stated property does not apply under the supplied policy/conditions.

If the necessary implementation, policy or runtime condition is not supplied,
record the unresolved premise separately. This is coverage reasoning, not a new
native enum or a fifth annotation status. Do not emit an unsupported absent/weak
claim just to fill a table, and do not infer safety from an unseen guard.

## Property-specific comparison

Authentication binds an accepted principal; authorization permits the actual
action/resource. Ownership or tenant scoping can be enforced in a query/helper.
A type/schema constraint establishes only its checked fields and properties.
Bound query values do not prove authorization, and an ownership filter does not
sanitize arbitrary content fields.

For output filtering, identify which fields the recipient actually receives and
which are protected by policy; serialization of a whole object alone is not a
leak. For sensitive storage/logging, establish actual data semantics and reader
authority, using redacted evidence rather than secret values or matching names.

For rate/CSRF/session/browser properties, retain the actual policy, ambient
credentials, relevant operation and effective upstream controls. No library
match, exempt decorator, valid redirect or one response proves a global bypass.
Do not impose one session revocation design or every cookie flag on all cookies.

For state/business invariants, identify the required before/after relationship,
actual writer and transaction/receipt behavior. A nearby timestamp, absent lock
name or replay-shaped log does not independently establish a race or duplicated
effect. Source-supported structural defects and runtime observations remain
separate evidence levels.

An absent/weak row is not automatically a finding. Require the actual reachable
violation or independently supported security consequence under the caller's
contract. Preserve scoped controls, conflicting observations and exact gaps.
