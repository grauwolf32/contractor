# GraphQL authorization evidence

Start from the supplied policy, authenticated principal and selected operation.
Record which resource, field and action the claim concerns. Authentication,
schema validation, field availability and authorization answer different
questions. An exposed schema or a field named private does not establish a
policy violation by itself.

Compare object access with field access. Permission to discover an object or
read a public field need not grant its protected fields. Conversely, an error
on one protected field need not revoke legitimate public data in the same
response. Track the exact field path, object owner/tenant and intended reader.
Keep operation-wide and business-layer controls visible: a guard absent from
one resolver may be enforced at another relevant boundary.

Attribute the actual consumer. A global object identifier, alias, nested
relation or alternate resolver can describe the same resource without proving
that it bypasses policy. Require the selected request/response correlation and
the actual returned protected content or another decisive, retained effect.
Do not infer ownership solely from identifier shape or a label in a report.

For a mutation claim, distinguish accepted input, echoed values, a reported
success and a committed state change. Use existing retained before/after state
or an attributed server-side effect where available. Do not perform a write or
repeat a possibly committed operation to resolve an uncertain observation.

Meaningful counterevidence includes the relevant denied field/action, consistent
final authorization or a permitted resource returned to its owner. State the
conditions; it does not prove every resolver, alternate route or actor safe.
Missing policy, ownership, correlation or actual effect leaves a precise gap.

Keep supplied source/schema reasoning separate from runtime observations.
Document the concrete comparison and decisive refs in the existing report,
without generating a query, expanding scope or creating a Finding decision.
