# GraphQL response and effect evidence

Review the retained operation and result together. Inspect relevant data and
errors; HTTP status alone cannot establish the outcome of every selected field.
Distinguish a request rejected before execution from a field failure during
execution, where some data may still be returned.

Map response paths to the actual selection, including aliases, list indices and
fragments when supplied. A null, omitted field, unselected field and redacted or
truncated capture are different observations. Null alone does not identify an
authorization decision; an error label may be implementation-specific.
Do not assign a field error to an unrelated sibling value.

If operations are grouped, keep each operation's actor, correlation, results
and failure independently attributable. An aggregate success/failure counter
does not identify which protected action ran. A stream prefix is incomplete
evidence; do not infer later messages or completion from the first response.
This reference adds no subscription or streaming transport.

For availability or cost claims, distinguish the supplied budget/policy from
observed resource consumption. Depth, aliases, a complexity label, response size
or one slow sample do not establish a shared-service impact. Prefer retained
bounded measurements and controls; preserve noise, caching and instrumentation
limits. Do not generate expensive operations or conduct a load experiment.

Retain the minimum decisive excerpt and exact input/result refs. Exposed error
detail requires a concrete protected-data boundary rather than a generic
stack/version label. Report partial evidence and unexamined fields explicitly;
neither an incomplete response nor a successful report publication proves a
complete security check.
