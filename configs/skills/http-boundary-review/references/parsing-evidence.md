# Component interpretation evidence

Use retained request records, parser/decision traces and the supplied policy to
compare how components interpreted one correlated operation. Do not generate
ambiguous requests, payload variants or connection-level probes.

Identify each component, its observation point and the exact operation it
handled. Preserve ordering, repeated entries and normalization information in
the available evidence. A map that has already collapsed repeated fields cannot
show which occurrences were on the wire. An application log may describe a
normalized request, rather than what an upstream component received.

Compare the value checked by a policy/authorization decision with the value
actually consumed by the operation. Record principal, resource and operation
binding. A demonstrated interpretation difference without a consequential
boundary effect supports a narrower parser discrepancy, not an access bypass.
An unusual header or duplicate field accepted by both sides is not enough.

For routing or proxy metadata, distinguish client-provided input, trusted ingress
metadata and the value the downstream consumer used. A reflected host, path or
address does not prove it influenced an authorization, data destination or
security-sensitive decision. Missing ingress provenance remains a specific gap.

Do not apply a generic first/last-value table to an unobserved framework/version.
Parser choice, configuration and intermediary normalization can change behavior.
Similarly, a source branch is not evidence that the deployment executed it.
If correlation or the consumed value is absent, state that the comparison cannot
establish the proposed effect from the supplied records.

Consistent interpretation, explicit rejection, or a separately enforced final
policy can supply counterevidence for the recorded conditions. They do not prove
all alternative paths safe. Transport normalization or missing connection state
also cannot be interpreted as a negative framing result.

In the report, separate policy, observed values, actual effect, controls and
unobserved requirements. Cite exact native evidence refs; retain the caller's
existing result and Finding decision boundaries.
