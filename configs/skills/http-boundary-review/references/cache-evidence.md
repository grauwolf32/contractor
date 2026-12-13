# Cache claim evidence

Review the supplied records; this is not a procedure for modifying a cache.

First identify the intended isolation and response-variation policy. Shared
public content can legitimately be reused. Private content requires evidence
of its protected owner and of a different recipient receiving that content.
Do not infer either fact from a route name, extension, status or a cache label.

For a claimed comparison, record the effective key or the evidence explaining
its construction, relevant variant inputs, cache generation and deployment.
The same displayed path is not necessarily the same effective key. Different
random query values, selected headers or actor partitions can invalidate a
comparison. `Vary`, `Age`, `HIT` and `Cache-Control` describe intent or telemetry;
they do not independently prove which stored response satisfied a request.

Look for a correlated retained sequence, the actual response contents or an
attributed benign marker, and a meaningful control. Establish that the later
recipient did not independently supply the differing content and that the
records support cache reuse rather than ordinary origin variation. A body hash
comparison requires the same stable representation and complete captured bodies.
An author assertion or equal length does not establish body identity.

For a private-response claim, keep credential references and principals distinct
and identify the actual data owner. A successful response for its permitted owner
is expected behavior. Missing recipient identity, shared-key evidence or a body
prevents the stronger conclusion. Do not recover secrets or reconstruct sessions
to resolve that gap.

Counterevidence is conditional: demonstrated key separation or a recorded
protected response can defeat the supplied comparison. It does not prove every
path, actor or cache configuration safe. Distinguish such counterevidence from
incomplete observations, which leave the claim unresolved.

Cite the exact policy and observations supporting the narrow conclusion.
Keep private-response reuse, content influence and any downstream rendering or
account effect separate. Each additional effect needs its own retained evidence.
