# Session prerequisites for a specific operation

Contractor adaptation of Decepticon auth-mapping and cookie-audit methodology.

Start with one relevant route/action and a controlled context that actually
reaches it. Record origin, method, principal, tenant, assurance and evidence.
Describe a cookie by name/scope/attributes or protected reference, not its value.

Compare a small useful set of states: for example, no session, the known working
session and a deliberate change to one relevant cookie or assurance condition.
Keep other request inputs and the test resource comparable. A redirect, error or
timing change can identify a prerequisite to investigate; it does not prove the
underlying sink executed or an authorization boundary failed.

If the full jar works and removing a cookie changes the result, inspect what
that cookie controls. It may select a tenant, route, CSRF state or preference
rather than authenticate the actor. Interacting/redundant cookies mean one-at-a-
time removal is not an exhaustive dependency analysis. Narrow further only
within the caller's budget and explain the remaining ambiguity.

Separate request cookies from session state held by the server, bearer tokens,
gateway-injected identity and a downstream service's credentials. Never carry
one adapter's session assumptions into another without its promised semantics.
Cookie flags or an auth route's existence are observations, not standalone proof
of a vulnerability. Establish the affected principal/resource and actual effect.

A useful handoff identifies the required state, how the controlled fixture
obtained it, its freshness/consumption constraints and the exact confirming
capture. Missing accounts or session mutation operations leave a named gap;
do not enumerate unrelated roles or guess secret values to fill it.
