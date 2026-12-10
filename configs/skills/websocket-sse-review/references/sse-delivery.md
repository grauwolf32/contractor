# SSE delivery and reconnect evidence

Identify native EventSource versus another streaming client. Attribute the
initiating document origin, final response origin, actual credential conditions
and client-side delivery. Native EventSource uses CORS request semantics;
do not copy the claim that SSE bypasses CORS. A proxy or non-browser reader can
receive bytes without establishing that page script can read them.

Separate HTTP success and received chunks from complete protocol events and
actual consumer dispatch. EventSource parses UTF-8 data and dispatches events
at event boundaries; comments, partial data and an unfinished final event do
not establish a delivered application value. Keep event data, type and cursor
distinct. A marker such as DONE has only its application's supplied semantics,
not a universal EventSource completion meaning.

For a protected-read claim, correlate the actual browser dispatch/recipient and
protected content with policy and credentials. A content-type label or status
alone is insufficient. Conversely, a later error does not revoke a previously
observed delivery. A CORS-blocked browser comparison is scoped counterevidence
for script-readable disclosure; it does not mean no network request occurred.

Track reconnects as distinct connections with their observed identity, cursor
and retained event sequence. Last-Event-ID can carry resume state; it is not
authentication by itself, and an opaque event identifier is not automatically
a secret. A leak claim needs the actual protected value and unauthorized
recipient, represented by redacted evidence rather than the credential itself.

Distinguish repeated delivery, repeated UI rendering and duplicated durable
business effect. Resume/redelivery can be intentional; compare actual consumer
deduplication and policy before declaring an invariant failure. A prefix cannot
establish the complete stream, end state or a server resource-exhaustion impact.
Do not open, reconnect or load-test a stream to resolve incomplete records.
