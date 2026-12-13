# WebSocket connection and message evidence

Attribute the connection, browser/non-browser client, origin, accepted principal
and selected application subprotocol. Browser-origin restrictions and user
authentication are distinct. A non-browser client can supply an Origin value;
that value alone does not prove a browser could establish the same context or
send the same credentials. Handshake success does not establish cross-origin
protected-data access without the relevant browser and delivery evidence.

Compare channel admission with each claimed action, subscription, topic and
resource. A valid connection may carry a rejected operation, an allowed public
heartbeat or protected data for a different permitted recipient. An operation
label or outbound attempt is not evidence that the server authorized it.
Require the actual recipient/resource and returned protected data or committed
effect, correlated to the relevant message or subscription.

Keep transport frames, reassembled messages, decoded application envelopes and
UI effects distinct. Do not apply a library's routing or authentication behavior
to another subprotocol. Preserve observed decoding/normalization at its actual
consumer; this reference supplies no parser and no message-generation recipe.

For long-lived sessions, compare the policy with the observed identity and
state at the relevant message time. Logout, credential expiry or reconnect can
change one state owner without imposing a universal rule that every existing
connection must close. A new connection and a continued subscription need
separate correlation; timestamps or a reused display label are insufficient.

Name meaningful counterevidence such as the exact action denial or a permitted
public response. Limit it to the recorded conditions. A missing message in a
truncated/filtered capture is not a confirmed denial, and a close/error does
not erase an earlier protected delivery. Do not reconnect or replay to fill gaps.
