# Client and server effect evidence

Start with the exact claim: visible protected data, permitted navigation, a
server mutation or a browser-enforced isolation rule. Follow the relevant
observations from intent to effect without requiring every claim to cross the
same boundary. Retained DOM text visible to an unauthorized actor may itself
establish a client disclosure; it need not imply a fresh backend read or write.

A hidden/disabled button describes the UI. A success toast or changed local
value may precede the request, survive an error or reflect optimistic state.
For a server-write claim, correlate the actual request, accepted identity and
durable effect or an attributable server receipt. Echoed input, a redirect and
HTTP 200 alone do not prove the protected mutation committed. Do not repeat a
possibly committed action to settle uncertainty.

Distinguish network receipt from script-readable data and displayed content.
CORS constrains response sharing with a client origin; it is not a universal
server authorization or request-prevention mechanism. A proxy-visible response
and an actual browser dispatch/DOM observation answer different questions.
Retain the final URL/origin and actual recorded credential mode when relevant.

Keep caches, service workers, restored pages and client stores attributable.
An earlier response can explain stale local data without proving a new backend
disclosure. If the policy forbids displaying it to the current actor, the stale
display can still be the meaningful effect. A cleared DOM supplies scoped
counterevidence for display, not a proof that every client store was erased.

Treat a filtered HAR, omitted body, redaction, truncated stream and an empty
capture as different coverage states. Missing requests can reflect recording
limits; they do not prove no request occurred. Browser errors do not negate
already recorded effects. Cite exact context, policy, observation and control,
and report the unobserved part through the ordinary report.
