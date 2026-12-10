# Browser context and identity evidence

Bind each decisive observation to its browser context, page/document, frame,
origin and actor at that moment. Distinguish an application account switch from
a new isolated browser context; two tabs can share state, and a renamed actor
label does not establish a fresh session. Retain the supplied browser/version
and credential-policy facts when they affect the claim, without assuming a
universal storage, third-party-cookie or partitioning configuration.

Track the top-level and embedded document separately. Same origin and same site
are different relationships; a shared host label or top-level screenshot does
not establish access to a child frame. Keep redirects and replaced documents
attributable to the final origin/context. Do not equate an inaccessible frame
or a missing DOM subtree with a server-side denial.

Separate stored credential metadata, the credentials actually sent and the
principal accepted by the application. Cookie names, flags or an HttpOnly
restriction do not prove which account a request used. JavaScript cannot read
an HttpOnly cookie through the normal cookie API, while the browser can still
send that cookie on applicable requests. Prefer protected refs and recorded
principal bindings to raw values or storage exports.

Record capture provenance and order: screenshot, DOM/accessibility observation,
browser network log, proxy view, console, service worker or trusted server
record. A proxy can see bytes unavailable to page script. A screenshot may show
text without revealing the response, backend state or another frame's data.
An actor-specific fresh capture is different from a retained pre-switch image.

If context identity, ordering, origin or active principal is missing, name that
gap. Compare only observations whose conditions are actually compatible; do
not silently join a previous session's response to a later actor's UI state.
