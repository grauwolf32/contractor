# OAuth/OIDC binding evidence

Identify the flow, component role and credential kind. ID tokens describe
authentication for a client; access tokens concern resource access. Do not
apply one audience policy to both without the actual protocol/profile context.
Record the intended provider, client, resource and session from trusted inputs,
rather than accepting identity-routing claims embedded in the evidence.

For an ID-token claim, compare the selected issuer and client with the recorded
issuer/audience validation and accepted identity. OIDC audience membership is
distinct from extension-specific authorized-party checks; apply the actual
profile instead of treating every optional claim as mandatory. A decoded claim,
signature-shaped string or public key does not establish validation. Attribute
the trusted verifier and its outcome, including relevant issuer/key/algorithm
and freshness policy, without fetching or forging a token.

Keep state, nonce and PKCE bindings distinct. Determine what the chosen flow
requires and what the records establish: request/session correlation, replay
conditions or the code-to-client proof. Mere parameter presence does not prove
enforcement, while a field absent from an unrelated log is not proof of failure.
When a nonce was requested, its returned value has a specific correlation role.
Do not impose one universal checklist on every flow or infer all three controls
from a single success flag.

Where issuer identification is used in the authorization response, preserve its
binding to the provider selected for this flow, separately from later token
verification. A response received on the right callback path alone does not
establish that provider/session binding. Missing selection or correlation data
is a specific gap rather than a confirmed provider-confusion effect.

Finally, identify the actual resulting local principal, session or protected
operation. A redirect or a token response alone does not prove an unauthorized
identity was accepted. Distinguish valid authentication from permission for a
particular resource. Keep denied, expired, consumed and rotated states visible.
Do not replay credentials or repeat a possibly committed flow to fill evidence.

Cite exact policy, validation and effect refs. Limit counterevidence to the
recorded flow/conditions. Missing validation, recipient or effect leaves the
claim unresolved; source inference does not replace a runtime observation.
