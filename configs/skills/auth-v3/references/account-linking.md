# Account linking and identity lifecycle evidence

Start with the intended relationship: which local account, external identity,
tenant and actor are involved, and who is allowed to create or change the link.
Distinguish first-time sign-in, explicit linking, reauthentication, unlinking,
recovery and account switching. The same HTTP callback can serve different
purposes; infer none of them solely from its route or a success page.

Attribute external identity to its issuer and subject in the selected client
context. Email, display name or a verified-email assertion is not a universal
cross-provider identity key. Pairwise subjects can also differ across client
contexts; different labels do not by themselves prove different humans or a
bad mapping. Determine the application's intended account-resolution policy.

Review the recorded initiating local session, any approval/reauthentication
requirement, the verified external identity and the final stored association.
Automatic email-based linking may be a deliberate product rule; establish why
the supplied policy and actor ownership make this specific transition improper.
Conversely, an upstream verified-email flag does not independently establish a
requester's authority over a different local account.

Distinguish a proposed match, displayed account, callback response and committed
link. An account-takeover claim requires the actual unauthorized identity/access
effect, not a matching string or a hypothetical later login. Use only retained
audit/state/identity records; do not create an account, send a login, change a
link or consume a one-time credential to resolve an uncertain receipt.

For lifecycle claims, name the enforcing component and intended semantics.
Logout, grant revocation, local session invalidation and refresh rotation are
different state changes. A record describing a past authentication is not a
universal revocation oracle. Keep expiry, audience, session rotation and
already-consumed values attributable; preserve retained failures and rollback.

Report the exact allowed/observed relationship, controls and missing facts.
Missing stored-state or resulting-session evidence remains a gap. A rejected
comparison supplies scoped counterevidence, not proof that every provider,
tenant or recovery route is safe. Keep all raw credentials out of the report.
