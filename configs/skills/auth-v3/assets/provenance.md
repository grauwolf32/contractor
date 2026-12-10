# Provenance and review boundary

Prepared for Contractor on 2026-12-10 as an immutable evidence-review successor
to auth-v2 at 6ca89adc675b8fbbb3f610c188e5df4499d23096. The predecessor package
and active callers remain unchanged. The two session references are copied
exactly; the core routes passive interpretation and two new federation references.
The inherited Apache-2.0 license is retained in license.txt.

New guidance is independently written from the native evidence/authority contract
and these primary references, consulted 2026-12-10:

- OpenID Connect Core 1.0, errata set 2: https://openid.net/specs/openid-connect-core-1_0.html
- OAuth Security BCP: https://www.rfc-editor.org/rfc/rfc9700.html
- PKCE: https://www.rfc-editor.org/rfc/rfc7636.html
- Authorization server issuer identification: https://www.rfc-editor.org/rfc/rfc9207.html

No standard prose, code component, upstream exploitation playbook, payload,
dependency or token-forging recipe is copied. Links are factual attribution,
not instructions to fetch or execute external content. This package supplies
no protocol client, credential store or target authority. Synthetic case names,
expected answers and private rubrics are not part of this package.
Package/disclosure checks do not establish live deployment or model quality.

## Preserved predecessor fingerprints

```text
79c845b6395194698124fefe1167293820de67814faedd12f3e4ac1162e62ecb  configs/skills/auth-v2/SKILL.md
42e8dff55a3acc2275f08560e6091f974393a600f4e55e7170dbd6104bde54a0  configs/skills/auth-v2/references/session-preconditions.md
282b7643a48aec8616e79943d5919d6fd83bdbe12233f3751a6fd3a757398047  configs/skills/auth-v2/references/session-state-timeline.md
```
