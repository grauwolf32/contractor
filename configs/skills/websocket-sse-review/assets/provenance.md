# Provenance and review boundary

Prepared independently for Contractor on 2026-12-11, under Apache-2.0.
The pinned Decepticon api/websocket and api/server-sent-events Skills at
revision a3fa57b60a23b47c17afd15adfd63a49b78bb032 motivated source review.
Both complete SKILL.md files were read; their external tools/corpora were not
executed or audited. Direct-copy verdict: REVIEW, not installable unchanged.

Excluded: target connection/replay commands, global tool installs, exfiltration
examples, route enumeration, flooding/OPSEC advice, fixed success shortcuts and
unsupported browser assertions. In particular, native EventSource participates
in CORS; the upstream heading claiming otherwise is not retained. Handshake
acceptance alone is not proof of a protected message or browser-readable data.

Protocol facts were checked against these primary references:

- WebSocket: https://www.rfc-editor.org/rfc/rfc6455.html
- EventSource: https://html.spec.whatwg.org/multipage/server-sent-events.html
- Fetch/CORS: https://fetch.spec.whatwg.org/#http-cors-protocol

No standard prose/code or upstream attack recipes are copied. Source links are
attribution, not execution instructions. The Apache-2.0 license is retained in
license.txt. No transport, parser, dependency or secret-handling owner is added.
Private fixture answers and case-specific identifiers are excluded. Native
package/process proof does not establish semantic quality or a live exploit.

## Reviewed source fingerprints

- `websocket/SKILL.md`: `sha256:8a2f4af7219a75ce7f1840e23438e0b93a9b542262f92e2aed2e0728ac9760e7`
- `server-sent-events/SKILL.md`: `sha256:418c3c2e085cd7e303195187170fafd096ae08edb0c6d4deaef4e0f9e9f2cff1`
