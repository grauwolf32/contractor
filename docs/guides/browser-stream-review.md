# Review retained browser and stream evidence

`findings-review@6` selects `findings_analyst@5`, adding two separate native
Skills to the passive collection/material reviewer. Existing tools, models,
budgets, collection inventory, report and transitions remain those of `@5`.
Earlier identities and Skill packages remain exact.

| Skill | Comparison | On-demand references |
| --- | --- | --- |
| `browser-evidence-review` | Browser actor/context, document/frame, origin and actual client/server effect | `browser-context.md`, `effects-and-captures.md` |
| `websocket-sse-review` | Connection admission, message authorization, event delivery and reconnect identity | `websocket-messages.md`, `sse-delivery.md` |

Both can apply to one recorded browser-stream claim, but neither adds a browser
driver, network client or transport. The caller interprets selected retained
records and publishes the ordinary Markdown report. It does not navigate,
click, send a message, reconnect/replay or change Finding state.

## Inputs and result

Use the ordinary Project Run API with the immutable `findings` collection and
exact Artifact revisions. Optional `material` accepts a text/JSON document;
`materials` accepts the ordinary exact material set. Source is optional.

Select PNG/JPEG screenshots through `materials` when needed. The existing
[Artifact image reader](../spec/artifacts/artifact-store.md) delivers images
only when the configured route confirms `supportsImages`; an unavailable image
is a coverage gap, not an inspected screenshot. This change adds no image
reader capability, and the synthetic process proof below uses text/JSON only.

```json
{
  "workflow": "findings-review@6",
  "artifacts": {
    "findings": {"namespace": "selected", "name": "collection", "revision": "<exact-revision>"},
    "material": {"namespace": "observations", "name": "browser-stream", "revision": "<exact-revision>"}
  }
}
```

For browser evidence, retain the context, active principal, document/frame,
origin and ordering of the actual captures. Distinguish a live DOM observation
from an old screenshot, proxy-visible response, optimistic UI state or filtered
network log. A current private display can establish a client disclosure without
a new server write; a toast alone does not establish a committed server action.

For streams, retain client API, connection/subscription, principal and actual
message/event recipient. WebSocket connection admission is separate from the
claimed action's authorization. Native EventSource uses CORS request semantics;
proxy receipt of bytes and browser dispatch are different observations.
These distinctions are checked against [RFC 6455](https://www.rfc-editor.org/rfc/rfc6455.html)
and the [EventSource standard](https://html.spec.whatwg.org/multipage/server-sent-events.html).
Reconnect/cursor records need their own attribution, without assuming that
every stream has the same revocation, completion or deduplication policy.

Keep raw credentials, session storage and secret-bearing URLs/cursors in their
existing protected owner. Select redacted summaries and exact refs. Missing
capture coverage stays explicit; the reviewer does not contact the target to
fill it. The report preserves original receipts, policy, supported observations,
scoped counterevidence and unresolved facts. It changes no severity, verification
or Hypothesis and introduces no result package.

## Verification limits

Nine synthetic records under `tests/eval/browser_stream_review/testdata/public`
cover browser display, WebSocket topic delivery and SSE script-readable events,
each with supported, protected and incomplete evidence. Separate `private`
expectations and the evaluator-only manifest never enter Runtime inputs.
These are retained evidence documents, not real browser sessions, live captures
or vulnerable targets. No Playground changes are included.

Native tests check exact packages, caller contracts and fixture pins. The real
Server/Runtime process proof loads both cores and all four references, reads
all nine public records and publishes reports without changing the original
Finding. Its scripted Gateway checks disclosure and Artifact plumbing, not
semantic model quality. No live-model Eval, benchmark score, browser/protocol
capture capability or deployment is claimed.
