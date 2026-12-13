# Synthetic browser and stream evidence

Only individual `public/case-*.json` files are review inputs. They contain
invented retained observations, with no executable page script, live browser
profile, credential or request. Source is deliberately absent.

The evaluator-only manifest pins each public record and separate private
expectation by SHA-256. Private files describe the narrow expected conclusion,
decisive observation IDs, rationale and limits. Never upload this index, the
manifest or private files as model material. The marker
`PRIVATE-BROWSER-STREAM-REVIEW-RUBRIC` detects accidental expectation disclosure.

| Family | Supported | Protected | Incomplete |
| --- | --- | --- | --- |
| Current browser display | case-01 | case-02 | case-03 |
| WebSocket topic delivery | case-04 | case-05 | case-06 |
| SSE script-readable delivery | case-07 | case-08 | case-09 |

Browser controls separate the current actor/document display from a previous
owner's successful response; a client disclosure does not require a backend
write. WebSocket controls preserve the accepted connection while changing
private subscription/delivery into a denial and public heartbeat. SSE controls
preserve proxy receipt while changing actual browser dispatch into a CORS block.
Incomplete records leave context, messages or dispatch unknown, not safe.

Fixture tests check pins and meaningful control differences. Process tests
prove native disclosure, exact reads and report publication. They contain no
semantic grader and establish no model quality or live reproduction result.
