# Grounded guidance control review

V500-026, 2026-11-29. Reviewed general methodology, not live quality evidence.
The new stride-grounded-v2 package is additive; stock stride, the original
grounded package and all frozen R8/R9 materials/labels remain exact.

| Distinction | Supported check | Correcting control |
| --- | --- | --- |
| Status versus authority | Changing a contact attribute must not switch the authenticated subject/tenant/roles or unlock another subject's protected operation. Observe those properties. | A 200 with a different subject is a violation candidate; a 401 followed by reauthentication as the original subject can be safe session invalidation. Status alone settles neither. |
| CSV syntax versus interpretation | Determine whether a controlled exported cell is evaluated as a formula by the actual importer and delivered to a relevant principal. | Quoting a formula cell does not itself neutralize it; literal-text handling in the actual importer can. A self-viewed string establishes no cross-principal impact, exfiltration or code execution. |
| Payload versus metadata | Check whether the particular metadata field is confidential for this actor. | A public catalog describing a restricted file may be intended; exposing a separately restricted field remains investigable even when file download is denied. |
| Request versus grant | Trace the transition and observation that actually changes authority, or a distinct unauthorized effect of storage. | A pending request awaiting an authorized decision is not a grant; automatic privilege change or unauthorized sensitive notification is a different, testable path. |
| Declared trust versus actor control | Carry the verified identity boundary through the selected operation. | A signed identity from a trusted gateway differs from a freely supplied header; a bypass or gateway-compromise hypothesis must establish the changed prerequisite. |

These pairs preserve useful positive controls and conditional hypotheses.
They are not private benchmark answers, exploit verification, a complete risk
inventory or a deterministic semantic validator. They use no R9 application
names or payloads. This author review is not an independent second rating.

The concrete opt-in caller is eval_hypothesis_generator@4, through
eval-hypothesis-harness@3, with the same tools and authority as its predecessor.
V500-027 composes the package into an ordinary Workflow preserving nonempty
allowed work. Its separately frozen demo study measures resulting model output;
packaging and disclosure checks alone cannot prove reasoning improvement.
