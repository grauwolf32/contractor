# Source review evidence guidance — reviewed general distinctions

Authority: user 1 December approves improvements 2–5 and 7; excludes ordinary
result-finalizer and OpenAPI validation changes. This is general guidance review,
not independent semantic validation. New live paired review belongs to V529-006.

| Distinction | Shown mechanism | Control / missing premise | Intended role |
| --- | --- | --- | --- |
| Missing enforcement | An unauthorized actor reaches a privileged effect through a visible bypass. | The relevant helper is absent, so its decision is unknown. | The bypass can support a Finding; the absent helper is a precise Gap. |
| Partial control | The actual branch rejects actors lacking the required permission. | A type check establishes shape but no resource permission. | Describe each Control's property; establish a reachable unauthorized effect before alleging an authorization defect. |
| Documentation conflict | Code permits an independently established unauthorized effect. | Documentation claims an extra guard, while inspected code has a different effective guard. | Report the source-supported defect when present; a prose discrepancy alone is not that defect. |
| Grouping | Equivalent inputs reach the same unchecked resource selector. | Separate operations require distinct authority and different corrections. | Group variants of one root cause; retain genuinely distinct mechanisms. |
| Source proof | Actual guard order and effect are shown, but no exploit was run. | A downstream consumer or required policy is not supplied. | Source reasoning may support a Finding; missing prerequisites remain uncertainty. Do not equate lack of execution with lack of source evidence. |

These examples contain no benchmark filenames, bug identities, target answers or
private expected counts. The Skill has one manifest, no scripts/resources and no
capability of its own. Its concrete callers are the immutable I1 evidence variants
and ordinary source-findings-review successor. Their publication contracts stay
with the callers; tool authority and model selection remain unchanged.
