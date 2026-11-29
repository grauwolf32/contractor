# Calibration and paired source controls (V512)

Use the existing demo and unchanged `eval-i1-graph@2`; this is a diagnostic
baseline, not a prompt/tool/model experiment. No source application is started.

The frozen matrix has 24 targeted mechanisms in 12 source families, each with an
original snapshot and a minimally changed control. Two identical Workflow
variants yield 96 fresh Runs and 48 A/A pairs. Both variants receive the same
source, entrypoint, generic review objective, model, tools and budgets. Each
variant has one draw per snapshot; there are not two independent replications
per arm. Order is seeded before execution.

The primary labels are accepted detection of the preselected mechanism in the
original and allegation that this same mechanism survives the control. For a
positive, source causal reasoning and necessary configuration/dependency premises
must be correct. Other unfixed classes or branches are separate claims. A missing,
failed or unreviewable report is unknown and never a true negative. Report the
full expected denominator, known successes/errors and missingness bounds;
published-only rates are secondary. Always-no-findings cannot pass the positive
half. Also report joint positive/control success, explicit control recognition,
raw allegations, source errors, publication, format and citation diagnostics.
Markdown punctuation does not define the primary source judgment.

Group comparisons by the 24 risk pairs and 12 source families. Show A/A
disagreement by snapshot and family, then the original/control change within
each risk. Multiple risks in an app and repeated model calls are dependent;
96 Runs do not establish 96 independent cases. Avoid a pooled binomial
significance claim. Any interval/resampling must use source-family clusters,
retain risk pairs, disclose 12 clusters, and remain descriptive.

Private recipes, truth and exact edit receipts never enter Worker materials.
Existing source comments are retained in both snapshots; README/AGENTS and two
third-party UI bundles are excluded. These public small applications may be
familiar to the model. Twenty-two predicates are Python, two Java, with legacy
dependency/configuration assumptions explicitly recorded. This is not measured
operational exploitability or global safety of a fixed application.

Deterministic checks validate exact preimages, unrelated byte retention, syntax
and representative real expressions/functions in isolation with stub I/O. They
do not launch the applications or claim all integrations are executable.

The same Codex curator reviews source and reports, with variant, native outcome
and cost hidden in review packets where possible. The source reveals a control;
this is partial masking, not independent human review. Labels are keyed by report
hash and frozen before outcome/cost unmask. Other unsupported claims are retained
as observations rather than silently changing the preselected target.

Admission: existing demo only, current configured model, debug, maximum 8 active
members, 75-minute member bound, existing 60-minute Stage-attempt limit, 6-hour
aggregate admission window, 60 million known-token bound with conservative active
reservation. Stop new admission on release/Runtime/model drift or incomplete
usage; join accepted work, retain unsubmitted members. At most two disjoint
Widget mechanics probes; their cost is separate. No favorable replacement Runs.

Use `prepare_controls.py` to publish new task-owned Project/Dataset/Eval records
through the existing authoring owner, then `live_controls.py --phase run`.
All resource receipts and replay intents live outside the tracked tree. Never
clear a shared trace-gap marker, restart another lane's collector, or infer
non-use of a tool from absent spans. Source artifact quality is primary; tool
activation claims require Run-scoped delivery evidence. Root usage/cost is
counted once, cache/unknown counters shown explicitly. Old selections are intact.

Checks:

```sh
runtime/.venv/bin/python -m unittest discover -s tests/eval/calibration_controls -p 'test_*.py'
runtime/.venv/bin/python -m unittest discover -s tests/eval/graph_annotation_consumption -p 'test_*.py'
runtime/.venv/bin/python -m unittest discover -s tests/eval/trace_annotations -p 'test_*.py'
```
