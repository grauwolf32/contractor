# Source checklist with exact documents

V537-001 compares the unchanged checking closure of `source-checklist@4` with
`source-checklist@5` → `audit-source-check@6`. The candidate reuses the existing
`audit_source_checker@5` document guidance while keeping the original authored
ModelPolicy, all Audit limits, batch size2 and three attempts. The study preserves
the original profile's configured model and freezes the effective policy for both
arms before dispatch. Live smoke confirms explicit audit_completion_worker@1
(GLM 5.3 Flash,4096). Global Qwen defaults select role revision2; replacement
requires the same canonical role revision, so this revision1 pin remains.
Global demo model settings remain unchanged.

V537-002 repeats the frozen comparison using the current Qwen4 route and the
user-approved 32768-token response ceiling. Its control is
`eval-source-checklist-control@2`; its candidate is `source-checklist@6` →
`audit-source-check@7`. Both resolve `source_checklist_qwen4_32k@1`, with
262144 context tokens, 16 model calls, 32 tool calls, 25000000 total tokens
and temperature 0.6. Source/checklist/document bytes, private expectations,
batch size, attempts, repetitions and concurrency remain identical. Keep the
original GLM/4096 study separate: this repeat measures document effects within
Qwen4/32768, and cannot separate model and output-budget effects across studies.

Native Eval supplies every case input to both arms. The eval-only
`eval-source-checklist-control@1` therefore declares the same optional document
slots but does not map them into any Worker. Its checking Workflow closure,
seed semantics and all other Program fields equal `source-checklist@4`. A
catalog test verifies this. Documents in control Audit storage are not model
inputs; inspect actual child Run inputs to prove the distinction.

Two known authored applications × three repetitions × two arms =12 Audit
members and72 fixed assertions. Each Audit has six fixed checks; with batch2
there are36 initial child Runs. Retain every original attempt, technical failure
and unsubmitted outcome. No successful-only denominator or replacement member.
Freeze concurrency4, alternating arm order and a finite18,000,000ms experiment
wall budget. Separate smoke and any diagnostic overhead from formal totals.

Both arms use identical source/checklist bytes per pair and each case supplies
one exact singleton OpenAPI document. A separate ordinary smoke Audit checks the
material-set path. Native Eval currently copies input bytes into an execution
Project without rewriting nested project references in a material-set document;
using such a set would test foreign-Project rejection instead of document quality. Source ZIPs contain only the existing application
and README from hypothesis_cycle_followup. Private expectations, this protocol,
review judgments and fixture tests are never uploaded as source or documents.
These are familiar authored probes, not a held-out or representative benchmark.

Before formal dispatch, complete deterministic checks, append immutable catalog
identities on the existing demo without replacing published bytes, and run a
small separate smoke. Confirm actual debug trace delivery, current model/budget
parity, exact Task→Run document bindings and successful document reads. Preserve
shared demo business data, models and other work. No standalone live stack.

For every assertion report accepted result, verdict, inspected sources, conditions,
limitations and associated Finding receipts. Agent adjudication assesses supported
defects, effective controls, document-dependent policy and unknown deployment
premises separately. A correct inconclusive source-only result is not a false
negative; extra grounded resolution is a separate document-benefit metric.
The payment-effect assertion permits a scoped source refutation; it does not
permit a production payment-system safety claim. Count duplicate root causes,
unsupported security claims and technical failures. Finding count alone is not
quality, and this assigned-check study does not measure discovery recall.

Review all72 expected assertions against source and the private reference,
recording the reason for disagreements. This is agent review, not authenticated
human-review@1: native human scores remain unscored and native verdicts remain
as reported. Report complete native Audit costs once, not plus child Run costs;
record missing coverage and unavailable prices explicitly. Compare model/tool
counters with received traces before interpreting an absent document-read event.

Update the source report and .local/docs/research/evals-map/data.json together, rebuild
and check the map, retaining exact identities, denominators, limitations and the
link to the earlier hypothesis-cycle material comparison.
