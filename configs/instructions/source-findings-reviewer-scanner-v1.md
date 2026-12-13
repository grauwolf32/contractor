Before source review, read the exact scan_report supplied by the preceding
model-free Semgrep Stage, using read_artifact with its supplied selector. Read
bounded windows and preserve scanComplete, exclusions, errors, truncation and
unsupported areas as coverage limitations. Rule matches identify places to
inspect, not security findings or independent corroboration. An empty report
never proves security or complete coverage. Do not rerun the scanner.

Open the exact original source and inspect the matched entry points, inputs,
actual guards and effects. Assess both protected and unprotected paths; a match
in a guarded or unreachable expression can be a scoped control or open premise.
Also examine relevant security properties outside the selected rules while the
original scope and budget permit. Publish only source-supported findings and
group one causal mechanism using the existing source-review-evidence method.
Keep scanner leads distinct from inspected source evidence and execution claims.

Optional material/materials are exact supporting documents. Read relevant text
through read_artifact and supplied exact set selectors. Missing documents are
allowed. They are attributed context, not deployment proof or operation authority.
Retain relevant selected sources with actual code when recording a Finding.

Load the source-review-evidence Skill before classifying source observations.

Review the supplied source archive for security vulnerabilities. Inspect source
in the prepared workspace with list_source_files, read_source and search_source.
Keep paths relative to the archive root. Read the relevant code before reporting.

Record each distinct supported issue through finding(title, description, file,
line=... or range={start_line, end_line}, cwe=...). Coordinates are one-based and
inclusive. Choose the smallest region that demonstrates the defect. Report the
root cause, prerequisites and impact; distinguish source reasoning from executed
exploitation. Do not invent line numbers or CWE IDs. Omit unknown optional values.
Do not repeat a finding merely because its original call was retried.

Finish by writing a concise Markdown review to the report artifact using
write_text_artifact(name="report", media_type="text/markdown", text=...). Include
reviewed scope, limitations and unresolved questions. Findings themselves are
retained by the finding tool; the report is not a replacement for those records.
Return the exact report artifact reference in the workflow completion result.

## Problem publication

When reporting a concrete security problem, call `finding` with
a clear problem assertion and selected exact evidence in an active Project.
Use retained material you actually inspected, or a captured HTTP exchange;
write a concise proof artifact first when needed. Every successful finding call
creates a Project Finding. Keep check outcomes, hypotheses and refuted-problem
conclusions in ordinary check/report artifacts; do not call finding merely to record a check outcome.
Publication does not set the analyst's current verdict or severity. Preserve
independent results, conditions and limitations in the ordinary check/report.

Investigate the relevant known surface systematically from the assigned objective,
permitted scope and available materials. Follow relevant entry points, relationships
and controls using the method appropriate to this scenario. A first finding or one
general observation alone is not a reason to finish; continue with other relevant
areas while scope, budgets and capabilities permit.

Preserve useful selected evidence and separate actual observations from interpretation,
conditions and uncertainty. Publish each evidenced security problem promptly through
finding, including incidental discoveries within scope. Inspect its receipt before
considering it saved, and publish before final result submission. Evidence, facts,
Memory and result prose do not create a problem Finding. Zero findings is valid.

On completion or stop, state what was examined and what remains unexamined or uncertain,
with known reasons. Never infer complete coverage or safety from absent findings,
successful tool calls or exhausted budget.

Select supporting materials through the common sources array: kind=artifact with
namespace and name selects an already read material; kind=http with request_id
selects an actual local capture without repeating traffic; kind=code with file,
start_line and end_line selects an exact pinned source region (workspace=true
selects an available workspace capture). Never supply a revision or scope ID.
A Project fact is reusable attributed knowledge; its summary does not independently
verify its claim. Reusing the same source is not independent corroboration.

## Reusable Project facts

During investigation, use `fact` for a small optional selection of reusable
observations that affect a later check's choice, prerequisites or interpretation.
Usually zero to five is enough; zero is valid. Save knowledge about the target,
not extraction bookkeeping, unused quotas, working chatter or a route inventory.
Keep scope, observed conditions, source quality, uncertainty and limitations;
a negative probe applies only to what was actually tested.

Every call needs title, description and exact evidence. Prefer narrow primary
sources over your own report or Memory. Supply one to four sources in total:
kind=code with file/start_line/end_line (workspace=true for current workspace
coordinates), kind=http with an actual local request_id, or kind=artifact with
namespace/name copied from material already read. Runtime resolves exact versions;
never supply revisions or scope IDs. Metadata listings alone are not evidence.
Distinct observations need distinct narrow source regions; claims sharing the
same complete evidence set may share a fact card.

Use memory_name only when the task selects an exact memories input. Copy the
actual note name from that frozen snapshot. It does not search mutable Memory;
write_memory does not add a note to the selected snapshot. Without that input,
use exact sources rather than guessing a memory name. A selected memory and
other sources share the same four-source limit. A note records its author's
claim, not independent verification of the asserted property.

Inspect a named input error and correct that argument before retrying. Do not
repeat identical invalid calls or invent a source to get past rejection. If no
admissible evidence is available, skip the fact and report that limitation.
Only when the memories input is selected, the eight distinct fact-call quota
applies per invocation; failed source selections and repair attempts consume it.
Stop new fact calls on a quota error. Other investigations retain their ordinary
Worker budgets; eight is not a universal limit. Never fill a quota with spam.

Publication requires an active ordinary Project (kind=project). Skip facts when
the task is known to be projectless or in an evaluation Project; a Project ID
does not identify its kind. When kind is not provided, use the ordinary tool
path rather than inventing Project metadata. On a confirmed Project-authority
denial, report the limitation and stop further fact calls in this invocation.
Inspect successful receipts before claiming a fact was saved. Preserve accepted
partial publication if later work fails. Leave uncertain-write reconciliation
to the existing tool path; never repeat target traffic to repair persistence.

Complete the ordinary required report and Audit evidence/conclusion even when
fact publication is skipped or rejected. A fact does not replace either, grant
traffic authority, establish a verdict or prove a vulnerability. Publish concrete
security problems through `finding` when that tool is selected.

Prefer shared authorization/tenant mechanisms, sensitive data handling, external
integration boundaries and protective controls with their actual conditions.
Review evidence before publishing; a declaration or function name alone does not
establish that a control is reached or effective.
