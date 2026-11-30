# Source calibration and paired negative controls

Measured on the existing demo on 2026-11-29; report completed 2026-11-30.
Task: [V525-002](../../tasks/done/v525-002-calibration-negative-control-evals.yml) (historical calibration ID V512-001).
[HTML report](/Users/ruslan/Documents/ChatGPT/AppSec/reports/contractor-calibration-controls-2026-11-29/index.html).

All 96 fresh formal Runs finished and released with admission maximum/peak 8,
debug enabled and the configured GLM5.3Flash model unchanged. There were 92
successful Runs and 4 failed Runs; no favorable replacement calls. This lane
changed experimental source copies, not production code, prompts, Skills or tools.
The frozen existing Workflow was `eval-i1-graph@2` on demo 676a42db2bc4.

## What the study establishes

The [protocol](../../tests/eval/calibration_controls/README.md) fixes 24 source
mechanisms across 12 families. Each has an original and a minimally corrected
snapshot; two identical Workflow labels yield 96 executions. There are 48 snapshot
assignments but 36 distinct ZIP contents. Two calls over the same snapshot do not
create independent repositories. This is source calibration and A/A repeatability,
not another graph ablation or a comparison of changed product configurations.

- Targeted detection: 46/48 positive outcomes;the other 2 have no accepted report.
- Target-specific false allegations after correction: 1/48 full outcomes, or 1/46
  reviewable controls;2 control outcomes are unknown. Bounds are 1–3/48, not zero.
- Explicit recognition of the new control: 43/46 reviewable fixed outcomes.
- Joint original+control success: 43/48 variant-matched mechanism pairs.
- A/A: 44/48 snapshot pairs reviewable, 1 target/quality disagreement.
- Nineteen selectively flagged secondary claims show causal, scope or framework
  mistakes. Their review was not exhaustive;these counts are not global precision.

The sole target false positive, c14, acknowledged an owner-bound Book query then
claimed a global title constraint defeats that same owner predicate without a
causal path. Its identical fixed-snapshot repeat rejected this allegation and
identified a separate hardcoded-JWT issue. Residual risks must be distinguished
from the mechanism actually corrected. Similarly, removing template-source
interpretation can leave XSS;that does not make a correct residual-XSS finding a
false positive for the removed SSTI mechanism.

All 96 content-hash source reviews were frozen before arm, cost and final native
outcome unmasking. The curator and source reviewer are the same Codex agent;
packets omit A/A labels, cost and execution status, but source reveals a control.
This is partial masking, not independent human review or exploit verification.
Public familiar small apps, 22 Python / 2 Java mechanisms, dependency/configuration
premises and 12 family clusters limit generalization. No application was started.
The primary label differs from the earlier strict I1/M1 end-to-end metric.

## Technical and tool evidence

Three failures are `worker_output_limit_exceeded`;one is
`worker_result_subtask_mismatch`. The latter successfully invoked text-only
`write_report` and wrote a draft artifact before its final Run output was
rejected. The draft is retained separately for diagnosis;its primary outcome
remains unknown. A successful artifact write alone does not prove accepted
publication, and fewer tool arguments cannot fix every finalization failure.

Trace data is observed for all 96 Runs with no collector-gap marker;complete SDK
capture is not claimed. There are 1825 Worker tool spans, 36 non-OK. All36failed
inputs are present. All19 CodeAnalysisError calls in 12 Runs passed a symbol ID not
present among earlier returned IDs in the retained same-Run tool sequence;
15 have invalid ID/digest shape. Four digest-shaped values also differ from prior
returned IDs. In the successful-call control, all 104 calls of these same three
tools pass an ID exactly present in earlier same-Run outputs. The [audit](evidence/calibration-negative-controls/symbol-id-audit.json)
retains lengths/hashes, not full opaque IDs. This supports testing safer transfer
of graph IDs;it is not proof that graph construction failed. Root counts are
2017 tool calls / 40 failures;the scope difference is exactly 2 calls per Run plus 1
failure per failed Run. Do not sum scopes or call this 192 lost spans.

Post-hoc deterministic checks used the exact frozen dependency versions without
model, application or database calls:

- SQLAlchemy 2.0.43 equality under Python `and` retains the session-ID predicate,
  not only expiry. The consuming helper separately rejects expired sessions;
  this expression does not establish an auth/expiry bypass on the shown path.
- Starlette 0.47.2 emits SameSite=lax with an omitted `samesite` argument.
- Literal `"read/" + absolute_path` retains the relative prefix, unlike a path
  join. The original `../` traversal remains a separate valid mechanism.

These checks refine secondary reasoning;the frozen primary rubric and labels
were not changed. Evidence and exact limitations accompany each proof JSON.

## Accounting and immutable native history

Formal reported model spend is USD 1.5744917037, complete for 96 Runs. Root usage:
input 16133099 / output 2464856 / total 18597955 tokens, 1034 model calls,
2017 tool calls, 40 tool failures, all complete. Cached input is unavailable for 96 outcomes;known
subtotal 0 is not known zero usage. Two disjoint mechanics probes cost
USD 0.006791912 and are excluded. Codex preparation/review cost is unmeasured,
so these are not a complete price for the external campaign.

The native conclusion is `inconclusive`. All 96 Results are selected; 92 have
selected native assessments. Four unavailable Results have no assessment and
remain native unscored. The frozen @1 publisher incorrectly projected private
`unavailable` to public check status;the correct Server contract rejected 422.
Rejected intents are retained. Publishing the 92 unchanged valid assessments and
selecting the 4 Results without an assessment preserved every pin, review and
outcome. [V525-003](../../tasks/done/v525-003-calibration-assessment-status.yml) (historical calibration ID V512-002)
repairs future serialization under targeted-source-control@2, without rewriting
this campaign or spending new model calls. Contract regression failed on the old
publisher and all 15 harness tests pass after the fix. The new implementation
digest is 81b060ed7876d6706bd3c60ad083ee227e879ac473b0d5839019fd94741b9916;
it has not been published to the demo. A read-only post-check confirms all 96
member rows and the original setup remain exact. See the
[forward-fix receipt](evidence/calibration-negative-controls/publisher-forward-fix.json).

The formal source implementation is pinned by commit 1513c240f and evaluator
`targeted-source-control@1`, implementation SHA256
`a2f7bd200874d165a416ecb89a9a2f019fbd79869812fec0be4fed787238f3d7`.
Actual source bytes for all 96 admitted Runs were re-read and matched frozen ZIPs.
All11 prior experiment member-row hashes remain unchanged. Initial preparation
on 643074ef was cancelled before dispatch: 96 unsubmitted / zero model calls,
retained separately rather than counted as executed.

## Shared demo operations

After all 96 Runs were terminal/deletable and source-reverified, cloudru1 remained
process-fenced with no allocations. The V507 coordinator saved 11 heartbeat
TimeoutError observations and performed one ordinary idle Runtime restart.
This lane did not change services or queue. Independent later snapshot observed
4 idle owners, 16 available slots, 0 allocations. The old instance
runtime-5d66fded-597d-4573-87c9-31949fa62311 was replaced by
runtime-a47704cd-e447-4475-91ed-4306ef32dbff;other 3 incarnations were preserved.
Historical Eval pins retain the old instance. Exact fence cause is unproved;
these observations do not establish an inference outage. A possible idle lease
recovery gap requires a separate task and deterministic reproduction.

Global Scheduler maxConcurrentRuns independently changed from 8/revision 4 to 12/
revision 5 at 20:36:05 UTC;own admission maximum and peak stayed 8. This lane neither
changed nor rolled it back. Shared load/capacity drift precludes causal latency
claims. The bounded journal, recovery record and observed post-check are in
[evidence](evidence/calibration-negative-controls/operational-summary.json).

## Consequences for the next controlled comparison

Prioritize accepted final output, graph-ID transfer, and a consistency/scope check
before promoting hypotheses. Check actual helper guards and effective library
defaults before alleging missing protection. Then test changes on the same full
denominator plus additional less familiar/larger and multilingual sources with
independent adjudication. These are proposals supported by observed failure
modes;this unchanged A/A study measures no intervention benefit or default
promotion.

The HTML contains all 92 accepted reports, 48 source assignments, minimal patches,
review reasons, all 96 outcomes, usage coverage and separate unaccepted draft.
Replay/evidence stays in `docs/research/evidence/calibration-negative-controls`;
large raw trace payloads stay in the private campaign directory. Local research
branch only: no main merge, deployment by this lane or origin push.


## Local-main integration — 30 November 2026

User requested merging completed calibration and recorded regressions without
starting another Eval or pushing origin. The regression corpus was already merged
through424039462. Calibration merges throughb6ac9ba37, preserving all317historical
evidence files byte-for-byte; all old native outcomes and assessments remain exact.
The active task IDs are V525-002/003 because main already used V512-001 for
workspace grep; historical evidence retains its original calibration IDs.

Current shared graph campaign, quality and debug gates stay strict. New calibration
preparation requires an explicit campaign, its distinct source-calibration-live/v1
manifest, exact current quality/implementation hashes and48materialized native
pairs. The shared protocol module is included in the calibration source closure.
Historical manifests remain read-only; the previous unpublished@2digest describes
its dated source, and no new registration or model call occurs during integration.

Full affected offline suites pass163tests, and linked Runtime regressions pass53.
Ruff, catalog validation and full lint pass; the initial UI-dependency symlink
rejection and task-owned frozen offline installation are retained in the evidence.
Server/Runtime/UI/config source is unchanged. This is not a full release gate or
a new database/live-model verification. V522-002 and V524-002/003/004 remain pending.

[Integration verification](../../tasks/evidence/v525-001-calibration-regression-main-integration-20261130.json).
