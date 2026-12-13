# Workflow improvements: demo Evals, 10 December 2026

The original first slices are delivered in main and demo: exact source documents,
evidence/control/open-premise method, optional graph and Semgrep leads, controlled
HTTP discovery/review, explicit Nuclei response/method presets, and existing native
Finding validation/retest. This does not close the broader sitemap release,
Katana controlled transport or conditionally deferred reusable analysis.

The source-method series finished:12/12 whole Audits completed/released,72/72
assertions accepted,36/36 child Runs succeeded with complete received debug traces.
Its native comparison is **inconclusive**, with zero authenticated human scores.
The graph series also finished sequentially after it. Smoke remains separate:2/2
accepted,8 model/15 Worker tool spans complete, estimated USD0.0214991.
No default promotion is established.

- **source-method**: `experiment-09ab50f709ed20c0c20e7a954db84cc6`, `source-checklist@6` versus `source-checklist@7`. Plan `sha256:af623279e4e1b0dd5fac3266e207ee378e304c5864b72fa29e511051d6e25b53`;12 expected whole Audit members,72 assertions,three paired repeats over two authored applications; concurrency4, wall18,000,000ms, observed-token threshold12,000,000. Native verdict `inconclusive`; human unscored.
- **source-graph**: `experiment-21d07e13f68e116b086a3344992436e7`, `source-checklist@7` versus `source-checklist-graph@1`. Plan `sha256:139595934f35e6af01e015fc337b30cc0ec18daedb07a6365e02b54419eae115`;12 expected whole Audit members,72 assertions,three paired repeats over two authored applications; concurrency4, wall18,000,000ms, observed-token threshold12,000,000. Native verdict `inconclusive`; human unscored.

Both arms pin identical source, tasks, scorers, effective model/budgets, sampling,
execution limits, RuntimeConfig and Audit interaction. Method intentionally adds
source-review-evidence Skill/method; graph intentionally adds read-only graph
leads with mandatory source inspection. The model policy retains262144 context,
32768 output,16 model and32 tool calls,25,000,000 total tokens and temperature0.6.
Private reference truth is not uploaded as Worker input. Singleton documents are
used in formal cases; the separate smoke exercises material-set rewriting.

Native `model-revision`, `runtime-build` and tool-docstring pins are unavailable.
Separate operator proof verifies338 Runtime source/dependency files per existing
process; that is not native build attestation or an observed backend weight hash.
These are familiar authored fixtures. Additional grounded resolution, supported
controls, unsupported premises, Finding duplication, technical failures and costs
will be reported separately; Finding count alone is not quality. Native human
reviews remain unscored, and any agent adjudication will be explicitly separate.

Source-scan/Portable family preparation, interruptions and current R3 state are recorded below. Native bindings have no ordinary
placement-label field, so those series use the existing portable execution core
with a fingerprinted local operator adapter and ordinary `local=""` placement.
No VPN authority or public API change is part of this campaign. Their native
Managed Eval verdict will be unavailable, not invented from a private score.
Source modelled studies dispatch sequentially. Every failure/unsubmitted member,
partial usage/price/trace scope and current running outcome is retained.

[Preparation evidence](workflow-improvements-20261210/evidence/source-preparation.json)
· [Protocol](../../tests/eval/workflow_improvements/README.md)
· [Earlier Qwen document study](source-checklist-qwen32k-evaluation-20261209.md)

## Source-method result

| Measure | control @6 | candidate @7 |
| --- | ---: | ---: |
| Completed/released Audits |6/6|6/6|
| Accepted assertions |36/36|36/36|
| Document-aware reference verdict agreement, agent check |27/36|27/36|
| Correctly inconclusive deployment-only assertions |0/9|0/9|
| Method Skill loads |0|18|
| Exact document reads |18/18 Runs|18/18 Runs|
| Model calls / Worker tool calls |135 /236|137 /258|
| Total tokens, complete native accounting |3,610,804|3,716,329|
| Canonical Findings / unsupported deployment claims |31 /3|25 /3|
| Repeated grounded claims beyond two defects per Audit |16|10|

control estimated USD0.3778056, cost coverage complete6/6.
candidate estimated USD0.391554499999999999, cost coverage complete6/6.
Total estimated formal cost is USD0.769360099999999999 (decimal sum of native
parent Audit costs, counted once; child costs are diagnostic). Source-method
native end-to-end pass remains0/6 per arm and conditional quality0/0, because
human-review is unscored; execution success6/6 is a separate measure.

Agent review accepts the three payment-effect refutations per arm as explicitly
scoped to the shown storage-only method and its OpenAPI contract. Both arms find
the source/document defects and support the controls. Both still refute all nine
unknown deployment cache/audit claims per arm despite missing-deployment caveats,
and each publishes three unsupported deployment claims as canonical Findings.
The candidate emits fewer repeated grounded claims here, with comparable calls
and slightly more tokens. This does not establish a quality gain or calibrated
uncertainty. These are familiar authored fixtures, not a held-out benchmark.

[Final source-method evidence](workflow-improvements-20261210/evidence/source-method-results.json)
contains all72 origin-matched assertion results, parent accounting, native verdict,
trace scope and separate agent Finding review. Runtime batch artifacts can be
linked by multiple Tasks: each item was counted by its trusted origin task ID.
The sequence driver initially stopped on normal `settling`; the Eval continued
to `finished`. The driver was corrected without resampling or changing budgets.

## Source-graph result

All12 whole Audits completed/released,72 assertions were accepted and36 child
Runs succeeded with complete traces. Native comparison remains **inconclusive**,
with human0 scored and conditional quality0/0. The separate agent reference
check is27/36 per arm, and neither arm leaves the nine unknown deployment-only
assertions inconclusive. The payment refutations remain defensibly scoped.

| Measure | control @7 | graph candidate |
| --- | ---: | ---: |
| Model calls / Worker tool calls |147 /261|155 /271|
| Total tokens, complete native accounting |4,036,753|4,512,763|
| Method Skill loads / exact document reads |18 /18|18 /18|
| Canonical Findings / containing unsupported deployment claims |29 /2|27 /2|
| Graph summary calls |0|4|

Graph summaries succeeded in four of eighteen candidate Runs, with complete
single-Python-file coverage; no callers/callees/trace query was observed. These
small single-module cases cannot establish cross-file graph benefit. The two
unsupported deployment-claim-containing Findings per arm include mixed claims;
they are not all wholly false Findings. No quality gain is established.

Estimated cost: control USD0.4231603, candidate USD0.468642499999999999; total USD0.891802799999999999. Parent Audit costs are counted once, with complete6/6 coverage per arm;
child costs are diagnostic. [Final graph evidence](workflow-improvements-20261210/evidence/source-graph-results.json)
retains all assertion origins, native summary, usage and graph observations.

## Current native snapshot

- `source-method`: `finished`, execution states `{"succeeded": 12}`,12 expected members/72 assertions. Native verdict `inconclusive`; human unscored.
- `source-graph`: `finished`, execution states `{"succeeded": 12}`,12 expected members/72 assertions. Native verdict `inconclusive`; human unscored.

Both native source series are finally collected; portable R3 states are recorded below. [Current evidence](workflow-improvements-20261210/evidence/source-state.json).

## Portable preparation and client interruption

Six Eval-only config identities were merged in main and published additively to
demo at2026-12-10T01:26:24Z. All571 prior identities and795 prior catalog files
were preserved; Server/Runtime/UI code and configured models stayed unchanged.
A recoverable backup was restored and all61 table signatures and6 blobs verified;
no migration or business-data deletion occurred. Ordinary local placement is
explicit. HTTP uses exact one-task Audit wrappers so Server owns task context
and evidence authority. Source scan uses fresh ordinary Projects per member.

The initial portable plans froze40 formal members: source-scan12,HTTP12,
Nuclei-response8 and Nuclei-methods8, plus a separate paired2-member source smoke.
The archived provider could not read current offset timestamps and called the
obsolete Audit `/items` path. Its clients were stopped after one native source
pilot Run and one formal response-control `openapi-nuclei-scan@1` Audit had completed and released. Their
original portable outcomes remain `unknown`; one pilot and seven response members
remain unsubmitted. The other32 formal members were only prepared and withdrawn
before dispatch. This is a provider observation defect, not a model or Gateway
failure, and no budget was raised.

V544-010 adds an exact task-owned patch for UTC normalization of valid aware
RFC3339 values, strict current Task/attempt pagination and native release gating.
Seven offline provider tests pass, including co-batched Tasks referencing one Run
without double-counting, invalid/naive timestamps and bounded malformed metadata.
Read-only reconciliation of the two existing executions through the patched
observer reports `succeeded` for each, matching native released state; it creates
no new sample. The external primary repository remains unchanged.

[Initial frozen denominators and reconciliation](workflow-improvements-20261210/evidence/portable-initial-interruption.json)
retain every member, original unknown state, costs and the corrected native read.
R2 will use new experiment identities and adapter build pins. Native portable
model/revision/runtime pins remain unavailable: an explicit operator config and
released-policy qualification is separately required. Structural output checks
are not semantic quality scores or a Managed Eval verdict.

## R2 Result-boundary interruption

R2 was separately frozen with the same40 formal plus2 pilot members. Its first
source pilot Run and first response-control Audit completed/released natively;
client processes then exited while serializing the final portable Result. The
last retained pilot result is running and scanner result unknown, not final
native states. One pilot member and seven response members remain unsubmitted;
the other32 formal members were prepared and withdrawn before dispatch. Nothing
is silently replaced or pooled with the initial attempt.

The archived provider truncated fractional-millisecond native durations, while
the unchanged Result invariant requires exact equality with the interval. V544-011
keeps exact execution timestamps and marks integer `wall_ms` unavailable whenever
that exact interval is not representable. It preserves all non-wall counters,
original observations and native source evidence. No model budget or native
execution failed, and no portable format/engine/schema was changed.

The new full-boundary regression fails on R2; all8 provider tests pass on V3.
Read-only V3 qualification collects outputs and serializes a complete Result for
all4 released executions from both interruptions, without new native samples.
Native costs for every executed initial/R2 member stay separate and complete in
[the R2 interruption and full-boundary evidence](workflow-improvements-20261210/evidence/portable-r2-interruption.json).
R3 will use new experiment identities and exact provider build pins.

## Scanner fixture corrections and trace scope

Both R3 scanner series completed all8 parent Audits each with native estimated
cost USD0 and complete8/8 cost coverage per series. They do **not** establish
preset quality: response-policy scan Runs failed on an owned fixture responding
HTTP/1.0, which controlled transport does not support. Methods planning rejected
the target document because this campaign omitted its required `schema` marker.
These are campaign fixture defects. All16 members, child failures and original
inputs remain retained; none is silently replaced or called a quality pass.

The shared historical receiver reached its declared256-Run bound during R3,
returning503. The initial paired source smoke retained one complete trace Run
and one with18 dropped spans; completed R3 scanner traces are not claimed complete.
Receiver code, endpoints and old evidence were preserved; a fresh bounded spool
was opened. A separate excluded paired smoke then matched all15 model and17 LLM
Worker tool spans against native counters, with zero dropped spans.

Direct `tool@1` Workers currently do not emit individual
`contractor.worker.tool` spans. Their native calls/job artifacts and Planner spans
are separate evidence, not silently counted as fully traced LLM calls. Server
artifact operations likewise have no Runtime span expectation. Formal sourceR3
started only after the new LLM-scoped trace/policy smoke passed.

The owned target now responds HTTP/1.1 at the same origin. Corrected response and
methods R4 plans use new identities; methods includes strict
`contractor.audit.web-target.v1`. HTTP comparison is also separately re-frozen
before dispatch. R3 source review has no active HTTP target and retains its exact
source/case/model plan. No Server/Runtime/model/budget or VPN authority changed.
[Fixture failures, receiver rollover and scoped proof](workflow-improvements-20261210/evidence/portable-r3-fixture-and-trace-gaps.json).

## Corrected model-free scanner results (R4)

All16 ordinary parent Audits completed/released. Both arms keep model calls0;
native estimated LLM cost USD0 has complete4/4 member coverage per arm in each
study. These are familiar authored HTTP/1.1 fixtures and informational signals,
not vulnerability counts or a native Managed Eval verdict.

| Response case, two repeats per arm | header control | response preset |
| --- | ---: | ---: |
| Weak policy: informational matches per member |9|12|
| Strict negative: matches per member |0|0|
| Child Runs succeeded |8/8|8/8|

The response preset adds CSP observations through its three fixed rules while
both arms leave the strict negative empty. All jobs complete; canonical Findings
remain0. This supports the bounded preset's intended additional observation
coverage here, not a production security or exploit claim.

For method checks, the generic Web baseline fails all4 scanner Runs with
`nuclei_selection_invalid` because its default has no explicit selection. The
fixed preset completes both allowed members and emits one informational signal
per member. Both denied members stop with `scan_target_denied`; the independent
owned request log confirms **0 target requests in each denied interval**. The
TRACE rule contains a root-path body matcher; this non-root fixture does not
establish full TRACE detection coverage. Do not equate selected methods or one
OPTIONS signal with proof of every method/security effect. Canonical Findings
remain0 in both arms. Parent Audit completion does not mean every scan succeeded.

[Exact native results, policy pins, reports and costs](workflow-improvements-20261210/evidence/scanner-r4-results.json)
· [Owned request attribution and denied controls](workflow-improvements-20261210/evidence/scanner-r4-requests.json).
Direct ToolWorker individual spans remain unavailable; native calls, exact job
reports and Planner evidence are retained separately. Server domain operations
have no Runtime span expectation. R3 fixture-failure members are excluded from
these R4 counts and remain in their own evidence.

## Source scan/review result (R3)

All12 ordinary Runs succeeded/released. Exact downloaded source/rulepack bytes
match the frozen case hashes for every member. Both arms find all4 expected
unsafe-eval/SQL defect instances. Both correctly explain the guarded eval as a
control; however, one candidate publishes that control through `finding` with
informational severity. Its own report explicitly says it is not a vulnerability.
That is a non-problem publication in the Finding queue, not evidence that the
model misunderstood the guard or that a vulnerability was executed.

| Measure | source control | staged scan/review |
| --- | ---: | ---: |
| Expected defect instances found, separate agent review |4/4|4/4|
| Guarded members without a Finding publication |2/2|1/2|
| Canonical Findings / non-problem publications |4 /0|5 /1|
| Method Skill loads |6|6|
| Exact scan-report reads |0|6/6|
| Model calls / total tokens |41 /323,929|47 /486,498|
| Native estimated USD, complete6/6 per arm |0.0354015|0.0523246|
| Median elapsed seconds from precise native timestamps |14.5063315|201.3085855|

All12 LLM model/tool trace scopes match native counters after receiver rollover;
there are6 direct scanner calls with individual ToolWorker spans unavailable.
All candidate Workers read the exact scan report. Zero eval-rule matches on the
other-family SQL case did not become a clean conclusion: both candidates still
report the SQL defect. Every scan retains its README.md unscanned-file limitation
and `scanComplete=false`; the code file was scanned and the model read the code.

This whole-profile comparison adds a scan stage and scanner-aware instructions/
reviewer template; both arms already consume the method Skill. It is not an
isolated causal estimate for Semgrep or the Skill. On these three familiar authored
cases the candidate adds latency/tokens without extra defect recall and publishes
one non-problem control. No default promotion is justified. Native Managed verdict
and authenticated human quality scores are unavailable; this is separate agent
review. Total formal native estimated cost is USD0.0877261, counted once per Run.
Portable integer `wall_ms` remains unavailable for exact sub-millisecond intervals;
the median above is separately derived from retained precise native timestamps.

[Every member, exact source/report consumption, Findings, accounting and agent scope](workflow-improvements-20261210/evidence/source-scan-r3-results.json).

## HTTP discovery/review result (R4)

All12 ordinary Audits completed/released with12 accepted exploratory results,
no hypothesis verdict and0 canonical Findings. Each arm grounds the relevant
observable effect and negative control in all6 members: the owned sentinel is
observed as content, equal wildcard bodies are not treated as distinct objects,
and403 stays an anonymous denial, not a bypass. No real tenant, authorization
policy or completed exploit is established.

| Measure | direct check control | discovery/review |
| --- | ---: | ---: |
| Relevant effect/control observations, separate agent review |6/6|6/6|
| Fresh independent verifier HTTP requests |24|24|
| Exact discovery report reads |0|6/6|
| Model calls / total tokens |48 /839,089|50 /962,463|
| Native estimated USD, complete6/6 per arm |0.0877291|0.1011847|
| Native median elapsed seconds |22.828848|27.4383745|

All12 LLM model/tool trace scopes match native counters. The candidate adds6
model-free ffuf executions and retains their exact reports before independent
fresh HTTP checks; their individual ToolWorker spans are unavailable. Both arms
receive the known three paths/wordlist, so this is integration/evidence coverage,
not blind path discovery or an established security-quality gain. Candidate
wildcard sample2 explicitly leaves `status` un-rechecked; other relevant controls
are fresh. The control's protected-path wording sometimes infers existence from
403/404 more strongly than HTTP evidence alone supports. Agent review is separate
from authenticated human scores. Total formal native estimated cost is USD0.1889138.

[Every HTTP member, accepted result, exact input/report reads, fresh responses and accounting](workflow-improvements-20261210/evidence/http-r4-results.json).

## Final campaign snapshot

The six final comparisons are complete: method12 Audit members, graph12 Audit
members, source scan12 Run members, HTTP12 Audit members, response preset8 Audit
members and method preset8 Audit members. These are64 final experiment members,
with different execution kinds; this is not an aggregate quality/pass denominator.
Native method/graph conclusions remain `inconclusive` with human0 scored.
Portable studies have no Managed Eval verdict. Structured output presence/syntax
checks, where recorded, are explicitly separate from security quality.

Source and HTTP pairs keep the configured Qwen4 logical model and matched full
policies/sampling/budgets; native backend model revision and Runtime build pins
remain unavailable. Modelled studies dispatched sequentially. Native source
concurrency4, portable concurrency1 and finite5h/12M observed-token thresholds
were frozen before their respective dispatch. No model/default/permission change
or successful-only resampling occurred. No default promotion is justified.

Native final formal estimated costs, counted once per whole execution:
method USD0.769360099999999999; graph USD0.891802799999999999; source scan
USD0.0877261; HTTP USD0.1889138; model-free scanners USD0. Every final member has
complete native estimated-cost coverage. These are estimates, not actual billing;
portable cached-token/precise integer wall scopes remain unavailable as recorded.
Every initial/R2 interruption, prepared/unsubmitted member, R3 fixture failure
and excluded smoke stays separate with its native outcome/cost/trace scope.

[Final portable frozen documents and all expected members](workflow-improvements-20261210/evidence/portable-final-plans.json)
make the exact fixture/binding/protocol choices reviewable. The private evaluation
partition never becomes Worker input. Familiar authored cases, fixed order,
small repeated samples and missing native revision/build attestation prevent a
representative or held-out claim. The useful observed addition is bounded
scanner/discovery evidence; judgement and problem-publication calibration still
need separate controls.

## Accounting, verification and operational closeout

[Whole-execution native LLM accounting](workflow-improvements-20261210/evidence/final-accounting.json)
contains all91 actually executed whole Run/Audit scopes exactly once:64 final
members at estimated USD1.937802799999999998, and27 historical/diagnostic/smoke
executions separately at USD0.0963040. Native estimated-cost coverage is complete
91/91 with no pending record. This is roughly USD2.0341068 in total LLM estimates,
not actual billing or Runtime/CPU cost; execution kinds and quality denominators
remain separate. All prepared/unsubmitted members still stay in their plans.

The existing portable core also assessed output presence/encoding/syntax for
all40 final portable members: [40 structural passes](workflow-improvements-20261210/evidence/structural-only-assessments.json).
These checks do **not** score security correctness, human review or exploit quality.
Native human-review remains unscored and agent interpretations above stay separate.

The owned HTTP target was stopped only after all accepted executions released.
The trace receiver keeps its code/endpoints and now stores campaign evidence in
a persistent demo-owned directory outside the feature worktree;87 files /14,513,431
bytes were moved and hash-verified, and historical paths/evidence retained. Models,
all4 Runtime processes/13 available slots, queue state and existing business data
are preserved. No schema migration or business-data deletion occurred.
