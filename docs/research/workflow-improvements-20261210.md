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

Source-scan/Source-scan/HTTP/scanner comparisons remain unrun proposals. Native bindings have no ordinary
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

Both native source series are finally collected; portable families remain unrun. [Current evidence](workflow-improvements-20261210/evidence/source-state.json).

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
