# I1 graph availability and M1 trace annotation consumption

This document preserves the historical R1. The completed follow-up is
[R2: explicit search and source-review instructions](graph-annotation-consumption-r2-evaluation.md).

V510-001, 2026-11-29. Both external Managed Evals are **finished/current**,
with all48 members selected, succeeded and released. Each24-member series
reached peak admission8 on the one existing demo. Both native conclusions are
**regressions** under the frozen strict gates; neither is a default promotion.
There were no retries, repairs, cancellations, unsubmitted members or new stands.

The user-facing HTML is
`/Users/ruslan/Documents/ChatGPT/AppSec/reports/contractor-research-hypotheses-2026-11-29/live-i1-m1/index.html`.
The complete282-record catalog also links both measured results. Original
historical claims and notes remain exact. The full machine evidence is
[evidence/graph-annotation-consumption/summary.json](evidence/graph-annotation-consumption/summary.json).

## Results on fixed denominators

| Measure | I1 graph | I1 no graph | M1 source | M1 source+annotations |
| --- | ---: | ---: | ---: | ---: |
| Expected/succeeded/released | 12/12/12 | 12/12/12 | 12/12/12 | 12/12/12 |
| Published required report | 12/12 | 12/12 | 12/12 | 12/12 |
| Format pass | 11/12 | 11/12 | 12/12 | 12/12 |
| Valid parsed source citations | 10/12 | 8/12 | 12/12 | 12/12 |
| Content gate | 5/12 | 6/12 | 12/12 | 11/12 |
| Strict end-to-end pass | **5/12** | **5/12** | **12/12** | **11/12** |
| Accepted Finding/claim items | 44/54 | 40/49 | 24/24 | 23/24 |
| Binary verdict accuracy | — | — | 24/24 | 24/24 |
| Total tokens,complete | 2,229,679 | 1,973,509 | 1,680,736 | 1,198,812 |
| Model calls | 143 | 140 | 154 | 116 |
| Tool calls / failures,native | 311 / 1 | 289 / 0 | 248 / 1 | 194 / 0 |
| Reported USD,complete | 0.1897688906 | 0.1656742590 | 0.1121127778 | 0.0910590320 |
| Runs with observed graph calls | 9/12 | 0/12 | 6/12 | 3/12 |
| Observed graph tool spans | 27 | 0 | 32 | 14 |
| Runs with Worker tool spans | 12/12 | 11/12 | 12/12 | 11/12 |

All root input/output/total/model/tool counters and reported prices are complete;
cached-input counters are unavailable for all48,not zero. Root Run totals are
counted once,including normal finalization;no phase/child sums are added.
Fresh formal reported cost totals $0.5586149594. Four disjoint Widget development
probes are separately retained in the JSON and are not formal samples. External
curation/source review are unmetered;provider/cache effects are not isolated.

I1 has one candidate-only pass pair and one control-only pass pair. M1 has one
control-only pass pair. Descriptive exact two-sided sign p=1 for each comparison;
12 matched samples/blocks over four known projects are not independent population
evidence. Native `regressions` is a technical gate/pair outcome,not a statistical
proof of general harm. A tie also does not prove equivalence.

## What was held constant

Source checkout5b86e569c061b21195963f24d6f4ec10ec201a53;protocol commit
1a776def3;native freeze46ec00e07. Actual demo Server/Runtime source was
31686ddc4ee94bcdab53098af40502e9f8ea1b3b,schema5. Only task-owned immutable
catalog additions were published and the same binaries reloaded. The configured
OpenRouter GLM-5.3-Flash model and sampling (temperature0.6) were unchanged.
Four Runtime owners/16slots were ready;each sequential series froze maxInFlight8.
One passthrough Stage,60minutes/attempt,64model calls/128tool calls/2M-token
Worker budget;no compaction/summary/retry/repair. Each study had a finite4h/30M
aggregate observation budget and conservative active-call reservations.

Both plans,48 eligible members,source/visible tasks/private labels,producer
library,SDK files,model/config/Runtime/scorer pins and order were fixed before
formal calls. Four development probes confirmed report publication and debug
Worker tool delivery. Before freezing,format parsing was allowed to accept an
optional short title after a sequential F1 identifier with an explicit separator.
Published instruction bytes stayed exact;the bare-title convention remained a
format failure in two formal reports. There were no favorable reruns or scorer
changes after formal dispatch.

I1 differs only by availability of nine graph operations;filesystem and the two
shallow AST operations remain. It measures three source-risk predicates (Python
unbound SQL,Go unrestricted coupon filter,TypeScript negative amount) and a Java
negative SQL-control,three repetitions/arm. It is not exhaustive vulnerability
recall or a complete remote-FS comparison. Extra findings were source-reviewed,
not automatically marked false because they were outside the private oracle.

M1 uses every one of twelve historical R10candidate producer blocks,including
two with structural/target errors. There is one fresh consumer/arm/block,not
three identical-input consumer repetitions. Each program has one true and one
false source claim. Both arms bind the same two ZIP Artifact refs;one root source
hydrates the selected plain/annotated bundle,preserving actual program paths.
Program bytes/common claims are identical;only treatment receives trace.diff.
There is no Artifact-reader,network,exec,mutation,Memory or Skill capability.
Private evaluator labels were not uploaded. Native source equality means equal
case refs,not equal model-visible workspace bytes.

This is conditional consumption of a fixed historical library,not a newly
randomized producer→consumer pipeline,production Finding retest or exploit
capture. Producer cost $0.5804756830 and11,442,856tokens stay separate from new
M1 native usage. A descriptive one-use combination is $0.6715347150 versus
$0.1121127778 for source-only consumers. Reuse amortization is a calculation
across releases/time,not demonstrated fresh pipeline economics.

## Source observations

I1 no-graph had equal strict pass with12.7%lower reported cost and11.5%fewer
observed total tokens. The strict accepted expected-risk count was7/9 with graph
and6/9 without;diagnostic recognition in parsed reports was8/9 each,with one
additional prose report/arm blocked by format. All six Java reports correctly
rejected SQL injection,but extra findings/citation errors left strict Java0/3
per arm. The cases are small;the archive's claimed large-codebase benefit was
not tested,and three graph-enabled Runs did not activate graph tools at all.

Repeated problems were mixed error paths (`JSON(err)` vs`ERROR(err)`),invented
unsafe HTML consumers for a JSON-only Java API,claims that an operator cannot
revoke a row-backed session,net-money-creation claims for equal/opposite deltas,
false absence of persistent transfer records,and sibling endpoints outside the
assigned entrypoint. Noncritical errors outside Findings are noted but are not
added to the Finding-item precision denominator. Labels are structured judgments
about whole items,so mixed/overstated items can fail despite a correct core risk.

M1 source-only already reached the binary-verdict ceiling. One Java treatment
correctly refuted raw concatenation but incorrectly called a generic
`@sink kind=db.query` contradicted by JPA save. A persistence boundary is not a
raw-SQL assertion. Its verdict remains correct;strict source-supported reasoning
fails. This judgment should be independently re-reviewed before generalizing.

In96observed grep calls,15used alternation`|` with regex false/omitted;all15
returned zero matches despite scanning files. This is a literal-vs-regex tool
usage error,not a zero-files scan. Empty graph paths and object-literal
TypeScript symbol misses also led to direct-source fallback. Neither missing
matches nor missing edges prove absence of a security-relevant path.

Citation parsing checks only simple code spans`path:line[-end]`;compound line
lists and basename-only references are outside that automatic check. Semantic
source review is separate. This limitation was retained,not repaired post hoc.

## Debug delivery and gaps

Debug was enabled before all live work and four development probes proved
Worker tool delivery. During the campaign the fresh byte-identical collector
recorded`DecodeError`;the marker's latest modification was21:44:16MSK. It may
have been overwritten,so the number of bad/lost exports is unknown. All old/new
spools and both old/new gap markers remain exact;the original single collector
and its PID record were restored after work settled.

All48Runs have attributed spans,but only46have Worker tool spans. I1 Go
no-graph Run`run-eval-4fcc26fdad0941bdef0bf1fee7b8cd1ac9bdbde44b5971d6aa300dab35991e9c`
and M1 Go annotations Run
`run-eval-db3b83269b5e334e337ed607931825257d8c83e22cc7e7d54ac20c34a09a36ea`
have only four Planner spans each. The sender/root cause of decode failure is
not established. No inference that these Workers skipped their tools/notes is
made. Reading trace.diff is positively observed in11/12M1treatments.

The original strict capture helper still rejects a folder with collector-gap.
A separate bounded diagnostic inventory validates Run/Stage attribution and
span identities to describe only retained observations;it never grants capture
completeness or proves absence. Reported activation counts are observational.
Full SDK capture is not claimed even before the gap.

## Review,limits and next actions

The same Codex curated cases and reviewed exact source;packets omitted arm,
Run/outcome and cost,but source/style could reveal treatment. All48 content-hash
labels were frozen before cost unmasking and native Assessments. This is partial
masking,not independent human review or exploit validation. Strict gates,
judgment granularity,citation parsing and four familiar projects limit inference.

Proposed next evals,without changing defaults in this task:

1. Explicit grep regex mode and no negative inference without checking the query;
   shorter unique findings with an actual shown sink/branch and named uncertainty.
2. Larger cross-file graph cases and TypeScript object-literal member resolution;
   measure availability and actual activation separately.
3. Downstream tag semantics:generic db.query is not raw SQL;validated must name
   the property. Harder ambiguous/incorrect notes and fresh full pipeline costs.
4. Less brittle report structure in a new scorer/version;do not rewrite these
   selected outcomes. Independent source-review sensitivity analysis.
5. Safe bounded collector decode diagnostics (content type/encoding,size,time,
   sender correlation,without payload/secrets) before another trace-completeness
   campaign. No unproven exporter/timeout/fencing change is proposed as a fix.

Nine historical R7–R10experiment member-row snapshots match exactly before/after.
Only the two new experiments were submitted/assessed. The demo finished idle
with16available slots,unchanged model/Runtime owners and no pending releases.
Offline5new+16shared tests,Ruff,locked catalog validation and`make lint`passed;
no new deterministic PostgreSQL coverage is claimed. HTML links/layouts are
checked at390/760/1440px. All commits remain local;no origin push or main merge
was performed for this study.


## Follow-up preparation: explicit search and trace-loss diagnosis

V511-001/002 prepare a new round; no R2 native/model calls have been made.
Main `8c7b43e093292f56646fcd0dd29b1c57cfd3da4e` is integrated into the local
working branch. Its early result feedback and debug-delivery prerequisites do
not directly overlap the workspace search/prompt changes. The generated task
backlog was regenerated at merge. The checked search implementation is
`d7c145c296bdb7b2cf93cb4a1525b80bebee53e7`; prompt candidates/preparation are
`988a759e531ebd72adbbff7b8bbb75a410046094`. Full combined Runtime verification
passed6915 with140declared skips;626compaction cases and combined lint passed.
Offline harness checks passed9+16 and both default and prospective append-only
candidate catalog validation passed. These checks establish readiness, not
measured quality improvement.

A read-only audit of the original two missing Go Worker captures found durable
`otlp-http@1` diagnostics: both `flushSucceeded=false`, `flush_timeout`, and
cancelled dropped spans55(I1 no-graph) and30(M1 annotations). Both allocations
were finalized/released on the same Runtime incarnation. The original10second
lifecycle limited the configured10second flush to at most5seconds under the
existing host half-budget. Successful output publication therefore did not
establish debug delivery. The old unattributed `DecodeError` marker lacks
request identity and declared/received body sizes; the exact packet, its size
and lost span content remain unproved. Safe IDs, reports and attribution limits
are retained in
[tasks/evidence/v511-003-r1-trace-forensics-20261129.json](../../tasks/evidence/v511-003-r1-trace-forensics-20261129.json).

Reuse V507-010's bounded full-body receiver, direct return routes,1MiB batches,
10second flush and30second finalize/abort. Its representative eight-exporter
background proof does not guarantee arbitrary backlog delivery; failed burst
probes remain failed. The neighboring lane already updated the demo and is
verifying its own pair. That release does not include the newly checked search
and prompts; deployment ownership/inclusion remains pending explicit
coordination. No competing update or formal R2 admission occurs here.

Both requested HTML contexts now link a separate R2 preparation/forensics page,
with working local links,390/760/1440layouts and no external requests. Original
R1 labels, selections and conclusions are unchanged. Historical R2−R1 changes
will bundle search, prompts, native feedback and delivery changes; only the
within-round graph/annotation contrasts retain their original interpretation.
Commits remain local; neither this follow-up branch nor its changes have been
merged into local main or pushed to origin.
