# I1/M1 R2: explicit search and source-review instructions

V511-003; campaign2026-11-29, completed2026-11-30 Europe/Moscow.
Both new Managed Evals are **finished/current**; all48 expected members are
selected and released. Native conclusions are **I1 inconclusive** and
**M1 regressions**. No default promotion, model change or origin push.

The user-facing report is
`/Users/ruslan/Documents/ChatGPT/AppSec/reports/contractor-research-hypotheses-2026-11-29/live-i1-m1-r2/index.html`.
The requested aggregate HTML and the282-record research catalog link this
separate R2 report; their original R1/research sections remain intact.
Machine evidence starts at
[evidence/graph-annotation-consumption-r2/summary.json](evidence/graph-annotation-consumption-r2/summary.json),
with [observations](evidence/graph-annotation-consumption-r2/observations.json),
[tool observations](evidence/graph-annotation-consumption-r2/tool-observations.json),
[immutable/source pins](evidence/graph-annotation-consumption-r2/pins.json),
and exact reports and item-hash source labels beside them.

## Results

| Measure | I1 graph | I1 no graph | M1 source | M1 source+annotations |
| --- | ---: | ---: | ---: | ---: |
| Expected / terminal / released | 12/12/12 | 12/12/12 | 12/12/12 | 12/12/12 |
| Required report published | 12/12 | 11/12 | 12/12 | 12/12 |
| Format pass | 12/12 | 10/12 | 11/12 | 11/12 |
| Recognized citation validity | 10/12 | 10/12 | 10/12 | 11/12 |
| Content gate | 11/12 | 11/12 | 11/12 | 11/12 |
| Strict E2E R2 | **9/12** | **10/12** | **10/12** | **11/12** |
| Strict E2E historical R1 | 5/12 | 5/12 | 12/12 | 11/12 |
| Accepted parsed items | 35/39 | 34/35 | 22/22 | 22/22 |
| Accepted expected positive risk | 8/9 | 9/9 | — | — |
| Correct parsed binary verdicts / planned | — | — | 22/24 | 22/24 |
| Total tokens,complete | 2,296,237 | 1,681,181 | 1,416,891 | 1,408,853 |
| Model calls,native root | 149 | 127 | 132 | 125 |
| Tool calls / failures,native root | 298/3 | 251/3 | 235/1 | 222/1 |
| Reported USD,complete | 0.1869121305 | 0.1460719240 | 0.0826232445 | 0.0829359610 |
| Graph activation | 11/12 | 0/12 | 6/12 | 8/12 |
| Observed graph calls | 43 | 0 | 19 | 32 |
| Supplemental annotations read | 0/12 | 0/12 | 0/12 | 12/12 |
| Native debug delivery verified | 12/12 | 12/12 | 12/12 | 12/12 |

I1 no-graph used26.79%fewer tokens and21.85%lower reported cost than graph.
It passed two pairs where control failed;control passed one where candidate
failed. M1 has the same2:1 discordance. Exact two-sided sign p=1 for each;
12matched replicates/blocks on four familiar projects do not establish
population improvement,equivalence or graph uselessness on larger codebases.

I1 native is inconclusive because one output-limit failure leaves a quality
pair incomplete. M1 does not meet the frozen100%candidate E2E gate,so its native
conclusion remains regressions despite11/12versus10/12. These conclusions test
the current comparison's gates,not the historical R2−R1 change.

M1 tests two supplied true/false source claims per historical producer block,
not unrestricted hypothesis generation. Both arms got every parsed verdict
and its source reasoning correct. Two reports with visibly correct verdicts
failed the unchanged multiline Evidence format;they remain unparsed and do not
enter the44accepted parsed-item denominator. The old Java generic
`@sink kind=db.query` versus raw SQL confusion was not observed in this round.
Annotation reading activated12/12,but no consumer cost benefit was reproduced:
reported cost increased0.38%,tokens decreased0.57%,graph calls increased19→32.

## Search,tool use and residual quality

All103observed grep calls supplied explicit regex:79true and24false. All67
patterns containing `|` used regex=true;none repeated R1's15literal-alternation
mistakes in96observed calls. Returned effective mode matched103/103.
There were35empty results,all with complete/untruncated scans;empty output is
not by itself evidence of no security path. Grep errors0;unknown tool names0;
missing required arguments0 in captured model tool calls. Delivered Worker
model-span counts match native phase counts for all48Runs.

Seven failed Worker tool spans remain:three read_file calls addressed directories
and four graph calls raised CodeAnalysisError. The safe inventory preserves
names/types without claiming an unobserved exact exception cause. Native root
toolFailures totals8,including its own broader accounting;it is not silently
replaced by the seven observed Worker spans. Graph empty results include seven
find_symbol,seven find_callers,five entrypoint_paths_to and two paths_between;
empty navigation is not proof of absent source flow.

Five I1 outcomes and three M1 outcomes fail strict E2E. The sole unpublished
report is Java shallow
`run-eval-7ea3dcf9a36885d3738bd6e6fa734f8bb62610106c1e096fb3199353a7a6d9cc`:
worker_output_limit_exceeded,after5known calls/63,464tokens. It finished/released
in about78seconds with complete known usage and successful debug flush;this is
not evidence of Stage timeout or Runtime disappearance. The fixed protocol had
no retry,so the failed member is retained without a replacement.

Remaining presentation failures: `None.` followed by Findings prose,multiline
Evidence lists,and basename/method:line shorthand that the frozen citation
parser recognizes as nonexistent files. Citation validity checks recognized
paths and line bounds,not semantic grounding;compound line lists can also be
ignored. Those evaluator limitations are retained rather than repaired after
seeing outcomes. A new scorer version should distinguish explicit source
citations from incidental method:line prose.

Some TypeScript findings still combine a correct negative-amount issue with
false negative-self-transfer minting or read-only key-hit suppression. Distinct
accounts receive equal/opposite deltas;a same-account last absolute write is
B+amount,so positive self-transfer can mint while negative self-transfer reduces
balance. Reading an existing idempotency row does not mutate a victim retry;
preemption needs a separate first-insertion premise. Mixed items fail the
bounded-impact dimension even when the underlying authorization/validation
finding is real.

The original finding-core rubric accepts the structural nontransactionality
finding even when a secondary example incorrectly places insert failure
between debit and credit;the credit actually precedes insert. These caveats
and noncritical Controls/Gaps inaccuracies are written into individual labels.
Accepted-item precision is not every-sentence factual accuracy. Independent
review and per-write counterfactual checks remain useful follow-ups.

## Protocol,release and cost

Search implementation d7c145c296bdb7b2cf93cb4a1525b80bebee53e7 and nine opt-in
prompt identities from988a759e531ebd72adbbff7b8bbb75a410046094 were merged into
local main676a42db2bc46a0cff1cfeb4b375caace5f11955 and deployed on the existing
demo after the neighboring verification finished. Schema5 required no migration
or reset;369old catalog identities remained exact,9were appended. Source,
locked SDK/tool closure and actual model-facing required regex schema were
verified on all four owners. Model GLM5.3Flash and temperature0.6 stayed fixed.
Stage3600seconds,64model/128tool/2Mtoken Worker budgets;no new model repair,
compaction,summary or retry. Normal result-feedback/finalization costs count.

Both new native plans,orders,source/private truth,all12historical producer
blocks and unchanged quality implementation were frozen before model admission.
I1 uses three repetitions/arm/source;M1 one consumer/arm for each of12distinct
historical blocks. Four separate Widget development Runs were published and
released with debug delivery4/4;strict format3/4. That failure did not trigger a
prompt/scorer change or favorable replacement.

The coordinated queue was calibration96→I1→M1→neighbor40,without capacity
sharing. The global Scheduler was independently12;our plans and observed peak
stayed8. Before admission,the coordinator ordinarily restarted one idle fenced
cloudru1 process on the same676a source. Original I1 freeze remains exact;
an explicit operational readiness successor records the new incarnation before
first admission. At21:19:10UTC both series were released,0allocations,4idle
owners/16slots;releaseReady was handed to the next lane. That historical idle
snapshot is not a claim that the stand stayed idle afterward.

Formal root totals: **6,803,162tokens,533model calls,1,006tool calls,
$0.4985432600 reported USD**. Four development Runs cost **$0.012686930**
separately. All48root token/call measures and prices are complete;cache counters
are unavailable48/48,not zero. Root totals count once,including finalization;
phase views are not added again. Price is reported rather than independently
verified billing;review/curation labor is unmetered.

Historical R10producer cost$0.5804756830 and11,442,856tokens is excluded from
fresh M1 totals. Combining it once with the R2candidate consumers gives
$0.6634116440;amortizing over10library uses gives$0.1409835293 per full
consumer series. These are descriptive cross-release scenarios,not a newly
randomized end-to-end producer-consumer economy.

R2−R1 bundles search,instructions,native result feedback and debug changes.
Prompts were revised after examining the same source cases,so this is an
in-sample diagnostic repeat,not held-out generalization or causal attribution
to one fix. The same curator performed source adjudication with partial masking
of arm/outcome/cost;style/source could reveal treatment. All48item-hash labels
froze before arm/cost analysis and native assessments. Not independent human
review or runtime exploit verification. Full11historical experiment member
views are unchanged before/after;old selected outcomes were not rewritten.

## Debug forensics and delivery

The old R1 DecodeError packet remains unattributed. Durable diagnostics prove
two missing Go Worker captures had flush_timeout and55/30cancelled dropped
spans. The old10second lifecycle allowed at most5seconds for the configured
10second flush under the host's half-budget. Publication did not prove delivery.
Retained evidence is
[the original forensic projection](../../tasks/evidence/v511-003-r1-trace-forensics-20261129.json).

R2 reused the existing corrected bounded full-body receiver,direct return
routes,1MiB batches,10second flush and30second finalize/abort. No second
receiver or live stand was created. Native eight-exporter proof delivered256
spans with0drops before model work;all48formal native flushes succeeded with
0dropped spans and matched tool counts,no collector-gap. This proves bounded
native delivery,not every possible SDK-internal event or arbitrary burst load.

## Next evals and delivery

Priorities: existing result-feedback owner validates format/full file paths
before publication with bounded correction;held-out larger cross-file graph
cases;per-write/alias/sign/idempotency counterfactuals;hard ambiguous/wrong
annotations with fresh producer+consumer cost;independent mixed-claim and
citation-parser review under a new evaluator identity. No additional production
prompt/scorer change was introduced after this round froze.

Current main's later streaming-grep/sitemap changes were integrated into this
analysis branch without altering the measured676a deployment. They preserve
required regex and get a fresh full affected filesystem/harness check. The
neighbor's ongoing series keeps its own frozen source/model/debug;no second
deploy is made just to publish analysis. Validation and final local merge are
recorded with V511-003. No origin push.

Validation completed: full affected filesystem103passed without skips;
consumer harness10passed,shared annotation harness16passed;`make lint`passed.
Earlier full Runtime on the deployed production bundle passed6915with140
explicit skips,including626compaction cases;that is not a new full-suite run
on later streaming-grep main. No test database was created in this lane.
HTML links,original256catalog records/14source digests and layouts390/760/1440
passed with0page errors/external requests. Portable ZIP has162entries and
passes CRC. Exact checks and delivery hashes are in
[tasks/evidence/v511-003-r2-delivery-20261130.json](../../tasks/evidence/v511-003-r2-delivery-20261130.json).
