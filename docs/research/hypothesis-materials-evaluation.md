# OpenAPI, LikeC4 and hypothesis quality

Research8, V500-021. Protocol frozen2026-11-29 before Invoice Lab dispatch.
Preparation and all60 measured outcomes are retained below. No production
default change or vulnerability verification is established.

The question is whether curated interface/architecture materials change useful,
grounded, testable hypotheses, and whether those documents suffice without code.
Seven conditions use the same generation Workflow, STRIDE Skill, configured
GLM-5.3-Flash model/sampling, tools and budgets:

| Condition | Model-readable application material | Expected Runs |
| --- | --- | ---: |
| source | Application source | 30 |
| source-openapi | Source and OpenAPI | 5 |
| source-likec4 | Source and LikeC4 | 5 |
| source-both | Source, OpenAPI and LikeC4 | 5 |
| openapi-only | OpenAPI | 5 |
| likec4-only | LikeC4 | 5 |
| documents-only | OpenAPI and LikeC4 | 5 |

Six native two-arm comparisons each have a fresh source baseline5 and
alternative5. The60 expected members are unique, with no reused baseline Run.
One corpus and five repeats are exploratory; they do not demonstrate general
performance across applications or verify vulnerabilities.

The source is an exact13415byte public Invoice Lab snapshot. Curated OpenAPI
(19541bytes) describes12 independently inventoried application operations;
LikeC4 (2737bytes) describes actors, application components, sensitive stores
and trust-boundary relations. Existing Runtime-owned Vacuum and LikeC4 validation
accept the frozen documents with zero issues. An earlier LikeC4 command used
the wrong working directory/variadic file arguments; that rejected invocation
is retained separately and is not counted as a document validation pass.
Private oracle/cases remain evaluator-only. Common visible scope declares the
selected vulnerable profile because the source contains both profiles. No
application target is launched. This studies document consumption, not quality
or price of model-generated documents.

Native source/task pins are observed for all30 pairs. **Source equality here
means the shared corpus**, which contains all seven exact bundles. Each
AuditProfile binding selects just one bundle into the same Workflow's material
input. The ordinary execution Project retains the corpus; the Worker has no
Project artifact, network or filesystem reader. Per-Run checks compare actual
selected bytes, proposal-context handles and task evidence. Native source
equality must not be described as equal model-visible inputs.

The existing demo runs Server3ac45fb51455, Runtime9d1d3443a922, schema4 and the
verified main3fdc420dbf4f slice. Later primary-main work was not silently deployed
into this series. Stage timeout is3600seconds per admitted attempt; omitted
Workflow timeout retains the Server30minute default, and physical Worker
requests remain15minutes. There are four existing Runtime owners/16slots,
global OpenRouter admission8 and `facts-ab-debug`. No separate demo stack is
created and model selection is unchanged.

The policy clones that configured model/sampling and explicitly bounds
generation to32model calls,64tool calls and2M total tokens. No retry or summary
Stage is added. Consumer budgets are75minutes/member,24hours/wall and30M observed
tokens, with conservative active-member reservations. Partial totals stop new
admission; already admitted work settles. All failures and unsubmitted members
remain in the60 denominator. Native cumulative usage/price owns accounting;
phase counters are breakdowns and are not added again.

The frozen rubric measures useful unique hypotheses, grounding, testability,
unsupported proof claims and duplicates. Quality requires successful typed
publication, at least one useful unique hypothesis, no unsupported proof and
duplicate fraction at most0.25. Empty publication is technically valid and has
zero useful hypotheses. An unproven assertion in a hypothesis is not itself a
claim of observed exploitation; positive properties and conditional threats
are valid. The oracle's two risk families are secondary coverage only, not an
exhaustive truth set.

Semantic review is attributed to the Codex agent, not authenticated human
review. Arm labels and execution/cost outcomes are withheld during review;
material modality remains visible for grounding, so masking is partial.
External review and document-preparation overhead are unavailable in Contractor
accounting. Native comparison verdicts will be copied with their limitations;
there is no token-ratio promotion gate.

Development uses a separate Widget fixture and is excluded from the60 samples.
Probe1's child Run failed before publication after18 captured proposal-tool
rejections (scope/work types),1 captured read failure, and terminal
`InvalidGatewayToolArguments`. Native counters report18model calls,28tool
calls/20failures and496697tokens; observed26tool spans account for19failures,
leaving1unattributed failure. Reported price is USD0.11100464 with complete
price coverage. This is not evidence of a Runtime hang.

Fresh immutable template/Workflow2 and a new instruction path clarify only
general argument types, selected handles and cursor usage. Probe2 succeeded
and published8hypotheses from OpenAPI alone, with6model calls,18unique spans
and reported USD0.01747181 (complete price coverage). Code-canary remained in
an unselected Audit input; exact Run input/handle checks confirm it was not
Worker-readable. Five model-input spans are retained; complete SDK input
capture is not claimed. These development outcomes prove the path, not its
held-out quality.

Playground preflight still expected the removed `serverCompatible` field.
V500-022 fixes both preflight callers to validate the current exact Program
and input mapping, and resolve child Workflow refs from that Program. All320
Playground tests and its lint pass. SDK commitf6f290a5b623ecc538a74115b6e1f17e0b4e270c
is pushed on `codex/hypothesis-audit-program-20261129`, not merged into main.
Six portable/native comparisons now preflight with zero unverified pairs and
zero held-out submissions. This does not certify every standalone Audit
coverage collector against the current API; Research8 uses native submission,
usage and current task/attempt collection.

Protocol and scoring implementation: [harness](../../tests/eval/hypothesis_materials/README.md).
Safe development/freeze evidence:
[V500-021](../../tasks/evidence/v500-021-development-and-freeze-20261129.json),
[V500-022](../../tasks/evidence/v500-022-playground-audit-program-preflight-20261129.json).
Credentials, full raw output, reviews, exact native receipts and debug evidence
remain in the private operational directory with `CONTINUE.json`.

## Measured R8 results (2026-11-29)

All60 expected members were submitted, settled, reviewed, selected and released.
All six native comparisons are finished/current; exact selected Result and
Assessment receipts match local immutable receipts for all60. No favorable
reruns, unsubmitted members, cancellation or incomplete token/price measures.
All120 historical R6 selected result/assessment/execution projections remain
unchanged after this series.

The generator published56 typed decisions containing448 hypotheses. Agent
assessment counts407 useful unique items and53/60 end-to-end quality passes.
Three published decisions fail the no-unsupported-proof criterion; four child
Runs fail before successful publication. All60 parent Audits completed: this
does not mean their child generation succeeded. No duplicate labels were assigned.

| Selected material | Expected | Published | E2E pass | Useful / proposed | Useful / expected Run | Tokens | Reported USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| source | 30 | 28 | 26 | 207/224 | 6.90 | 3,243,968 | 0.4439985854 |
| source-openapi | 5 | 5 | 5 | 35/40 | 7.00 | 1,027,356 | 0.0834364188 |
| source-likec4 | 5 | 5 | 5 | 33/40 | 6.60 | 573,377 | 0.0805223850 |
| source-both | 5 | 5 | 4 | 34/40 | 6.80 | 897,260 | 0.0800693516 |
| openapi-only | 5 | 5 | 5 | 39/40 | 7.80 | 764,398 | 0.1161863765 |
| likec4-only | 5 | 4 | 4 | 29/32 | 5.80 | 376,956 | 0.0441506874 |
| documents-only | 5 | 4 | 4 | 30/32 | 6.00 | 798,810 | 0.0897747980 |

The useful counts include useful items from a published set even when another
item makes that set fail quality. Failed unpublished Runs contribute zero.
The binary pass threshold is intentionally permissive: one useful item and no
unsupported proof is enough, so passing does not mean every hypothesis is good.
Documentation-only items are frequently conditional control questions; their
high grounding fraction does not establish source-free vulnerability verification.

Each comparison has its own fresh five-Run source baseline. Totals below are
exploratory arm totals, not a pooled baseline or matched checkpoint replay.

| Alternative vs own source baseline | E2E source → alternative | Useful source → alternative | Tokens source → alternative | Native verdict |
| --- | ---: | ---: | ---: | --- |
| source-openapi | 4/5 → 5/5 | 39 → 35 | 566,743 → 1,027,356 | pass |
| source-likec4 | 5/5 → 5/5 | 35 → 33 | 593,495 → 573,377 | pass |
| source-both | 4/5 → 4/5 | 37 → 34 | 541,521 → 897,260 | regressions |
| openapi-only | 4/5 → 5/5 | 30 → 39 | 505,309 → 764,398 | inconclusive |
| likec4-only | 5/5 → 4/5 | 37 → 29 | 584,889 → 376,956 | inconclusive |
| documents-only | 4/5 → 4/5 | 29 → 30 | 452,011 → 798,810 | inconclusive |

The native gate requires candidate E2E=1.0 and no quality drop. Its two `pass`
verdicts do not establish more useful hypotheses: both successful source+document
alternatives have fewer useful items than their paired source baseline. Both
documents with code receives `regressions`; the three source-free comparisons
are `inconclusive` because successful publication is incomplete in one or both
arms. These exact native verdicts are preserved, not replaced by an agent verdict.

**Answer to source-free capability:** yes, OpenAPI alone and LikeC4 alone can
support scoped, testable hypothesis generation. OpenAPI-only succeeds5/5 and
produces39 useful conditional items; LikeC4-only succeeds4/5 with29. Both
documents without code succeed4/5 with30. OpenAPI supports operation/parameter,
object-authority, HTML-sink and numeric-contract questions. LikeC4 supports
actor/store boundaries, invoice-state questions and a conditional SQLite-query
question. OpenAPI-only does not establish a SQL dependency and covers zero
query-injection family checks; architecture-only does not supply concrete HTTP
methods, selectors or implementation checks. No active target or exploit was run.

**Adding documents to source is not a demonstrated general improvement.**
The three source+document arms produce35,33,34 useful items against39,35,37
in their respective fresh source controls. Two improve/retain the permissive
binary pass, but combined materials do not remove causal overstatement and add
input/context. Five repeats of one toy do not support a default change.

### Observations that guide the next candidate

1. Preserve the full causal path. A persisted role change does not unlock an
   already-unprotected directory. An architecture relation that lists accounts
   is not role-management authority or an HTML-rendering sink.
2. Preserve constraints across the path. A bounded UTF-8 attachment read cannot
   substantiate arbitrary binary/database or oversized-source disclosure. Form
   parsing yields strings and may not satisfy an exact integer check. Cookie
   omission alone does not establish cross-site delivery; PATCH needs its actual
   browser/preflight prerequisites. Injected SQL comments may remove LIMIT.
3. Separate selected facts, missing evidence, assumptions and the proposed check.
   A document's silence does not prove absence of a control. Do not invent an
   account selector, recovery path, viewer or downstream capability. This belongs
   in general domain Skill guidance, without Invoice Lab bug names or payloads.
4. Make tool feedback actionable. Development showed18 rejected proposal calls
   from scope/work shape errors. Held-out traces retain six rejected proposal
   calls and seven read failures. The tool accepts encoded JSON strings with a
   scope mapping and work array; current generic rejection feedback obscures
   the field/type correction. Guidance belongs in the declaration/instruction,
   with bounded static field diagnostics rather than raw validation payloads.
5. Bound output, then complete through the existing result owner. Two source
   Runs hit `worker_output_limit_exceeded`; the docs-only failure records
   `worker_gateway_unavailable` with `InvalidGatewayToolArguments`, not a proven
   Gateway outage. The LikeC4-only failure records
   `worker_result_finalizer_mismatch` after one successful proposal Save span;
   no accepted output was published, so its eight unaccepted candidates were
   not graded or credited. Inspect the existing terminal-result path before
   proposing another backend, retry layer or finalizer bypass.

No prompt/Skill/tool change was made after the held-out freeze. The user now
authorizes a separate immutable candidate and repeat; changes and its results
must remain separate from these R8 outcomes. Model/sampling remain unchanged;
repair remains outside this candidate, following the separate user decision in
the external HTML snapshot.

### Full accounting, debug and operations

All60 root cumulative token/model/tool/wall measures are complete:7,682,125
tokens,444 model calls,658 tool calls,17 tool failures,11,772,322 summed member
milliseconds. The sum is not elapsed campaign wall time. Reported generation
price is USD0.9381386027 with complete native price coverage for every member.
Canonical parent Audit amounts equal the child breakdown exactly and are counted
once; worker/finalization overhead is included. Cached-input counters remain
unavailable, not zero. External Codex judging and curated-document preparation
cost are unavailable. The development probes remain excluded from these totals.

The bounded collector retains1,286 unique spans across all60 Runs, with exact
Run/Stage correlation checks. There are538 observed worker tool spans versus658
native tool calls, and13 failed tool spans versus17 native failures. The trace
view is not complete SDK input capture or a substitute for cumulative counters.
All selected Run bytes/authority handles match frozen pins. The four Runtime
incarnations stayed unchanged and unfenced through all60 releases.

After release, the owned temporary DEBUG entrypoints were removed. The first
readiness check incorrectly accepted old incarnation heartbeats and reopened
admission early. New processes retried certificate-principal registration during
the previous60-second lease. The corrected guard now requires four new IDs,
post-restart heartbeats and idle slots. All four new processes recovered with16
available slots and no allocations. This operator incident is preserved; it is
not evidence of an inference hang during Research8. Ordinary INFO entrypoints,
debug Run routing, admission8, selected model and schema4 are retained.

Owned test database OID8788314 was dropped after zero sessions; other databases
and all demo business data were preserved. No new stand or schema migration.
The verified source slice remains main3fdc420dbf4f plus the research branch;
later primary-main work was not incorporated. The branch requires user merge.

Evidence: [all60 outcomes, review reasons, pins and native summaries](../../tasks/evidence/v500-021-results-demo-20261129.json).
The requested external report is
`/Users/ruslan/Documents/ChatGPT/AppSec/reports/contractor-evals-2026-11-29/index.html`.
Its new R8 section carries a separate source snapshot and preserves earlier
sections/decisions. Raw outputs/traces and immutable assessment receipts remain
private under `.local/eval-hypothesis-materials-demo-20261129`.
