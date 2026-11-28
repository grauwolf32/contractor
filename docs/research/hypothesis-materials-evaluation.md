# OpenAPI, LikeC4 and hypothesis quality

Research8, V500-021. Protocol frozen2026-11-29 before Invoice Lab dispatch.
This report initially records preparation; measured results follow after the
fixed series. No improvement or production default is established by preparation.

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
