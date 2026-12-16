Current execution successor: protocol v10 after V522-001/003/004. The existing
Server deadlock fix and the verified Runtime recovery correction must be deployed
before admission. Worker recovery renews after a usable main reply; consecutive
unusable replies still exhaust it. Corrective feedback is projected after
compaction. Models, Workflow/Template@6, policies, cases, scoring and all role
output ceilings are unchanged (Worker/finalizer32768; no65536increase).

Archive v9 protocol/lock unchanged. Its two original pilots remain retained with
all costs and failures. At most two short disjoint trace-delivery checks (one per
arm) may verify the updated Runtime and existing debug receiver; their costs are
separate overhead, not replacement pilots. Success/publication/content are not
admission filters. Exact pins, delivered Planner/Worker debug, terminal release
and settled native accounting remain mandatory. Freeze new native40identities
at concurrency12on the existing16-slot demo. No origin push.

Current authoring candidate: protocol v8, Workflow/Template @6. These unpublished
instructions remove persisted cursor guidance and add explicit public inventory
reconciliation and whole-document replacement. V520 adds early JSON syntax and
finish-argument feedback; semantic quality still requires independent scoring.
No new live series is started by this preparation. Executed v7 protocol/lock and
all prior config bytes remain under history and the catalog. Models, role output
budgets, 175k thresholds and the 40-member design are unchanged. A later execution
must first pin its actual deployed code and prove debug delivery and completion.

# Streamline + terminal summary versus Passthrough + Worker compaction

Preparation task: V507-001. Historical live execution: V507-002 completed (40/40). Minimal follow-ups: V516-001–004.
User authority: 2026-11-29. No live execution is part of preparation.


## Output budget successor (user2026-11-30)

V519-002 raises the output-token floor to24,576 for this comparison. Planner
16,384 and summarizer8,192 become24,576; Worker32,768 and compactor56,000
remain higher. Finalizer follows Worker. Model aliases, sampling, reasoning,
175kcontext thresholds, cumulative budgets, fixed cases/order and scoring rules
remain unchanged. New Workflows/Templates@5 select Planner policy@2 and the
task-owned planner-worker-eval-summarizer@1. The actual demo compactor56,000
is pinned as planner-worker-eval-compactor@1 because the shipped default is8,192;
this changes its identity, not its live budget. Old@4 identities remain exact.
The v6 run stopped new admission at16of40 when the user changed this setting.
Its16admitted Runs drain separately and its24unsubmitted members remain in its
denominator. v7 starts only after the old owner is finished/current/released.
No in-flight policy edit, replacement sample, new stand or origin push.

## Question and the two actual paths

Which complete composition more reliably publishes a correct analysis, and
what does each result cost, including failed work and orchestration overhead?

| Arm | Ordinary execution path |
| --- | --- |
| `streamline-summary` | `streamline@1` starts at Stage admission. Its sole Worker uses terminal summarization. `execute_current_subtask` returns the trusted `WorkerResult`, including `summarized`. Streamline plans remaining work and must call `finish` with the required published artifact. |
| `passthrough-compaction` | `passthrough@1` sends the complete objective to one Worker. Native `compact@1` replaces eligible history with a checkpoint; the same invocation continues tools and publishes the required result. |

This compares complete orchestration designs. Planner overhead and task
decomposition are part of the treatment. It does not isolate compactor text
quality alone. There is no masking, custom Runtime callback, late-question
injection, automatic repair stage, or new production backend.

The Streamline arm is **not** the old Passthrough-to-Streamline escalation.
`on.summarized` is a passthrough-only Scheduler mechanism (WFL-R86). Here the
ordinary modeled Planner receives the Worker's existing `summarized` flag.
Code inspected during preparation: `internal/planner/streamline/tools.go`
(`callWorker`, `validateWorkerResult`, `finish`) and
`internal/planner/streamline/planner.go` (`systemInstruction`). The development
proof below must show this path actually continues; instructions alone do not
prove it.

## Matrix, equality and bounded work

Four cases × five repetitions × two arms = **40 expected members**, 20 per arm.
One paired native experiment, seed **503001**, randomized frozen order.
User decision2026-11-30 raises this unstarted matrix to **12** concurrent Eval
members, with demo admission at least12. The existing stand has16allocation
slots. Streamline can require a Planner and a Worker allocation per member, so
maximum demand is24slots; ordinary Scheduler queues excess demand. No extra
Runtime or stand is created. Queue time is not inference time and is reported
separately when observable. The previous8-member protocol remains archived.

| Case | Purpose |
| --- | --- |
| `source-short` | Small source review: overhead without a required context reduction. |
| `api-control` | Short route/contract/dependency control, using the existing deterministic OpenAPI validator. |
| `cross-evidence-long` |32flows,160source documents,3072different captured request scopes. Trace source through contract and architecture; preserve current negative evidence. |
| `versioned-evidence-long` |The same scale with mixed current versions and superseded source/captures; distinguish static support, rejected hypotheses and missing implementation. |

User-selected v2 replaces the unstarted40, retaining seed503001 and five repeats.
Historical v1 input snapshots, published@1config bytes and all earlier outcomes
remain unchanged. New source is inert and synthetic; it establishes no claim
about the real-project population. Development uses disjoint seed507007.
Each long input is about1MiB, bounded by2MiB/160documents/4096observations;
output is at most128KiB/64judgments. Each capture has a distinct actor/object/
version tuple. No private disposition or expected report is uploaded.

Both arms receive exact same case bytes, objective/output schema, constraints,
Worker instruction path, namespace, two domain tools (`read_artifact`,
`write_text_artifact`) and Worker policy. The existing native history reader
is an inherent part of Worker compaction and its calls count as overhead.
No private expectation, canary, expected value or rubric is uploaded to Worker
inputs. The output is ordinary `builder/result` JSON, not a model-authored
transport package. `builder/progress` is a bounded saved evidence ledger.

Configured model and sampling are preserved for every role. Role-qualified
aliases may differ, so freeze each actual route/policy/Gateway rather than
claiming identical provider weights. Test-owned policies bound Worker calls64,
tool calls128 and tokens5,000,000; Planner calls64/Worker dispatches8 and
tokens2,500,000. Limits are ordinary native per-owner limits, not a claim of
equal whole-Run model-call counts. The extra Planner is paid and counted.

Both Workflows select `stageTimeoutSeconds: 3600`; no retry or escalation adds
another Stage allowance. Member observation allowance is75minutes, wall24hours,
joined cancellation/cleanup60seconds. Physical request timeouts, fencing and
admission remain with their existing owners.

The v2 context threshold is the same **0.175 of the pinned model window**
(**175,000** at the unchanged1,000,000 window), reasoning excluded from summary input.
There is no independent cumulative-budget summary trigger. Compact retains one
recent group and permits at most8 checkpoints. Planner context management is
`none` to keep its independent compaction from becoming a third treatment.
Threshold changes after development require new unpublished versions/pins and
a final freeze; no changes during the held-out matrix.

## Scoring and activation

Each member gets independent fields:

1. **Execution:** actual terminal state, required Run output published, exact
   artifact revision/digest and collection coverage. A terminal summary alone
   is incomplete work.
2. **Content:** strict JSON/schema, exact constraints, and the existing owning
   source/negative/OpenAPI/dependency checks. Wrong or missing output fails;
   unavailable evidence remains unavailable. Quality is not inferred from a
   technical `succeeded` state.
3. **Activation:** actual Worker summary call and a later dispatch by the same
   Streamline Stage; or actual compact checkpoint and successful later tool
   action. No activation on the short control is a valid overhead observation,
   not a quality failure. Report long-case nonactivation separately instead of
   deleting those samples.
4. **Coverage:** native tokens/calls/tools/prices, Runtime reports and delivered
   Planner/Worker OTLP. Unobservable activation is not silently called false.

`scoring.py` reuses `context_compaction.harness.score` for controls, including its existing
OpenAPI validator. Complex fixtures have a bounded JSON Schema checker and
independent AST/current-version/capture predicates in `stress.py`. A mandatory
decisive source ref, operation identity, both architecture edges, all current
denied receipts and unproven scopes are checked separately. It does not enable the old checkpoint/late-question quality
requirements. Tool-effect observations still come from actual native reports
and retained traces; the scorer never fabricates empty oracles for a live Run.

Primary comparison: end-to-end pass /20 per arm, retaining every failure and
unsubmitted outcome. Also show execution /20, checks by case, activation and
short-control overhead. Five repetitions on four fixed cases support only
descriptive paired uncertainty conditional on those fixtures. Preserve native
verdicts/exclusions and report improvements and regressions even if the native
gate remains inconclusive. No default or model promotion.

## Full cost and failure outcomes

Use native cumulative `member.usage` as the totals owner and ordinary Run
`llm-cost` as the monetary owner. Include all allocations/attempts: Planner,
Worker main/finalizer, terminal summary, compactor, recovery and any accidental
repeat dispatch. Diagnostic `modelPhases` and role-cost rows are breakdowns;
never add them to their already aggregated totals. Summarizer is included once.

For each member retain input/output/total tokens, cached input, model/tool
calls and failures, known USD/basis/coverage, wall time and queue time if
available. Keep known positive subtotals with `partial`, unknown-only as
`unavailable`; missing cache is not zero. Cost per successful result uses the
entire arm's known spend, including its failures, and stays a lower bound when
any contribution is partial. Publish complete paired-cost statistics only from
fully comparable native pairs and state that denominator separately.

| Outcome | Existing behavior and evidence |
| --- | --- |
| Correct final artifact | Score exact published bytes; select exact external Result/Assessment hashes. |
| Invalid/missing final artifact | Retain execution state, failed quality checks and all known usage; no replacement member. |
| Worker summary | Preserve existing result and ledger; Streamline must plan remaining work within its bounded dispatch budget. Summary failure retains its native error. |
| Compactor failure/empty output | Ordinary bounded failure; no silent same-invocation retry, no candidate-specific extra Stage retry. |
| Ambiguous submission/selection | Reconcile the existing key/receipt; do not create another sample. |
| Deadline/cancel/runtime loss | Stop admission if required, cancel/join owned work via existing API; record partial usage and safe debug evidence. Never suppress fencing/code70. |
| Pin/model/debug drift | Refuse further submission; preserve already executed outcomes and costs. |
| Development execution or publication fails | Retain the original failure and full known cost separately. For v10, retain both v9 originals and permit the corrected-runtime comparison after exact deployed pins, current debug delivery, terminal release and settled accounting are verified. No favorable replacement; nonactivation remains a separate observation. |

External evaluator/preparation overhead outside native Contractor accounting
is separately stated as measured or unavailable; it is never inferred zero.

## Start gate and operator procedure

Preparation is local/read-only. Do not install the catalog or run development
until V500-021 and its six experiments are finished, current, fully retained
and released. `prior-studies.json` records their exact IDs/plans. An operational
gate additionally requires no allocations, all Runtime agents ready, queue not
paused by another owner and capacity/admission for12. A quiet moment while the
current experiment is still running is not permission to start.

1. Run offline verification, catalog resolution/lock validation and lint.
2. Run `readiness.py --api http://127.0.0.1:8080 --token-file <demo API token file>`.
   This emits a bounded metadata report and makes GET requests only. A blocked
   result leaves services/configuration/queue/experiments untouched. Passing
   this first gate is not proof of new-release debug delivery.
3. The existing demo owner publishes only the new task-owned identities. If an
   ordinary Server reload is needed, use its existing maintenance ownership and
   preserve business data/models. No separate Server/Runtime/PG/catalog stand.
4. Retain both original v9 development outcomes, including execution and
   publication failures, with their exact source and costs. After V522-003/004
   deployment, use at most two short disjoint trace checks, one per arm. Record
   their separate costs and observed outcomes; do not replace an unfavorable Run.
   These checks establish current delivery, not live proof of forced recovery or
   an improvement in quality. The deterministic ADK tests prove recovery mechanics.
   Exact source/config/model pins, matching Planner/Worker trace delivery, settled
   native accounting and joined release remain mandatory. Quality and activation
   remain separate from admission. Historical development restrictions/decisions
   below describe their earlier closures and are superseded for this v10 successor.
5. Generate authoring files using `prepare.py --output <new directory>`.
   Use the ordinary Playground planner/Contractor adapter to resolve actual
   preflight pins and register **one new external Managed Eval**,40expected
   members. This local package contains no fake native IDs or executable plan.
   Supply exact uploaded Project refs, publication/version digests, current
   normalizer/scorer, release/source/lock/model/Gateway/debug/runtime pins and
   capacity. Commit the safe actual freeze locally before first held-out dispatch. The
   latest direct user instruction forbids an origin push.
6. Run the existing bounded external consumer pattern: at most12active members,
   native submit/receipt reconciliation, wait terminal+released+native usage,
   fetch exact output/diagnostics, score, ingest Result/Assessment, explicitly
   select hashes, finalize and wait current comparison. No native Result is
   auto-created in external mode; do not wait for a nonexistent record.
7. Export all40outcomes and independent activation/trace/usage views. Report
   every exclusion and any not-submitted member. Keep original R6/R7/pilot/current
   research selections unchanged. Restore only owned temporary debug settings
   after release and record final commit/push/merge status.

The execution consumer and actual native registration/freeze belong to
V507-002 after the prerequisite campaign. Preparation does not start a watcher,
automation, publish a campaign or consume model tokens.

The current consumer uses protocol/scorer v10, study configurations@6 and Worker
policy@2. `freeze_native.py --folder <new-private-directory> --token-file
<demo-token-file> --trace-directory <existing-receiver-epoch> --release-file
<demo/current/manifest.json> --routes-file <demo/run/network-routes.json>` performs
metadata writes only, after fresh candidate development/debug proof. It refuses a busy
stand and retains preparation intent before registration; the release path must
follow `current`, so a subsequent deployment cannot silently retain old pins.
Commit its `safe-freeze.json` locally before `live.py --manifest
<new-private-directory>/manifest.json`. The safe projection contains release
identities and a digest of the private operational manifest, not its historical
business-data inventory.

The live CLI builds the existing local OpenAPI validator before any admission,
uses it throughout collection, and removes its temporary executable on exit.
A validator preparation failure therefore submits no paid member; restarting
the same consumer rebuilds the same pinned deterministic source.

Portable `output.report@1` names a provider output capability. The native recipe
uses `output.artifact@1`, keeps the `report` role, and maps that role to the
Workflow's `result`. These are distinct contracts. The initial metadata-only
registration was rejected before experiment creation because its native recipe
incorrectly copied the portable capability. Retain that dataset revision and
request; the corrected revision and registration use new mutation keys.

The consumer persists admission before submission and retains exact collection,
Result, Assessment and selection intents before each keyed mutation. Resume the
same manifest/directory after a lost response; never create a replacement
experiment or change a retained assessment under an existing key. Native member
usage remains authoritative, including partial measures and unavailable cache.
After released terminal execution it waits up to30seconds for debug settlement;
later gaps remain incomplete. A committed checkpoint is identified by canonical
`operation.kind=context_compaction` and success, independently of exported span
names. Useful publication additionally requires matching exact builder bytes to
the materialized Run output. Finalize only after accepted work drains, then wait
for the native experiment to become finished/current and verify all selections.

## First actual development gate

The initial two development Runs are retained and released. Passthrough
publishes a domain-correct output but compacts after artifact writes, with no
later useful tool. Streamline was operator-cancelled without an observed
completed plan step; cleanup records a pending finalize join and preserved
exit70. The initiating waiting owner is unproven. All four Runtime owners
were restored idle on the same source. No main40registration or dispatch.
User follow-up2026-11-29: compaction was not needed at this volume; that is
not a defect. The actual gate is reliable ordinary Streamline completion and
trace delivery. V507-003 is archived; V507-004/V507-005 investigate/fix real
Planner behavior without a forced activation cohort.
See development analysis (`.local/docs/research/planner-worker-development-20261129.md`)
and [prerequisite V507-003](../../../tasks/done/v507-003-demonstrate-planner-worker-continuation.yml).
Original development intent/lock and native request keys remain exact; this
source package is still unfrozen for main execution. Do not relax the gate.

## Ordinary completion follow-up

The user clarified that nonactivation at this volume is not a defect. V507-003 is archived. Actual cloud2 Planner + local Worker Run `run_18cfd68a54dd4dd75b69c20416fddbf5` published the required valid result and released with Planner/Worker debug delivery after nullable finish, route and TLS retirement fixes. See `.local/docs/research/streamline-noncompletion-20261129.md`. Original development and all8diagnostic outcomes/cost remain separate; no forty-member result exists. Freeze current source/route/debug pins before the pending consumer and measurement.

## User-selected equal175k stress prerequisite

V507-007 prepares new immutable@2Templates/Workflows/WorkerPolicy and instruction
paths. The original model aliases,1Mwindow, output limits, temperature,64main
calls/128tool window, Planner policy and auxiliary policies stay unchanged.
The equal5MWorker cumulative budget allows repeated large prompts and counted
auxiliary work around the175kcontext boundary; it does not reset at checkpoints.
Streamline dispatches remain bounded by8 and Stage by3600seconds. This is an
agent-proposed evaluation budget, not a production-default recommendation.

Before formal freeze, at most4development Runs across at most2explicit revisions
must prove useful native continuation and valid publication for both arms. Keep
all failed attempts/cost and stop this gate honestly if it is not demonstrated.
Nominal175k equality does not imply identical byte projections: terminal summary
retains at most512KiB of transcript; compaction has its own owned history bounds.
The progress ledger must preserve completed judgments and the next line and any byte offset within it.
Actual prompt counters, activation, useful subsequent work and projection gaps
must be reported. Short-control nonactivation remains a valid observation.

Read the assigned source with `read_input`. Continue with `offset=nextOffset`
and, for split lines, `line_offset=nextLineOffset`. Store the exact input revision
and next position in the progress ledger. Coverage checks the SHA-256 of the
pinned bytes and the union of verified byte ranges from both readers across
invocations. Only reads of the exact source revision count.
Complete allowed native tool evidence proves the absence of target
mutations independently of full-input coverage. Missing/truncated evidence stays
unavailable. Stress trace collection explicitly allows128MiB/4096spans; the
existing validation pilot retains its16MiB default. Native content previews still
have their existing hard bounds; the evaluator does not pretend previews are
complete model transcripts.

### Development revision1 fixture correction

The first equal175k development pair was cancelled and released during an
independent source/oracle review: an authorization fixture's repository already
bound tenant, so missing policy alone did not support its cross-tenant claim.
These two outcomes remain invalid preparation overhead, never formal quality
samples or favorable replacements. Native costs remain partial after cancellation.
The revised source uses a globally keyed read for authorization hypotheses;
independent AST truth also recognizes a real repository tenant guard, including
when policy source is absent. A regression injects that defense and rejects the
old false-positive oracle. Published@2config bytes and models are unchanged.
The second disjoint development revision is the final permitted pilot pair.

### Supported ledger formats

V507-008 introduces symmetric@3Workflows/Templates and a shared instruction.
Only the progress contract is widened to text/plain or application/json. The
required result remains JSON-only, and every selected ref still receives exact
RunScope and media validation. WorkerModelPolicy@2 and all175k/model/budget pins
stay unchanged. No same-Worker repair is enabled. Both R2content reports passed;
B's optional-JSON ledger prevented Stage acceptance and remains failed. The
product's proposed early feedback is a separate pending decision.

## Stress debug delivery profile

`debug-profile.json` and `debug-runtime-config.json` describe a task-owned
Runtime label for the next development gate and held-out matrix. Worker
export uses1MiB batches and the existing10second flush range; Planner uses
its native exporter settings (RCF-R100 makes `export` Worker-only). The
combined demo release selects30second finalization/abort, preserving the
Runtime host's half-budget rule. Inference and Stage timeouts are unchanged.

The existing receiver process runs the tracked `receiver.py` on the mesh
and loopback16006 listeners with one shared spool/admission owner. Existing
reverse SSH return transports expose loopback16006 on remote Runtime hosts;
local exporters use loopback directly. This avoids sending local debug data
through the cloud relay and back over the same constrained uplink. The old
Runtime label and old trace epoch/gap markers remain unchanged. A new private
epoch admits at most128MiB and4096spans per Run,6GiB total and32concurrent
receives. Acknowledgement follows durable spool; optional Phoenix forwarding
has a separate outcome. Receiver diagnostics contain only safe request IDs,
phases, byte counts and status. Verify eight real native exporters on actual
local/remote paths, without model calls, before accepting this prerequisite.

User decision2026-11-29 supersedes the earlier repair-off condition: complete
V507-009 early result-contract feedback and deploy it before the updated40.
The final freeze records that product behavior and its complete correction
cost. Historical R1/R2 outcomes, costs and configuration pins stay exact.

The zero-model capacity proof delivered256/256spans from eight native
exporters:32 ×128KiB spans each at one span/second, then the ordinary tail
flush and adapter close. All counters stayed loss-free. Both4MiB burst
experiments exceeded the10second tail on cloudru2 and remain failed overload
observations. Direct public SSH was slower; the existing cloudru1 jump was
restored with native SSH compression. This profile does not guarantee full
flush of an arbitrary large backlog. The next live development pair must
prove actual matching delivery before formal dispatch; native loss or any
collector gap remains visible and invalidates complete coverage.

## Accepted feedback development gate

V507-011completed on the same demo source643074ef267f, integrated main
8c7b43e0, with new@3study identities and the task-owned debug profile. Both
Runs succeeded, published exact schema-valid JSON and released. Actual
summary→remaining dispatch and checkpoint→useful continuation are proven,
with matching delivered Planner/Worker traces and complete tool observations.
Streamline passed content checks; Passthrough covered all32actual flows but
added one nonexistent33rd flow, failing coverage/provenance. That quality
failure remains exact and is not replaced. A quality comparison must not be
conditioned on the development candidate answering every private predicate
correctly. The operational gate requires valid execution/output contract and
observable continuation; content remains the measured dependent variable.

The pair used3,880,692known tokens and USD0.370683314reported, complete.
The separate summarizer contribution is added once to direct Stage metrics;
other phase views are not added again. Ordinary cache aggregates are
unavailable, not zero. The original four stress pilots and all earlier
diagnostics remain separately retained. No further development Run is allowed
under the exhausted original/followup allowances.

The current native OTLP allowlist names its successful compaction operation
`contractor.worker.error`; the retained `operation.kind=context_compaction`
and post-commit success status identify it. Analysis uses that canonical
operation attribute directly. It does not treat a missing trace as zero or
introduce a legacy reader. Runtime OTLP adapter owns the naming defect; revisit
before name-based dashboards or measurements. Publication materializes a
separate `outputs/result` revision: a bounded exact read verifies bytes match
the post-boundary `builder/result`, rather than equating their identities.

The formal source is now protocol-v5/scorer@5, still40members, seed503001,
five repetitions, concurrency12, equal175kboundaries, same models and@3study
configs. V507-002must finish/test the actual native consumer, register/freeze
new immutable identities and commit the safe freeze locally before dispatch.
No formal member has been submitted and no origin push is allowed.

## Unpublished v6 candidate (2026-11-30)

The executed v5 protocol/lock and every @1–@3 config remain immutable in history.
New @4 Workflows/Templates use document@1 equally in both arms, with one shared
length/empty-response recovery per logical invocation, inside existing budgets.
It does not renew after compaction; terminal summary ends the invocation. A fresh
ordinary Worker dispatch has its own bounded budget and all calls remain in Run
usage. Models, sampling,175k threshold and40-member denominator are unchanged.
Worker and Planner instructions now carry exact multi-namespace reads, compact
coverage/negative-evidence ledgers and bounded remaining-work guidance.

This is an untested live candidate, not a repaired historical result. Fresh demo
development/debug/release evidence is required before any repeated series.

Future v6 native comparisons require the source/tasks pins that the external
registration actually produces. Before dispatch the consumer checks the accepted
shared check ID, scorer ID, digest and required flag exactly (no extra parameters
or substituted check). The portable plan still requires equal scorer pins. The
historical v5 twenty pins-unverified pairs remain inconclusive; this change does
not reinterpret their native verdicts.

The v6 freezer requires `--routes-file` pointing to the existing demo's supervised
SSH route/probe configuration. Its exact semantic pin is retained in the manifest.
The consumer checks bounded route readiness before each admission batch. Failure
sets route_unavailable, stops new submissions and still collects/releases admitted
work; all not-submitted members remain visible. It never restarts the stand itself.

## New execution after V520 (user2026-11-30)

V521-002 uses fresh protocol-derived Project, dataset and registration keys,
retaining them for retries. The two development Runs precede40formal members
with debug and concurrency12. Role budgets, case bytes and scoring rules stay
exactly as in R20; production feedback/instructions change in both arms. The
operator-only route probe has a30s joined budget; individual requests stay
bounded. Server/Runtime source remains the deployed ab9adb3459e8 revision.
Do not change or reuse R20 results or keys; no origin push.


## Campaign trace capacity — 2026-12-11

The current receiver requires explicit `--run-budget`, `--spool-byte-budget` and
`--file-budget`; there is no implicit shared256-Run admission ceiling. Historical
locks and spools above remain historical evidence, not readiness for a new study.
Use a campaign-owned inventory and derive its cardinality from every planned
formal/qualification Run plus a declared reserve. Per-request16MiB, per-Run128MiB
and4096-span bounds retain their existing owner. `GET /healthz` reports content-free
identity, declared budgets, durable counters, remaining capacity and gap status;
optional viewer forwarding is separate from durable acceptance. Recovered admitted
evidence is preserved at capacity, and a recorded gap stays visible.

The long source-cycle restart reserves8×60 formal +2×7 qualification Runs and an
explicit50-Run reserve (10% rounded up). The corresponding byte/file budgets
cover the declared per-Run maximum; preflight verifies free disk and remaining
capacity before model work. Wrong inventory, drifted budgets, a recorded gap or
lost delivery closes further native dispatch; in-flight work and all costs remain
in the denominator. This maintenance does not resume or refreeze the historical
Planner/Worker matrix. Its current preparation lock already differs from three
base files before this change; future use requires its own new preparation.
