# Scheduler

Requirement prefix: `SCH` · [Specification index](../README.md)

## Purpose and scope

This document owns the Workflow Scheduler and the durable boundary around one
Stage attempt, the `StageExecution`: its identity, lifecycle and terminal facts
(`StageResult` and `StageTermination`), the StageContext snapshot, preparation
and capacity deferral, the `finalizing` and `aborting` paths, Workflow
progression through transition decisions, retry and escalation, terminal
allocation release and its recovery, Server-side recovery, the
model-availability recovery gate, durable Run claims and execution lanes, the
deployment-wide model and tool limits and the owner queue pause gate. Planner decides when
its strategy has finished; Workflow Scheduler remains the only component that
commits durable StageExecution state.

It leaves to other documents:

- Workflow definitions, namely Stages, `entryStage`, transition actions and
  their schema, the retry `maxAttempts` count, artifact slots, bindings and
  `workflowOutputs` validation: [Workflows](../configuration/workflows.md).
- ExecutionConfig layering, including the escalation layer that Run
  initialization resolves: [AgentTemplates](../configuration/agent-templates.md).
- RuntimeSettings, runtime labels and credentials:
  [Runtime configuration](../configuration/runtime-config.md).
- The WorkflowRun resource and its states, Run initialization and admission,
  the `waiting` state, Run failure and its error, cancellation and manual
  continuation of a failed Run: [Runs](runs.md).
- Runtime Agent registration and principals, the confirmed control lease,
  capability-aware placement, atomic Stage allocation, the finalize and abort
  control commands and two-phase allocation release:
  [Control Plane](control-plane.md); the Runtime side of an allocation:
  [Runtime Agent](runtime-agent.md).
- Planner strategies, completion semantics, `finish`, Planner Sessions and
  Planner budgets: [Planners](planners.md); the Worker model boundary and
  Worker budgets: [Worker](worker.md).
- Exact result-ref verification, the write fence and Workflow output binding
  to `outputs/<output slot>`: [Artifact store](../artifacts/artifact-store.md).
- The global Queue read model: [Projects](../artifacts/projects.md); the Runs
  surface, Run hard deletion and Project deletion:
  [Retention and deletion](../artifacts/retention-and-deletion.md).
- The concurrency setting resource, its range, default, rationale and API, the
  supported deployment topology and process timeout settings:
  [Operations](../operations/operations.md).
- Execution report shapes, report identity binding and telemetry:
  [Observability](../platform/observability.md).
- Agent Skill pinning at Run initialization: [Skills](../tools/skills.md);
  the scan-planning journal fenced by the Scheduler claim:
  [Scanners](../tools/scanners.md).
- Shared registries: [limits](../platform/limits.md),
  [errors](../platform/errors.md),
  [failure model](../platform/failure-model.md) and
  [lifecycle](../platform/lifecycle.md).

## Concepts

Terms are defined once in the [glossary](../glossary.md); the ones this
document owns are:

| Term | Meaning here |
| --- | --- |
| Workflow Scheduler | The Server component that claims WorkflowRuns and creates, progresses and durably records their StageExecutions; "Scheduler" for short. |
| StageExecution | One attempt to execute one Stage, a reusable named node of a Workflow definition, in one WorkflowRun. There is no additional `StageAttempt` entity. |
| StageContext | The immutable snapshot of parameters, pinned artifact revisions, explicit optional absences and any summary continuation for one StageExecution. |
| Candidate | The StageResult returned by a Planner or Server operation for Scheduler validation and storage. |
| StageResult | The normalized semantic result of a Stage executor, with `StageOutcome` `succeeded` or `failed`. |
| StageTermination | The durable Scheduler decision that an execution ends without an accepted semantic result, producing `cancelled` or `interrupted`. |
| Transition decision | The immutable record, keyed by the source `stage_execution_id`, of the Workflow progression chosen for one Stage outcome. |
| Finalization | The bounded path from a durable candidate to acceptance, including drain and report collection for any allocations. |
| Abort | The bounded `aborting` path for Scheduler-owned cancellation or interruption, identified by `abort_id`. |
| Capacity deferral | Keeping a StageExecution `preparing`, with no slot reserved, while compatible Runtime capacity is missing. |
| Run claim | The durable PostgreSQL claim through which one execution lane owns one WorkflowRun. |
| Execution lane | One Scheduler loop that holds at most one Run claim while it performs one bounded progression attempt. |
| Lane class | The pool, `model` or `tool`, whose execution lanes progress a Run's next StageExecution; `tool` for a Stage that calls no model (SCH-R175). |
| Maintenance loop | A bounded, dedicated loop for safety and recovery maintenance that consumes no execution lane. |
| Owner queue pause | The owner-scoped durable admission gate stored as `OwnerQueueControl`. |
| Terminal release recovery | Recovery that retries the incomplete allocation releases of terminal StageExecutions. |
| Recovery gate | Persisted model-availability state for one owner, resolved gateway digest, model, credential identity and model HTTP proxy route. |

The write fence is defined in [Artifact store](../artifacts/artifact-store.md);
`modelLimits` and `maxConcurrentToolRuns` as stored settings in
[Operations](../operations/operations.md).

## Model

### StageExecution lifecycle

```mermaid
stateDiagram-v2
    [*] --> preparing: StageExecution created, StageContext pinned
    preparing --> running: Planner ready or Server operation admitted
    preparing --> aborting: preparation failure or Scheduler-owned cancellation or interruption
    running --> finalizing: durable candidate (wins compare-and-set from running)
    running --> aborting: Scheduler-owned cancellation or interruption (wins compare-and-set from running)
    finalizing --> succeeded: accepted StageResult
    finalizing --> failed: accepted StageResult
    aborting --> cancelled: StageTermination
    aborting --> interrupted: StageTermination
    succeeded --> [*]
    failed --> [*]
    cancelled --> [*]
    interrupted --> [*]
```

| State | Meaning |
| --- | --- |
| `preparing` | Scheduler pins the StageContext. For a Planner Stage it uses the stored template selections and prepares the required allocations. |
| `running` | The selected Planner invocation or Server operation is executing. |
| `finalizing` | The executor has returned and its candidate plus exact artifact versions are durable; any Runtime allocations are draining and reports are collected. |
| `aborting` | Scheduler has durably rejected semantic completion, stored the StageTermination and fenced further work; cancellation and drain are bounded by the recorded abort deadline. |
| `succeeded`, `failed` | Terminal; contain an accepted StageResult. |
| `cancelled`, `interrupted` | Terminal; contain a StageTermination. |

### Terminal facts

`StageResult` and `StageTermination` represent different terminal facts:

- A Planner or Server operation returns a candidate `StageResult`. Acceptance
  produces terminal execution state `succeeded` or `failed` and may reference
  exact result artifacts. `StageOutcome` is `succeeded` or `failed`.
- `StageTermination` is a durable Scheduler decision that execution must end
  without an accepted semantic result; when it is recorded and what it produces
  is stated in SCH-R41.

The Server stores a StageResult as
[`StageContentResult`](../../../internal/stageresult/stage_result.go).
It is internal to Server. The private Worker response uses
[`WorkerCompletion`](worker.md).

| Stored field | Contract |
| --- | --- |
| `apiVersion` | Required Contractor API version. |
| `outcome` | `succeeded` or `failed`. |
| `summary` | Required non-blank text bounded by [WRK-R37](worker.md). |
| `artifacts` | Required map from Stage result names to exact revision-bearing refs. It can be empty. |
| `error` | Required on failure and forbidden on success. A StageError (`TerminationError` in Go) contains `code`, `message` and `retryable`. |
| `summarized` | True only for a trusted, non-retryable `worker_summarized` failure (SCH-R171). |
| `summaryArtifact` | Exact ref attached when Scheduler saves that summary (SCH-R171). |

A [StageTermination](../../../internal/runstore/stage_types.go) records
`outcome` (`cancelled` or `interrupted`), `code`, `message`, `retryable`,
`phase` (`preparing` or `running`) and `occurredAt`.

### Owner queue control

```text
OwnerQueueControl
  owner_id       primary key, derived from authentication
  paused         boolean
  revision       opaque concurrency token
  updated_at
```

### Execution lanes

```mermaid
flowchart TD
    A[ordinary Run creation] --> Q[ordinary WorkflowRun queue]
    B[Project Run creation] --> Q
    C[Audit child Run creation] --> Q
    Q --> K{lane class of the next StageExecution}
    K -->|model| M[model lanes]
    K -->|tool| T[tool lanes]
    M -->|reserve all distinct model profiles together| P[Runtime Agent placement/capacity]
    T -->|bounded by maxConcurrentToolRuns| E{Stage executor}
    E -->|Model-free Planner with tool Workers| P
    E -->|Server operation| O[Execute directly on Server]
```

## Requirements

### Scheduler authority

**SCH-R1.** The durable outer unit of execution is the `StageExecution`: one
attempt with at most one Planner invocation and exactly one terminal
`StageResult` or `StageTermination` (LIM-SCH-2, LIM-SCH-4). The execution model has no Server-side
Task DAG in addition to the Workflow; Planner may keep a private plan, but
Planner subtasks, Router selections and A2A Task IDs never become additional
Workflow Stages.

**SCH-R2.** Workflow Scheduler is the only component that commits durable
StageExecution state. Planner strategy determines when its invocation is
semantically complete ([Planners](planners.md)); Planner returns a candidate
StageResult and never writes RunStore or updates StageExecution storage.

Rationale: this separation keeps Planner strategies independent of RunStore
and gives cancellation, recovery and result acceptance one durable writer.

**SCH-R3.** Workflow Scheduler owns the durable transition and any configured
retry or escalation. The Planner cannot request escalation, advance or rewrite
the Workflow graph, and no Planner tool can select escalation.

**SCH-R4.** Workflow Scheduler never chooses physical placement; placement
belongs to the Control Plane ([Control Plane](control-plane.md)). Planner never
chooses, observes or changes physical placement.

**SCH-R167.** A Run's Workflow snapshot is immutable, so the Scheduler decodes
and validates it ([CAT-R35, CAT-R76](../configuration/catalog.md)) once per Run
and snapshot digest and reuses the validated snapshot on later steps of that
Run. The reuse is keyed by the Run identity, the Workflow identity and schema
version the Run records and the SHA-256 digest of the stored snapshot text; any
difference decodes and validates the snapshot again, and a snapshot that fails
validation is never kept. Every step works on its own copy. Terminal processing and recovery use
this exact snapshot for [Project material eligibility](../artifacts/projects.md)
(PRJ-R52) after checking and freezing all required Run outputs. The Scheduler keeps
at most LIM-SCH-16 decoded snapshots and evicts the least recently used Run, so
an evicted Run is decoded again on its next step.

### StageExecution identity and scope

**SCH-R5.** Each StageExecution records at least:

- its `stage_execution_id`, `run_id` and stable Stage name;
- an attempt number for that stable Stage name within the Run and an optional
  `previous_execution_id`;
- a reference to the WorkflowRun's exact validated snapshot and the selected
  Stage specification within it;
- its StageContext pins (SCH-R15);
- exact AgentTemplate and WorkerRuntime refs plus Runtime Agent process
  identities for participants that were prepared;
- globally unique allocation IDs and, when Planner started, its invocation and
  session IDs;
- lifecycle timestamps, one terminal outcome (LIM-SCH-4), separate
  StageMetrics and any accepted exact artifact versions.

**SCH-R6.** Exact AgentTemplate refs, Run-pinned Agent Skill refs and
digests, WorkerRuntime refs, Runtime Agent process identities and allocation
IDs are recorded with the StageExecution for provenance; they are not
duplicated inside presentation content.

**SCH-R7.** Allocation provenance records the exact AgentTemplate,
WorkerRuntimeRef, allocation ID and Runtime Agent process identity. It includes
applicable Run-pinned Agent Skill artifact refs and digests, effective
ModelPolicy, LLMGatewayConfig and non-secret credential refs. It never records ephemeral access material or
secret-bearing RuntimeSettings values.

**SCH-R8.** One StageExecution owns at most one root Planner instance, one
Planner invocation and one durable Contractor Planner Session (LIM-SCH-2). An
ADK-backed strategy also owns one live in-memory ADK conversation bound to that
Session in its Planner allocation. Deterministic strategies have no ADK
conversation. Server operations have no Planner instance, invocation or Session.

**SCH-R9.** For a Planner Stage, Workflow Scheduler creates the Planner
instance, invocation and Session only after preparation succeeds and the
fixed allocation set is ready. They are required from `running` onward
on the normal result path.

**SCH-R10.** An allocation lives through Planner invocation and finalization
and may serve multiple sequential A2A Tasks while running. A Worker handles at
most one Task at a time ([LIM-CTL-6](../platform/limits.md)); different
prepared Workers can execute concurrently in separate slots, including on
the same process. A Runtime Planner executor has its own slot (CTL-R174).

**SCH-R11.** Retry and escalation never reopen a StageExecution. Each creates a
new StageExecution for the same Stage with the next attempt number and a
`previous_execution_id` pointing to the prior attempt. A Planner Stage
receives new allocations, a new Planner instance and a new Planner Session
after successful preparation. An ADK-backed strategy starts a new live
conversation. Server operations run under SCH-R183.

**SCH-R12.** Cross-attempt state is explicit. A retry may receive Workflow
context, accepted prior results and Run-scoped artifact refs selected by
Workflow policy. It never inherits the previous attempt's pinned context
implicitly, nor the previous Planner's framework-private state or subtask plan.
Summary continuation explicitly copies the original exact context under
SCH-R173; retries and manual resumptions of that continuation preserve those
pins.

### Normal execution sequence

**SCH-R13.** Scheduler selects the executor from the pinned Stage. A direct
[Server operation](server-operations.md) follows SCH-R183. For a Planner
Stage, Scheduler owns the following sequence:

1. resolve and durably pin the StageContext artifact snapshot;
2. load and verify every exact AgentTemplate dependency of the selected Stage;
3. ask Control Plane to resolve pinned Run-selected Runtime labels plus
   candidate Agent Runtime labels, capability-match the resulting adapter
   requirements and reserve the complete set of compatible slots atomically.
   Prepare all Worker allocations and, for Streamline or Router, the separate
   Planner allocation ([CTL-R174](control-plane.md));
4. construct one Planner through the selected `PlannerFactory`;
5. invoke the Planner once with the fixed prepared Worker set;
6. validate and durably record the candidate `StageResult` plus exact
   referenced artifact versions, entering `finalizing`;
7. ask Control Plane to drain the allocations and collect execution and
   runtime reports;
8. atomically persist the terminal result and, only while the Run is still
   `running`, apply any declared Workflow output mapping and progression;
9. release every Stage allocation.

The Control Plane side of steps 3, 7 and 9, including the private finalize
command, is specified in [Control Plane](control-plane.md).

**SCH-R14.** Infrastructure preparation completes before Planner starts.
Planner is not invoked when required context cannot be resolved or any required
allocation fails to become ready, and Workflow Scheduler never receives a
partial WorkerHandle map or Planner subagent set.

### StageContext snapshot

**SCH-R15.** Workflow artifact references are logical and contain no revision.
Before dispatch, Scheduler pins the parameters and artifact bindings in
the immutable `StageContext`. Each present binding records its exact current
RunScope revision ([ART-R81](../artifacts/artifact-store.md)). A missing
optional binding retains its alias with a nil ref in the snapshot and
[Planner context](../../../internal/scheduler/planner_invocation.go).
The [Server operation call](../../../internal/scheduler/server_operation.go)
includes only present artifacts. For [SOP-R38](server-operations.md), only
the entry Stage receives the `collected` parameter. Omit it from every later
StageContext at creation and require the same projection on recovery.
Preserve all other parameters. Summary continuations follow SCH-R173.

**SCH-R16.** When a Stage declares a workspace, each Worker allocation
receives its own projection using the exact StageContext refs
([Workspace](../tools/workspace.md)). The Runtime Planner allocation
receives no workspace ([CTL-R174](control-plane.md)).

**SCH-R17.** A missing required binding is detected before allocation and
enters the preparation abort path with
`StageTermination(outcome="interrupted", code="context_artifact_missing", retryable=false, phase="preparing")`,
a non-retryable `interrupted` StageTermination, without allocating a Worker or
creating a Planner or Planner Session (FAIL-SCH-3).

**SCH-R18.** The StageContext snapshot is immutable: writes during the attempt
may advance logical bindings but cannot change the exact refs already present
in its StageContext ([ART-R82](../artifacts/artifact-store.md)).

**SCH-R161.** A retry is a new StageExecution and resolves and pins a fresh
StageContext snapshot, so it may deliberately observe bindings advanced, and
artifacts committed, by the previous attempt.

`context.artifacts` is data dependency and provenance, not an authorization
allowlist: Worker access remains governed by its allocation-bound RunScope
tools and grants ([ART-R83](../artifacts/artifact-store.md)). For
[WSP-R181](../tools/workspace.md) the allocation projects only the selected
materials and requires the restricted tool selection.

### Preparation and capacity

**SCH-R199.** Before model admission and slot reservation for a new
Stage with an explicit sandbox environment, ask Control Plane for image
readiness ([CTL-R185](control-plane.md)). Yield the claim while an image is
pending. Waiting creates no placement hold, model grant, Stage admission
timestamp or allocation. Keep all existing active Run deadlines. A fetch
wait expires ten monotonic minutes after the first published demand.
Polling, a paused owner queue, another Run reclaiming a pin and Runtime
replacement preserve that deadline. Failed or denied
images interrupt preparation with `allocation_preparation_failed` and a safe
cause, without automatic Stage retry. Configuration rejection remains
SCH-R187. After readiness, reapply ordinary placement and admission.

**SCH-R19.** Temporary lack of sufficient compatible capacity is not a Stage
failure. When Control Plane reports insufficient compatible capacity ([Control
Plane](control-plane.md)), the StageExecution remains `preparing`, no slot is
reserved and Workflow Scheduler retries with bounded backoff until capacity
appears, the execution deadline expires or cancellation is requested
(FAIL-SCH-1). This covers both busy compatible agents and an environment
capability that is not yet represented in the live fleet.

**SCH-R187.** When Control Plane reports the all-candidate configuration
rejection of [CTL-R179](control-plane.md), Scheduler ends preparation through
the existing abort path with an interrupted StageTermination,
`code="worker_execution_config_unavailable"`, `retryable=false` and
`phase="preparing"`. The safe message states that live compatible Runtime
Agents reject the selected Worker configuration. The rejection allocates no
Worker and invokes no Planner/model; it applies before admission as well as
during preparation. It consumes no additional Workflow attempt implicitly.
Ordinary absent/busy capacity continues under SCH-R19; no separate queue
deadline or lease is introduced.

**SCH-R20.** Capacity backoff while preparing one attempt is an infrastructure
concern and does not consume another Workflow attempt.

**SCH-R176.** On a Runtime Agent that both lane pools can use, a `model`
Stage comes first. Every placement request of a StageExecution carries its
lane class (SCH-R175), and Control Plane keeps the Agents that a `model`
Stage waiting for allocated capacity could use away from `tool` placement
([CTL-R155](control-plane.md)). A waiting Stage retries placement whenever a
free `model` lane claims it again (SCH-R122, SCH-R123), which with a free lane
and no other runnable work happens at every Scheduler poll, and each failed
attempt extends the hold. A Stage that
stops waiting, because it is placed, cancelled, aborted, past its deadline,
paused by its owner's queue, denied by a blocked model route or left without
a free `model` lane, stops extending it, and the hold lapses within the hold
window (LIM-CTL-10). The rule delays only the placement of new `tool` Stages:
running `tool` Stages, their cancellation, finalization, release and recovery
are unaffected. A `tool` Stage that finds no unheld compatible Agent waits as
SCH-R19 describes, and its own deadline still applies; a `tool` Stage that
fits an Agent no waiting `model` Stage can use, such as a dedicated scan
Agent, is placed as usual.

Accepted risk: scans send active traffic, and per-job rate limits such as the
standalone ffuf `rate` (LIM-SCN-28) or controlled allocation HTTP limits do not
combine across parallel jobs, so parallel `tool` Stages that scan one target
multiply its load. No per-target limit is
enforced; the bound is `maxConcurrentToolRuns` (default 2), which also paces
an Audit's scan roles (AUX-R3). Reopen when that default is raised above 4 or
when scans may target fragile or production systems; the fix then is a
per-host concurrency limit at tool placement, not an AuditProfile setting
(SCH-R142).

Stage admission, `admitted_at` and when the Stage wall-clock budget starts are
specified in [RUN-R28](runs.md).

**SCH-R22.** A preparation failure before Planner start still produces a
durable execution outcome: a non-capacity preparation failure records a
`StageTermination` and never synthesizes a Planner, Planner Session or
StageResult.

**SCH-R23.** Once all required slots have been atomically reserved, an
initialization failure, timeout or incompatible Agent Card makes Control Plane
drain and release the whole batch, including Runtime Agents that became ready
([Control Plane](control-plane.md)). Workflow Scheduler receives no partial map
and moves the StageExecution through `aborting` with an `interrupted`
StageTermination whose code and cause-specific retryability follow SCH-R184. When the batch
is cleared or the abort deadline expires, the execution becomes terminal and
Workflow policy decides whether to create a new attempt (FAIL-SCH-2).

**SCH-R24.** Allocations already prepared before a later preparation failure
are released before Workflow Scheduler applies the Workflow's declared Stage
failure or retry policy.

### Candidate results

**SCH-R25.** A normally completed Planner invocation or Server operation
returns one candidate [StageResult](#terminal-facts).

**SCH-R26.** A successful candidate has no `error` and satisfies the Stage's
required artifact contract.

**SCH-R27.** A failed candidate has an `error`; failed results may retain
useful partial content or artifacts.

**SCH-R28.** The required `summary` is bounded, non-blank text. It excludes
thoughts and function protocol ([WRK-R37](worker.md)).

**SCH-R29.** Large or durable output is an `ArtifactRef`, never inline content.

**SCH-R30.** Every result ref contains a revision and identifies the exact
version returned by the Planner or Server operation.

**SCH-R31.** Scheduler validates result refs in the current RunScope, never
directly in UserScope, and never replaces their revision with the current
binding.

**SCH-R32.** Every `artifacts` key is a Stage-local result name declared by the
Stage; Workflow output mappings select results by that name rather than by
list position or by parsing an ArtifactRef.

**SCH-R33.** Metrics are not part of StageResult and cannot change its outcome.

**SCH-R34.** The [StageResult](#terminal-facts) stores the summary as
a string. Framework-specific message objects and structured ADK parts
stay behind the executor boundary.

**SCH-R35.** Workflow Scheduler applies the common `StageResult` bounds
([WRK-R37](worker.md)) to candidates from either executor and stores a valid one
unchanged while entering `finalizing`; RunStore rejects, rather than repairs,
a candidate that fails them. It may replace an invalid claimed success with a
failed `result_contract_violation`. Final report collection may update
StageMetrics but never rewrites this semantic result.

**SCH-R177.** When its revalidation cannot confirm a result artifact or the
saved summary artifact of a candidate, Workflow Scheduler classifies the
failure as the Planners do ([PLN-R118](planners.md)) and ends the Stage through
bounded `aborting` with an interrupted StageTermination. A rejected exact
reference — malformed, naming no revision the RunScope holds, or answered with
metadata of another revision — records the non-retryable
`result_contract_violation`, like every other contract violation of the
candidate. A failure that leaves the reference unverified, such as an
unavailable store, records the retryable `result_verification_unavailable`.
Result artifacts are verified in result-name order, so the same candidate
always ends with the same code. The StageContext pins of the next
StageExecution are checked with the same classification when a progression
commits: a rejected pin is durable state the Scheduler cannot progress
(SCH-R102).

**SCH-R36.** Scheduler-driven cancellation or interruption is never represented
as a StageResult; it uses the distinct `StageTermination` contract.

Rationale: this keeps a preparation failure, a lost Worker or an external
cancellation from looking like a semantic Planner decision.

**SCH-R37.** Scheduler records an `interrupted` StageTermination when an
exception escapes the Planner invocation, when the Planner is exhausted before
a valid `finish`, or when the active Server or Planner is lost before any
candidate is durable (FAIL-SCH-4). The Planner-side mapping of handled
exceptions and expected Worker failures into failed candidates is specified in
[Planners](planners.md).

**SCH-R38.** When a Planner exhausts a hard
model-call/token/Worker-call/deadline budget without a valid terminal tool,
Scheduler records the stable budget error as a retryable, running-phase
interrupted StageTermination through bounded `aborting`, without awaiting
outstanding A2A Tasks.

**SCH-R39.** When `PassthroughPlanner` returns the non-retryable
`worker_input_required` or `worker_auth_required` error for an A2A
`INPUT_REQUIRED` or `AUTH_REQUIRED` state ([Planners](planners.md)), Scheduler
interrupts the Stage and applies `on.interrupted`.

### StageTermination

**SCH-R40.** A StageTermination `code` is stable and machine-readable and its
`message` is diagnostic. `retryable` is an input to Workflow policy, not an
instruction to reopen or automatically retry the same StageExecution.

**SCH-R41.** A StageTermination is recorded when the execution enters
`aborting`, produces terminal state `cancelled` or `interrupted`, and never
publishes declared outputs.

### Lifecycle and cardinalities

**SCH-R42.** The minimum StageExecution lifecycle is
`preparing -> running -> finalizing -> succeeded | failed` and
`preparing | running -> aborting -> cancelled | interrupted`, with the state
meanings given in [StageExecution lifecycle](#stageexecution-lifecycle).

**SCH-R43.** The cardinalities of a Planner StageExecution depend on its
lifecycle state; Server operations instead follow SCH-R183:

- before Planner starts, Planner invocation, Planner Session, StageResult and
  StageTermination may all be absent;
- `running` and normal `finalizing` require exactly one Planner invocation and
  one Planner Session (LIM-SCH-2);
- `aborting` requires exactly one StageTermination and no accepted
  StageResult (LIM-SCH-14); Planner invocation and Session may be absent when
  abort began during preparation;
- `succeeded` and `failed` require exactly one accepted StageResult and no
  StageTermination (LIM-SCH-4);
- `cancelled` and `interrupted` require exactly one StageTermination and no
  accepted StageResult (LIM-SCH-4); Planner invocation and Session are absent
  when termination happened during preparation and present when Planner had
  already started.

**SCH-R183.** For a Server operation selected under WFL-R89, Scheduler uses
the ordinary Stage states and Run claim. The Stage allowance starts at
`admittedAt` and follows SCH-R186, including an explicit Workflow timeout. No
Planner session/invocation/start timestamp or allocation exists in any state.
`running`, `finalizing`, `succeeded` and `failed` require admission. Candidate,
accepted result, finalization/abort identity, termination phase and terminal
marker retain their common state invariants. Recovery of `running` dispatches
the same operation directly, without Planner session recovery. Finalization
validates exact declared output bindings and media types and performs ordinary
output binding/freezing and progression. Domain writes fence Run/Stage/claim
ownership in their transaction; no operation work survives cancellation return.
See [Server operations](server-operations.md) for call/replay ownership.

**SCH-R44.** Every terminal StageExecution contains exactly one of an accepted
`StageResult` or a `StageTermination`, never both (LIM-SCH-4). A StageResult
belongs to the selected executor completion; a StageTermination belongs to
Scheduler-controlled interruption or cancellation. A rejected or superseded
Planner candidate may be retained for audit but is not an accepted StageResult
(LIFE-SCH-1).

**SCH-R45.** Terminal states are immutable and a terminal StageExecution is
never rerun. Workflow Scheduler may apply the declared policy by creating
another StageExecution for retry or configured escalation (LIFE-SCH-1).

### Entering finalizing

**SCH-R46.** Before asking any Worker to stop, Workflow Scheduler atomically
records:

- the candidate StageResult, without assuming telemetry completeness;
- the exact committed versions or revisions referenced by that result;
- the Planner session identity and the available Planner report;
- a unique `finalization_id`, deadline and the allocation set to drain;
- the Server-side write fence that makes Artifact API writes from those
  allocations fail from this transition onward
  ([ART-R86](../artifacts/artifact-store.md)).

Scheduler verifies that `(RunScope, namespace, name, revision)` exists and
resolves to a retained immutable version, and locks that version for the same
transition. It never substitutes the current binding, even when that binding
has advanced since Planner selected the result
([ART-R84, ART-R85](../artifacts/artifact-store.md)).

**SCH-R47.** The candidate result and its exact referenced artifact versions
are durable before normal Worker drain begins; Workflow Scheduler persists the
candidate before stopping Workers, then accepts the terminal StageResult, then
releases allocations, except that, when Queue Pause defers next, retry or
escalation admission, drain and release may finish before acceptance
(SCH-R68).

**SCH-R48.** After the transition to `finalizing`, neither Planner nor Worker
may change the semantic result or its referenced artifact versions, and the
private Artifact API rejects new writes even if a stale Worker Task remains
active ([ART-R86, ART-R88](../artifacts/artifact-store.md)).

**SCH-R49.** Workflow Scheduler's bounded `finalizing` path stops any
Worker and Planner allocations and collects their reports. Scheduler-owned
cancellation or interruption uses the bounded `aborting` path.
Candidate delivery by the Planner is specified in [Planners](planners.md).

**SCH-R50.** Once `finalizing` is durable, the Stage result has won this
StageExecution race and a later cancellation cannot replace it with a
StageTermination. If Run `cancelling` committed first, the StageResult remains
valid for audit but cannot advance the Workflow or create Run `outputs/<slot>`
bindings ([ART-R91](../artifacts/artifact-store.md)).

**SCH-R51.** StageMetrics is a separate StageExecution field populated while
finalizing or aborting. It is not embedded into, or used to rewrite, the stored
StageResult or StageTermination, and missing telemetry never invalidates an
otherwise valid StageResult or StageTermination. Report shapes are specified in
[Observability](../platform/observability.md). Each report-persistence phase
rebuilds StageMetrics once, after its last report write: a completed Planner
invocation after its Planner report, so the metrics show the Planner while the
Stage finalizes or aborts; finalizing or aborting after the Planner placeholder
([OBS-R37](../platform/observability.md)) and every allocation report or
placeholder. A phase rebuilds when it recorded the Planner report or listed the
Stage's allocations, even if one allocation report write failed; a phase that
recorded nothing rebuilds nothing.

**SCH-R178.** Report persistence removes from a live allocation's report the
secret values of the RuntimeSettings that allocation was prepared with
([OBS-R30](../platform/observability.md)). The Scheduler keeps the values it
materialized for the Stage's Workers and Planner executor in process memory, only as
self-redacting values ([SEC-R88](../platform/security.md)), and the Stage's
report persistence in the same process redacts with exactly those values
instead of resolving and decrypting the pinned credentials again. Planner
telemetry takes its masking values from the same source before capture.
A missing entry for any current allocation disables that exporter. Delayed
export uses the values selected at creation even after release. The Scheduler
keeps the values from materialization, even if preparation then fails, until
terminal release begins or recovery selects the Stage for terminal release
(LIFE-SCH-6). The cache holds at most LIM-SCH-19 Stages. Beyond that the least
recently stored Stage is evicted. A Stage without kept values, after a Server
restart, an eviction or a recovery directly into `finalizing` or `aborting`,
resolves its pinned credentials again; when that resolution fails, the report
is redacted with the deployment secrets and whichever of the RuntimeSettings
and the Project HTTP target credential did resolve, and is still persisted
([OBS-R38](../platform/observability.md)). Nothing durable, logged or exported
carries the kept values: the kept store and each of its entries redact
themselves as a whole in formatted, JSON and log output. Decision: keeping the
values in memory replaces a second credential decryption per Stage without
adding a durable secret, and redacts what the Runtime Agent actually received
even if a credential changed after preparation. The alternative, resolving
again at report persistence, remains the restart path. Reopen this decision if
allocations can receive credentials after preparation, since the kept values
would then no longer cover them.

### Entering aborting

**SCH-R52.** `aborting` is the bounded path for external cancellation, loss of
a required participant, an unrecoverable Planner invocation error, or another
Scheduler-owned interruption. Workflow Scheduler atomically records:

- the StageTermination, including its origin phase and stable reason;
- a unique `abort_id`, the abort deadline and every allocation that must stop;
- the write fence for those allocations and the fact that no Planner
  candidate may now be accepted.

The StageTermination and its abort deadline are durable before abort drain
begins.

**SCH-R53.** The transition to `finalizing` and the transition to `aborting`
compete through one durable compare-and-set from `running`; only one may win
(FAIL-SCH-5). A Planner candidate arriving after `aborting` starts may be
retained for diagnostics but can never become the StageResult or replace a
durable StageTermination.

**SCH-R54.** After recording `aborting`, Scheduler cancels the in-process
Planner invocation and requests A2A Task cancellation best-effort (FAIL-SCH-6).
Neither a successful `CancelTask` response nor an observed terminal A2A Task is
required for progress. Control Plane drains the allocations through the
authoritative private control protocol.

**SCH-R55.** Abort uses a separate, idempotent private control command and
proceeds in this order:

1. Workflow Scheduler records `aborting`, the StageTermination, `abort_id` and
   deadline in RunStore;
2. Workflow Scheduler asks Control Plane to
   `abort(abort_id, allocations, deadline)`;
3. each Runtime Agent rejects new A2A Tasks and requests local Task
   cancellation;
4. in the same process, the Worker is destroyed, Toolsets are closed, adapters
   are flushed and bounded reports are built;
5. the Runtime Agent returns ExecutionReport plus RuntimeReport;
6. Workflow Scheduler commits the `cancelled` or `interrupted` terminal state;
7. Control Plane releases route, sandbox, lease and slot.

```mermaid
sequenceDiagram
    participant S as Workflow Scheduler
    participant DB as RunStore
    participant CP as Control Plane
    participant RA as Runtime Agent
    S->>DB: record aborting, StageTermination, abort_id and deadline
    S->>CP: abort(abort_id, allocations, deadline)
    CP->>RA: abort
    RA->>RA: reject new A2A Tasks, request local Task cancellation
    RA->>RA: destroy Worker, close Toolsets, flush adapters, build bounded reports
    RA-->>CP: ExecutionReport plus RuntimeReport
    CP-->>S: reports
    S->>DB: commit cancelled or interrupted terminal state
    S->>CP: release route, sandbox, lease and slot
```

**SCH-R56.** The abort command performs no semantic work and does not depend on
A2A `CancelTask` delivery. It is idempotent for `abort_id`; retries return the
cached report when available (FAIL-SCH-7).

**SCH-R57.** Scheduler waits no longer than the durable abort deadline. At that
deadline any allocation that has not confirmed shutdown is marked lost and
fenced, its reports are recorded as incomplete, and Scheduler deterministically
commits the terminal state named by the StageTermination (FAIL-SCH-7).

**SCH-R58.** An execution aborted during `preparing` follows the same contract.
If it has no Planner and no reserved allocations, `aborting` can complete
immediately after the durable transition.

**SCH-R59.** Finalization and abort cannot perform semantic work, model or tool
calls, or artifact mutations, and cannot wait indefinitely for A2A Task
cancellation. Neither A2A cancellation delivery nor terminal Task observation
can extend finalization or abort past its durable deadline.

### Terminal barrier

**SCH-R60.** Worker MemoryTools mutations use the allocation-grant write
fence. Planner mutations lock the active Run and Stage in the Artifact
transaction. Scheduler fences all grants before the durable `finalizing` or
`aborting` transition, and Planner calls finish synchronously before a
candidate. The full barrier ordering is
[MEM-R97](../tools/memory.md) and its `memory_forbidden` outcome is
[MEM-R63](../tools/memory.md); fence serialization with Artifact mutations is
[ART-R87](../artifacts/artifact-store.md).

**SCH-R61.** Neither Planner nor Worker memory content enters durable session
facts or execution telemetry.

Worker workspace export finishes before Scheduler observes terminal A2A state
and enters its write-fenced transition; the export rules are specified in
[Workspace](../tools/workspace.md).

### Operation budgets

Each individual Scheduler store call, including pool acquisition, reads,
artifact metadata and admission, has the Scheduler store-operation budget.
Those calls are bounded independently from the lane lifetime and the Runtime
prepare/release batches. The separate process budgets for HTTP requests, the
claim lease, stored terminal deadlines and Runtime batch preparation and
cleanup are specified in
[OPS-R15, OPS-R16](../operations/operations.md).

**SCH-R63.** Finalize and abort use the earlier of the caller deadline and the
stored terminal deadline; the cleanup setting imposes no further cap on those
phases (FAIL-SCH-8, FAIL-SCH-7).

**SCH-R64.** Recovery and repeated requests reuse the saved operation ID and
deadline, including after a restart or a process-setting change.

**SCH-R65.** Each release batch has one cleanup deadline and each prepare
batch one prepare deadline; the Scheduler store-operation budget caps neither.
Failed-prepare cleanup shares one deadline across abort and release, and a
failed release retains the allocation grant.

**SCH-R66.** Inner requests may end earlier, but cannot extend the enclosing
operation or relinquish unconfirmed resource ownership. Physical workspace
disposal applies these bounds ([Workspace](../tools/workspace.md)).

### Allocation release

**SCH-R67.** Workflow Scheduler releases a Stage's allocations only after
recording its terminal outcome: normally an allocation remains reserved through
draining or stopped state until the StageExecution becomes terminal, then
two-phase release begins ([Control Plane](control-plane.md)). The only
exception is SCH-R68.

**SCH-R68.** When Queue Pause defers an atomic next, retry or escalation
admission (SCH-R155), drain and release may finish while the StageExecution
retains its durable `finalizing` candidate or `aborting` termination, immutable
operation ID and deadline. This does not authorize another Planner invocation
or early result or output acceptance, and it preserves all normal teardown,
fencing and release-acknowledgement requirements.

**SCH-R69.** A release cleanup failure keeps the affected slot fenced ([Control
Plane](control-plane.md)) without rewriting the terminal Stage outcome
(FAIL-SCH-9).

**SCH-R70.** Each durable Stage allocation records bounded release-attempt and
release-completion metadata separately from its immutable provenance
(LIFE-SCH-2).

**SCH-R71.** Terminal release recovery selects only a bounded,
least-recently-attempted batch of incomplete terminal releases. It retries each
still-live allocation independently, so one member of a partially released
multi-Agent Stage cannot hide another (FAIL-SCH-9).
The store walks the existing pending-allocation index, taking at most 128
eligible allocations before grouping them into at most 32 Stages
(LIM-SCH-23). Never-attempted allocations lead the window. Locally in-flight
releases are excluded before that window, so a large busy Stage cannot hide
later work. The read skips active allocations by Stage identity and does not
aggregate or sort the complete terminal-release backlog; its work grows with
the window and the skipped active/busy allocations, not completed history.
A window may contain fewer than 32 distinct Stages.

**SCH-R180.** Terminal release recovery runs at most four Stage operations at
once (LIM-SCH-20). Each operation takes its Stage's release gate, so no lane
and no other operation of the same Server releases that Stage at the same
time, and keeps the store-operation budgets and its release batch's own
cleanup deadline (SCH-R65). A listing starts, in its least-recently-attempted
order, only Stages whose gate is free and only as many as slots are free. A
Runtime Agent that holds one Stage's release until the cleanup deadline
therefore delays only that Stage, while the other slots keep releasing the
rest of the batch and of later listings. Recovery lists again as soon as an
operation completed useful work, and otherwise once per
`scheduler.pollInterval`; a failed operation or listing frees its slot
without listing again, so a failing Runtime Agent, such as one that answers
HTTP 409 at once, or a failing store cannot create a hot loop, and its
recorded attempt moves the Stage behind Stages not yet attempted. Stopping
the Server joins every operation in flight before the Scheduler stops; an
operation already in its release batch completes its durable markers. A
deterministic test tick of recovery (SCH-R125) starts the same operations
from one listing and runs them one after another. Decision: four slots keep
the recovery's database connections and Runtime fan-out small next to the
lanes, which release their own Stages on the normal path, while up to three
unresponsive Runtime Agents cannot stop the remaining recovery. The
alternative, one operation at a time, let one slow Runtime Agent hold every
other terminal release for a whole cleanup deadline per listing. Reopen the
bound if terminal release recovery becomes the normal release path or if
Stages routinely bind more than a few Runtime Agents.

**SCH-R179.** A cancelling Run without an active StageExecution ends after the
Scheduler has fenced and released the live allocations of its earlier
attempts. It reads only the attempts that have an allocation whose release is
incomplete, and their allocation rows in one statement, never the attempts
whose release completed, so its work grows with the incomplete releases, not
with the Stage history (LIM-RUN-2). A failed read of those attempts keeps the
Run `cancelling` for its next claim. A failed allocation read, fence or
release, or an unreadable Workflow snapshot, does not hold the cancellation:
the Run ends `cancelled` and terminal release recovery (SCH-R71) completes the
release.

**SCH-R72.** A cleanup error is reported and retried but never prevents
Scheduler from claiming an unrelated WorkflowRun.

**SCH-R73.** Retrying cannot repair a live grant whose provenance differs from
the terminal durable allocation. Because allocation IDs are never reused,
recovery reports the divergence, write-fences that grant and releases it once
the Stage the grant names is terminal or unknown. A grant still named by an
active Stage is left to that Stage's own release; the durable row is then
marked released because the grant no longer exists.

**SCH-R182.** One release of a Stage's allocations, by a lane on the normal
path or by a terminal release recovery operation that holds the Stage's
release gate (SCH-R180), writes its durable markers per phase, not per
allocation. One marker statement records the release attempts of every
allocation it releases before its release batch; after the batch, one more
marks released exactly those whose live grant is gone. Recovery marks the
allocations whose grant was already gone with one statement before its
release batch. Each marker statement names at most 128 allocations
(LIM-SCH-22). One store-operation budget, never the batch's cleanup deadline
(SCH-R65), covers one marker call: its existence check and every statement
of at most 128 allocations it writes, so a later statement of a Stage with
more allocations has only what the earlier ones left and an allocation it
does not reach stays incomplete for the next attempt. Each allocation keeps its own outcome: a completed
release is left as it is, a missing allocation is an error for that
allocation alone while the others are still marked, a grant the batch could
not release keeps its fence and its incomplete row (SCH-R69, SCH-R71), and a
divergent grant follows SCH-R73. A recovery operation reads and marks only
its own Stage's allocations and never takes another Stage to fill a marker
statement. Decision: both markers are idempotent per allocation, so a lost
response is repaired by the next attempt exactly as for a single-row marker,
while one statement per allocation made a Stage's store round trips grow
with its Agents. Reopen the per-statement bound if a Stage may bind more
Agents than one statement can name within the store-operation budget.

**SCH-R74.** A Runtime Agent has no PostgreSQL or long-lived external telemetry
credential. It may receive an allocation-scoped exporter credential only inside
RuntimeSettings ([Runtime configuration](../configuration/runtime-config.md)),
holds it in memory and erases it during release.

### Workflow progression

**SCH-R75.** After a Planner or Server operation returns a candidate,
Workflow Scheduler interprets the accepted StageResult under the Workflow's
declared Stage policy. While the Run remains `running` it selects the
declared transition. A StageTermination also drives progression while the
Run is `running`, without a semantic result. For an interrupted document
operation, both initial progression and recovery select the declared
`on.conflict` only from a persisted non-retryable `conflict` termination
([WFL-R100](../configuration/workflows.md)). Other interruptions keep their
ordinary action. This adds no Stage state or transition decision kind.

**SCH-R76.** Workflow cancellation is not a graph edge: once the Run is
`cancelling`, Stage cancellation does not evaluate `on` transitions
([WFL-R39](../configuration/workflows.md)), and terminal Stage outcomes
contribute only to reaching Run quiescence.

**SCH-R77.** For every accepted StageResult or committed interrupted
StageTermination while the Run remains `running`, Scheduler records one
immutable transition decision on the source StageExecution, keyed by its `stage_execution_id`
(LIM-SCH-12). The
decision is exactly one of `next`, `retry`, `escalate`, `succeed` or `fail`. A
`next`, `retry` or `escalate` decision includes the target Stage name and the
newly created StageExecution ID; an escalation decision additionally identifies
its resolved escalation action and effective executionConfig snapshot. Terminal
decisions have no target.

**SCH-R78.** Completing the source execution, applying successful output
mappings ([ART-R90](../artifacts/artifact-store.md)), recording the transition
decision, and either creating and pinning the target execution or making the
Run terminal are one database transaction (FAIL-SCH-10). Recovery therefore
observes either the old active source or the complete committed progression and
never manufactures a second attempt for the same outcome.

When a policy-selected Run failure is committed relative to the Run's single
active StageExecution (SCH-R114), and the conditions and error of Run failure,
are specified in [RUN-R37 and RUN-R38](runs.md).

### Retry

**SCH-R80.** Both StageError and StageTermination carry a required boolean
`retryable`. A `retry` action creates the next attempt only when that value is
`true`, the attempt limit is not exhausted and the WorkflowRun is still
`running`; otherwise Scheduler immediately evaluates `then`. The retry attempt
limit is the action's `maxAttempts` ([LIM-WFL-5](../platform/limits.md)),
which counts the initial StageExecution
([Workflows](../configuration/workflows.md)).

**SCH-R81.** `then` contains exactly one `next` or `fail` action
(LIM-SCH-13); a nested retry and a successful termination are invalid there.

**SCH-R82.** `retryable` does not trigger retry by itself. A `failed` or
`interrupted` transition using `next` or `fail` follows that declared action
regardless of the flag.

**SCH-R83.** Workflow `v1alpha1` has no retry delay, backoff, error-code
predicate or runtime override.

### Escalation

**SCH-R84.** An escalation action's `maxAttempts` is a positive integer
(LIM-SCH-5) and counts only new escalated executions, not the execution whose
outcome selected the action.

**SCH-R85.** Each escalation creates a new StageExecution with the next
ordinary Stage attempt number, a `previous_execution_id`, the Scheduler
decision kind `escalate`, and an exact effective executionConfig resolved from
the Run's base Stage configuration plus this action's override. Escalation
overrides do not accumulate across attempts. Only escalation applies its
declared pinned executionConfig override; retry does not.

**SCH-R86.** All referenced configuration bodies and digests are resolved and
pinned in the immutable Run snapshot before the Run starts, with every declared
escalation variant resolved at Run initialization
([AgentTemplates](../configuration/agent-templates.md)). The Scheduler decision
selects one already pinned variant rather than performing configuration lookup;
escalation never consults mutable files or UI state.

**SCH-R87.** Unlike retry, escalation does not consult the `retryable` flag of
the source StageError or StageTermination, including that of a failed Planner
candidate; that flag gates ordinary retry only. The explicit outcome branch,
the action's own attempt limit and a still-`running` WorkflowRun are the
complete eligibility rule, so a failed candidate produced by a model-backed
Planner cannot enable or suppress an escalation indirectly.

**SCH-R88.** When a model-only escalation limit is exhausted, Scheduler evaluates
`then`, which contains exactly one `next` or `fail` action (SCH-R81).
The one-shot summary strategy has no exhaustion edge (SCH-R171).

**SCH-R89.** The escalation counter belongs to that exact declared action
across the StageExecution ancestry and is not reset by alternating outcomes.

**SCH-R90.** An escalation policy under `failed` never applies to
`interrupted`, or vice versa; each outcome needs its own explicit escalation
configuration.

### Continuation after terminal summarization

**SCH-R171.** Passthrough retains a valid Runtime-owned `summarized=true`
completion as an incomplete failed StageResult with `worker_summarized`,
`retryable=false`, summary text and exact recorded result refs. Before fencing
and accepting it, Scheduler saves its text as an ordinary `text/plain`
artifact named `summary.<source_stage_execution_id>` in the same resolved
Agent Namespace and attaches its exact `summaryArtifact` ref. Publication uses
that natural key and create-only CAS; a replay reconciles media type and exact
bytes rather than appending another revision. Saving also occurs without a
continuation policy, so inspection survives `on.failed` or a later failure.
Only the declared `on.summarized` policy selects `summary_escalation`, ordinal
one, and creates a fresh Streamline attempt atomically with source acceptance,
transition receipt and exact context pins. A repeated strategy selection is
invalid durable state, not another escalation or an exhaustion branch.
An indexed existence probe of the unique automatic root checks the strategy
slot without loading the Run's attempt history.

**SCH-R172.** The summary policy's `deadlineSeconds` is an explicit
per-attempt allowance from `admitted_at`, capped by the Workflow-selected
Stage allowance (WFL-R98), or `PlannerTimeout` when omitted. Queue/capacity waiting consumes no execution allowance.
Retries and explicit user resumptions get the same pinned allowance from
their new admission; an expired absolute deadline is never copied. Every
attempt retains the existing finite model, token and Worker-call policy;
ordinary retries remain bounded by Workflow `maxAttempts`. Usage and elapsed
work from earlier attempts remain visible in their immutable reports, never
reset as historical accounting. No new automatic resume or unmetered call
loop is introduced.

**SCH-R173.** The continuation's StageSpec carries the target Planner context
policy selected by on.summarized.escalate (WFL-R86), with the exact compactor
policy already pinned in its effective execution configuration. Retries, manual
resumptions and immutable-snapshot revalidation preserve that selection; they
never enable compaction on the source Worker or re-resolve the catalog.
The continuation's StageSpec preserves the original objective,
instructions, Worker binding, template, namespace, toolsets, parameters,
authorized scope and final result contract. Its StageContext copies the source
input revisions explicitly and adds separate saved-summary provenance and
recorded result refs. Latest bindings are not re-resolved. Recovery checks the
accepted failed source in the same Run/Stage, its exact summary/ref and original
context. At most two direct Stage reads also validate the immediate parent,
attempt increment and terminal outcome before admission. Retry and manual-resume
lineage preserve that context and the
`summary_escalation` variant/ordinal; only its first automatic root consumes
the strategy slot. Missing exact pins or changed source authority are permanent
invalid state. Existing Artifact and selected Memory tools access the same
Run/Namespace through fresh allocations. Target cookies restore through the
ordinary Artifact contract (HTP-R37 in [HTTP tools](../tools/http-caido.md));
allocation-local HTTP buffers, ADK sessions and in-flight calls are not inherited.

**SCH-R174.** Summary publication retries only known transient context,
blob-I/O and classified PostgreSQL failures, with each operation bounded by
`operationTimeout` and replay bounded by the admitted source Stage deadline.
The recorded Planner completion prevents another source Worker dispatch.
Recovery reads that completed summary before consulting lost live allocation
grants, so Server loss before publication can still publish and transition
without adopting an old Worker. An unfinished session follows the existing
process-loss interruption rules.
Other failures terminate with non-retryable `summary_publication_failed`;
retryable publication outages use `summary_publication_unavailable`.
Cancellation admits no continuation; queue pause and allocation fencing use
the existing progression, drain and release boundaries. A committed summary
remains available under Run retention.

Rationale: the existing natural-key artifact and source transition receipts
cover response loss and restart without another table or Planner invocation
inside one StageExecution. Reopen this boundary only if bounded saved artifacts
cannot carry the progress required to complete the unchanged task.

### Manual continuation attempts

Manual continuation of a failed Run, including how the new attempt copies the
source's StageSpec, StageContext pins and effective execution configuration
and how it affects retry and escalation counters, is specified in
[RUN-R46 to RUN-R51](runs.md).

### Allocation loss

**SCH-R93.** When Control Plane irreversibly reports an active allocation lost,
for example after confirmed control lease expiry or after a Runtime Agent
process restart that cannot adopt its previous allocation ([Control
Plane](control-plane.md)), any active StageExecution using that allocation
enters `aborting` with an interrupted StageTermination. Workflow Scheduler
completes the bounded abort path and then applies the declared `interrupted`
policy: retry with a new StageExecution, a configured escalation
executionConfig, or Run failure (FAIL-SCH-11).

**SCH-R94.** Lease loss cannot be reversed into successful completion of the
interrupted StageExecution; a late report may be accepted only as incomplete
telemetry.

**SCH-R95.** The interrupted StageTermination records the specific loss reason,
for example `control_lease_expired` or `runtime_state_mismatch`, rather than
collapsing every loss into one code.

### Stage failure codes

**SCH-R184.** Besides allocation loss (SCH-R95), the Scheduler ends a
StageExecution through bounded `aborting` with an interrupted
StageTermination with one of these codes:

- `stage_deadline_exceeded` — the admitted Stage deadline passed before the
  Planner or Server operation completed; retryable;
- `planner_execution_config_unavailable` — the Planner model selection is
  incomplete or differs from the executor allocation at preparation. This is
  permanent and prevents credential materialization for the batch.
- `worker_execution_config_unavailable` — execution settings for a Worker or
  the Planner executor could not be materialized before Runtime preparation.
  Only a transient cause (an ended lookup context or an unavailable database)
  permits retry. A missing, invalid, empty or unreadable credential is permanent.
- `allocation_preparation_failed` — a required allocation failed preparation;
  a missing, invalid or unreadable pinned credential is non-retryable, including
  an engagement credential deleted before manual continuation. Private
  materialization retains the error identity behind a static secret-free
  message. Joining a temporary cleanup error does not make that permanent
  credential failure retryable. Context and transient storage errors remain
  retryable; otherwise the Runtime API retryability flag applies when present,
  with opaque infrastructure failures retryable;
- `model_route_binding_failed` — the model recovery routes of the Stage's
  placed allocations could not be bound; retryable;
- `control_plane_state_lost` — Control Plane no longer holds the active
  allocation set of the Stage being prepared, such as durable allocation
  rows left without grants; a never-admitted pending Stage instead
  reconciles its discard under SCH-R152; retryable;
- `allocation_fence_failed` — the Stage's allocations could not be
  write-fenced before finalization; retryable.

After preparation the Scheduler checks execution cancellation before Planner
telemetry setup and again before Planner creation. A cancelled handoff returns
the original cause to the execution supervisor without starting a Planner or
recording a credential failure. A Planner the Scheduler cannot create ends
with `planner_initialization_failed` (PLN-R121).

### Recovery

**SCH-R96.** WorkflowRun recovery uses durable Scheduler state, not live ADK
sessions. The validated Workflow snapshot, exact input forks, completed
StageExecutions, accepted results and exact artifact versions survive Server
restart (FAIL-SCH-12).

**SCH-R97.** The in-memory Runtime Agent Registry does not survive Server
restart and is not a recovery authority; still-running agent processes register
again ([Control Plane](control-plane.md)).

**SCH-R98.** Every allocation reported after re-registration, or by a
heartbeat, is reconciled by its globally unique ID with durable StageExecution
state before its slot can receive new work: a matching `finalizing` execution
resumes its recorded idempotent finalization, a matching `aborting` execution
resumes its recorded idempotent abort, and a terminal or unknown allocation is
drained and released. Reconnection never adopts a Worker for continued Planner
execution.

**SCH-R193.** Commit a [checked document pass](../artifacts/projects.md#PRJ-R111)
in the same transaction as accepting its successful result and deciding
the next Stage. A lost commit response reuses the durable Stage transition.
Rollback leaves no version. Transient errors use the finalization attempt
counter and LIM-PRJ-4. Exhaustion or an invalid source fails progression,
as a required checkpoint cannot be skipped. A stale or frozen destination
fails the Run with `conflict`. Cancellation that wins before progression
cannot write a checkpoint. Recovery cannot publish a failed candidate.

**SCH-R99.** A `finalizing` execution with a durable candidate and pinned
versions reissues the same idempotent finalization, then accepts the candidate
even if reports remain incomplete (FAIL-SCH-8).

**SCH-R100.** A `preparing` or `running` execution without a candidate enters
`aborting`, because its Planner is not resumable: Scheduler records a retryable
interrupted StageTermination, remaining allocations stop or become lost at the
abort deadline, any Worker reported by a reconnected agent is drained, and
Workflow Scheduler then chooses the declared retry, configured escalation or
Run failure action.
An already completed trusted summary is recovered as data under SCH-R174 before
consulting live grants; it does not resume a model invocation or adopt a Worker.

**SCH-R101.** A Runtime Agent process restart never reattaches its old Worker;
the affected in-process Worker no longer exists, and an affected `preparing` or
`running` StageExecution follows the same `aborting -> interrupted` path.

**SCH-R162.** Expiry of either side's confirmed Runtime Agent control lease
([Control Plane](control-plane.md)) follows the same path as SCH-R100:
Scheduler records a retryable interrupted StageTermination. The agent
independently drains and terminates its Worker on local lease expiry, then
remains fenced with the allocation ID until release is acknowledged.

**SCH-R102.** Durable state the Scheduler cannot progress
(`scheduler_state_invalid` or `unsupported_workflow_shape`) ends the Run as
`failed`, or `cancelled` once cancellation owns it, in one transaction with
every active StageExecution: `preparing` and `running` become `interrupted`
with that code, `aborting` commits its stored StageTermination, and
`finalizing` accepts its durable candidate without Workflow progression or
output binding, exactly as during cancellation. The same transaction freezes
the output bindings that earlier Stages created
([ART-R94](../artifacts/artifact-store.md)). Every Stage is then terminal,
so terminal release recovery drains and releases its allocations and the Run
can later be deleted (FAIL-SCH-13).

**SCH-R170.** The durable record of a SCH-R102 ending holds at most its stable
code: a `preparing` or `running` Stage it ends carries the code with the fixed
message `Scheduler could not progress the WorkflowRun`, and the Run's reason
has no message. The cause is observable in the Server log. Once the ending
commits, the Scheduler writes exactly one error entry with `run_id`, `code`,
the Run's resulting `run_state` and `cause`, the error text of the check that
failed. That text names Stages, outputs, artifacts and fields of durable
Scheduler state, never request bodies, artifact bytes or environment values,
and the Scheduler applies the rule of an execution-report error message to
it: known deployment secrets are removed and it is bounded (OBS-R30,
LIM-OBS-6). An ending whose commit fails writes no such entry; the cause
returns joined with the commit error, which the lane logs. The warning for a
cancelling Run whose Workflow snapshot is unreadable carries its cause under
the same rule.

Rationale: the cause is Scheduler vocabulary for an operator, not something an
owner can act on, and the stable code already classifies the failure for the
owner ([RUN-R37](runs.md)). The StageTermination message is public in the Run's
attempts, so it keeps owner-facing text, and it could not carry the cause of
every ending anyway: a `finalizing` Stage accepts its candidate, an `aborting`
Stage keeps its stored termination, and a Run without an active Stage has
none. Recording the cause in the Run's reason would store text that no reader
shows. If owners need the cause, it needs a public field agreed with the
OpenAPI document and the UI, and this requirement is reopened.

**SCH-R103.** Retry after recovery always creates a fresh StageExecution and,
if preparation succeeds, a fresh Planner Session. Planner Session persistence
does not imply Planner resume: a Planner session still running after process
loss yields the stable retryable `planner_invocation_in_progress`
([PLN-R107](planners.md)), and Workflow policy decides whether a fresh
StageExecution should retry.

### Model-availability recovery

While the Run is `waiting`, StageExecution state follows
[RUN-R31](runs.md).

**SCH-R105.** The single active Server holds a process-local recovery gate for the owner, resolved gateway
digest, model, credential identity and model HTTP proxy route. Active
invocations recover before new queued work.

**SCH-R106.** One leased probe checks a blocked route (LIM-SCH-11); stale
successful responses cannot reopen it. Repeated failure reports are idempotent
even when other invocations report failures between retries. A probe lease
lasts its holder's own request timeout (`workerRequestTimeout` for a Runtime
Worker, `plannerTimeout` for a Runtime Planner) plus the initial probe
delay, never the longer of the two. Admitting a Stage onto a blocked, due
route that no live invocation waits for reserves that probe for the admitted
Run until its first request. A later admission of the same Run first
relinquishes its earlier reservations, so its own reservation never refuses
it and a route it no longer admits is freed.

**SCH-R107.** A blocked route retries automatically while there is demand.
For `llmRecovery.automaticWindow` (default five minutes) failures schedule
exponential backoff from `initialDelay` to `maxDelay` (defaults 1s to 30s).
An already scheduled probe remains due at its original time. From the end of
that window each retryable failure schedules the next opportunity one minute
later (LIM-SCH-11). In either phase a longer provider retry hint can extend the
delay up to the configured window. Duplicate reports do not postpone a probe.
Only an invocation or a new admission can take the shared probe. No background
model requests run on idle routes. A reservation or live probe keeps its lease
across the phase change. Optional manual Retry makes the route eligible now
and renews the initial window without revoking a lease. Cancellation and the
admitted Stage wall-clock limit remain effective throughout recovery.

Terminated invocations relinquish their recovery waits and participant bindings
before finalization or abort. Scheduler unregisters their exact Stage, removing
its failure receipts and membership and relinquishing its probe without reopening
the shared route or resetting its retry window. Late non-terminal updates from
an unregistered Stage are refused without mutation; terminal redelivery is a
no-op. Only Scheduler admission and binding register participants; participant
updates cannot create state. Runtime's allocation write fence remains effective.
Scheduler cancellation synchronously unregisters the Run before acknowledging
the cancellation notifier, so late participants cannot acquire or report failures
while Planner teardown is still joining. Manual Retry refuses initializing,
cancelling and terminal Runs before changing the process gate.

Scheduler projects current invocation waits into the durable Run through
RunStore under its claim and the Run-then-Stage locks. The projection checks the
exact Stage and enters waiting only for a running Stage, or records the admission
reason of a pending Run. It coalesces wait notifications and retries failed or
ambiguous writes from the latest memory snapshot on scheduler.pollInterval.
Only currently blocked routes with waiting participants contribute a reason.
Each binding tracks the current attempt ID with its wait. Retrying transfers
the wait even before a probe is granted. Terminal updates clear only their own
wait, independently of probe ownership. A duplicate failure never registers
a wait again, including during another outage.
A shared route's recovery wakes the waiting Runs so each can project any
remaining blocked route or leave waiting.
Model outcome delivery never waits for that transaction and never resends a
model request because a Run state write failed. Projection work is cancelled and
joined before invocation cleanup continues. Terminal Stage commits clear durable
waiting even when an earlier projection failed. On Server restart, ordinary
Stage recovery interrupts prior invocations (SCH-R100); their waits are discarded.

**SCH-R108.** A Runtime Worker or Planner request that abandons a
granted attempt, through cancellation or an unexpected failure at any point
before its terminal update is acknowledged (including while reporting the
outcome), re-delivers that idempotent update as a bounded best effort
independent of the cancelled invocation, so the leased
probe is not held until it expires. A `failed` report is re-delivered as
`released`. An attempt abandoned before any outcome
reports `released`, which relinquishes the probe without reopening the blocked
route or resetting its retry window; a cancelled attempt is never reported as
a Gateway failure. A terminal update (`succeeded`, `finished` or `released`)
is accepted from a write-fenced allocation and while the Run is cancelling;
`acquire` and `failed` are not, so an ending Stage neither starts a model call
nor makes its Run wait (FAIL-SCH-14).

**SCH-R109.** A request the Gateway received but did not answer in full within the
participant's own request timeout (`workerRequestTimeout` or `plannerTimeout`)
is reported as `released` and is not resent; the model call fails as transient.
A timeout after response headers with an incomplete body follows the same rule.
`finished` is reserved for an observed non-retryable response (FAIL-SCH-14).

Rationale: a slow model is not an outage, and the Gateway may still be
generating its answer.

**SCH-R110.** Cancellation before a grant is known sends nothing and leaves an
unknown lease to its expiry or to the end of its Stage (SCH-R107).

**SCH-R111.** A Runtime Planner records model outcomes in its process memory.
A database failure while projecting the Run's waiting state cannot discard a
model reply or permanent rejection, alter its charged usage, or repeat that
model request. Scheduler reconciles the projection independently (SCH-R107).

**SCH-R112.** A retryable failure must be recorded before its request is
resent.

**SCH-R168.** Runtime participants use `Allocation.GatewayRecovery`; the
Server-side Planner calls the same domain service directly. The participant protocol has one definition in the Server and
one in the Runtime, pinned by
[`gateway-recovery-participant-cases.json`](../../../api/testdata/v1alpha1/gateway-recovery-participant-cases.json):
the updates `acquire`, `failed`, `succeeded`, `finished` and `released`, of
which the last three are terminal; the codes a `failed` update may carry, which
are exactly the retryable codes of the shared Gateway failure classification
and the only values of the public `code` of a Run's `recovery`;
the grant or wait decision and its participant polling delay, which can be
shorter than the time until a model request is allowed (SCH-R107),
the bounds of an update, the update that reports each attempt outcome, where
only `failed` carries a code and retry hint and only `failed` resends the
request; and the update re-delivered after cancellation (SCH-R108).

**SCH-R169.** Recovery state belongs to the active Server process. Route gates,
probe reservations, Stage membership, allocation bindings, waits and exact failure
receipts use memory only. Healthy routes without members are removed; blocked
routes keep outage history for later Runs in this process. Stage cleanup removes
its bindings, waits and receipts and releases its probe (LIFE-SCH-4, LIFE-SCH-5).
Memory is bounded by LIM-SCH-24 through LIM-SCH-27. New state at capacity is
refused with the existing retryable recovery-unavailable outcome; live probes and
receipts are never evicted, and cleanup releases capacity. Admission and cleanup
visit only the Stage's bounded routes and bindings; priority uses a route waiter
count, and model updates use keyed lookups.

Restart deliberately forgets outage history, backoff and periodic schedules.
Old participant updates cannot recreate registrations; new executions
may try the Gateway again and share the first observed failure. This relies on
the enforced single active Server (PER-R1) and interrupted old invocations
(SCH-R100). Retaining one durable route table was considered and rejected because
persistent outage windows are not a product requirement. Reopen this decision if
invocations must continue across Server replacement, retry windows must survive
restart, or multiple active Servers become supported.

**SCH-R113.** Model-availability recovery does not persist or restore an ADK
session after Runtime process loss. Which model request is retried during
`waiting` is specified in [Runs](runs.md).

**SCH-R165.** Every model-call recovery update is a process-local operation
under the coordinator's mutex, with no database or network access while it is
held. Healthy model calls take no Run or route database lock or read. Scheduler
activates the registered Stage's participants only during its live Planner
invocation and closes them before finalization or abort (SCH-R107).

### Run claims and execution lanes

**SCH-R114.** One WorkflowRun has at most one active StageExecution
(LIM-SCH-1). Scheduler concurrency exists only across different WorkflowRuns;
it permits no concurrent Stages inside one Run. The production Scheduler admits
bounded execution lanes across different Runs without changing this rule.

**SCH-R115.** Before admitting work the supervisor must load and validate
the entire durable settings revision and its catalog binding. It must keep
two lane pools (SCH-R175), sized under SCH-R127 and bounded by LIM-SCH-6.
An unavailable or inconsistent initial revision prevents admission.

**SCH-R175.** Every StageExecution has a lane class derived from its pinned
Stage spec. A Server operation uses the `tool` pool. A Planner Stage uses
`tool` only when its Planner is model-free (`passthrough@1` or `scan-plan@1`)
and all its Workers run on `tool@1`. Every other Stage uses `model`.
Retries and model-only escalations preserve that class. A summary
continuation (SCH-R171) switches from Passthrough with an ADK Worker to
Streamline with the same Worker. Both use `model`, but Streamline also
needs the Planner slot (CTL-R174). A WorkflowRun stores the class of the
StageExecution it progresses or will create next: Run creation writes its entry Stage's class, and the
statement that creates a StageExecution, including a manual resume, writes
that execution's class in the same transaction. A lane claims only Runs of its
pool's class. A lane whose attempt reaches a Stage of the other class releases
the claim without deferral, and a lane of the other pool claims the Run in
that pool's claim order; a Run is in one pool at a time. A stored class that
differs from the class recomputed from the Stage an attempt progresses is a
storage invariant failure that ends the Run as unprogressable (SCH-R102); the
Scheduler never corrects it. Cancellation, finalization, abort,
allocation-loss handling and recovery of a Stage run in the pool of that
Stage's class, and owner queue pause applies to both pools (SCH-R148).

Rationale: a scan Stage calls no model, so the limit that protects model
capacity must not hold it back; a separate pool also keeps a burst of scans
from occupying the lanes of model Stages. The class lives on the Run row so a
claim filters it through an index (SCH-R164) instead of decoding snapshots.
The alternative of a model-free claim with no limit was rejected because
scans still consume Runtime Agent slots and load the scanned target.

**SCH-R116.** Each lane owns at most one durable Run claim while it performs
one bounded progression attempt (LIM-SCH-7), and repeatedly:

1. claims at most one runnable WorkflowRun of its pool's lane class through
   PostgreSQL (SCH-R175);
2. registers that Run for in-process cancellation;
3. renews the exact claim while progressing it;
4. executes one bounded Run/Stage lifecycle attempt;
5. removes its own cancellation registration, then releases the claim before
   selecting more work (LIFE-SCH-3).

**SCH-R181.** The supervisor fills each pool in rounds, opened at startup and
by every poll and wake. A round may start the lanes its pool lacks at that
moment, but it starts them one at a time: it starts the next lane of the pool
only after the previous lane's claim succeeded, while that lane goes on to
progress its Run, so a pool with runnable work fills every lane of the round
before any of them completes. A claim that finds no work or fails ends the
round, and the pool waits for the next poll or wake, so an idle poll costs one
claim attempt per pool whatever the pool's size (LIM-SCH-21). A claim that
began before the round opened does not end it, and a lane that ends after
useful, successful work is still replaced at once. A lane that ends deferred
is not replaced before the next poll or wake (SCH-R122). Decision: one claim
in flight per pool keeps the idle cost of the claim query from growing with
the configured pool sizes; the alternative, one claim per free lane, costs up
to 32 claims per pool and poll (LIM-SCH-6). Claims are serialized
within the Server anyway (SCH-R120), so filling a busy pool takes no longer.
Reopen this if claims stop being serialized.

**SCH-R117.** The cancellation registration is keyed by the exact claim: once
the claim is released, another lane of the same process may claim the Run, and
the finishing lane can neither shadow nor remove that lane's cancellation or
allocation-loss interrupt.

**SCH-R118.** The registration also tracks the StageExecution the lane is
currently progressing, so an allocation loss interrupts the lane only when the
loss names that exact StageExecution. A loss for an already finished Stage,
whose owner stopped after completion but before its release succeeded while the
Run advanced to a later Stage, interrupts nothing; its fenced grant is
reclaimed by terminal release recovery (FAIL-SCH-11).

**SCH-R119.** Cancelling Planner execution does not cancel claim renewal: the
same lane owns the Run throughout cancellation and allocation-loss cleanup.
Losing the claim interrupts both ordinary work and cleanup. Every Scheduler
lifecycle transaction also compares the lane's exact acquired claim ID under
its Run row lock before changing any Run or Stage state: renewal or a liveness
probe need not notice replacement first. A missing claim scope or one for
another Run is rejected. Cleanup retains the original scope, never a claim
read from a later Run snapshot. Expiry alone does not revoke an unchanged
live owner's claim (SCH-R120). A terminal Run transition clears its claim
atomically; renewal racing that transition treats it as completion
(FAIL-SCH-16).

**SCH-R120.** The `FOR UPDATE SKIP LOCKED` claim boundary is authoritative:
different lanes cannot claim the same Run, and a claim cannot be silently
stolen before expiry (FAIL-SCH-16).
Within the active Server, claim selection also excludes every Run whose lane
has not finished its work and cleanup. The exclusion set is bounded by the
sum of both pool maxima (LIM-SCH-6), including lanes draining
after a decrease.
Copying that set, selecting a SQL claim and registering
its local owner are serialized against other claim selections, without
blocking cancellation or renewal on the claim-selection lock. A host
suspension or delayed renewal may expire a SQL lease while its Planner is
still alive; expiry alone never authorizes another lane of the same Server
to replace that owner or re-enter its Planner. The existing lane may renew
the same claim, and actual claim loss retains SCH-R119's fencing behavior.

**SCH-R166.** A lane renews its claim every third of `scheduler.claimDuration`
(LIM-SCH-15). A failed renewal is retried every `scheduler.pollInterval` while
the last lease still has a third of its duration left; past that, the lane
gives the claim up before another Scheduler could take it over (FAIL-SCH-16).
A renewal writes only the lease expiry, which no index covers, so it is a
heap-only update and leaves the Run's `updatedAt` and claim order unchanged.
It returns the Run state: a Run found `cancelling` interrupts the lane, which
the in-process cancellation of SCH-R117 normally does first. Only a renewal
that finds the claim gone reads the Run state again, to tell a terminal
transition (SCH-R119) from a lost claim.

**SCH-R121.** Claim ordering within each lane pool prioritizes cancellation
and rotates capacity-deferred work: cancelling Runs retain priority over
ordinary running and initialization work of their class, and releasing the claim after an
`insufficient capacity` result moves that Run behind already-runnable peers of
the same priority. Capacity deferral is therefore fair across Runs: an older
graph Stage cannot monopolize polling while a newer shallow Stage could use an
otherwise idle memory Runtime. A cancelling Run waits for a lane of its own
class (SCH-R175), however idle the other pool is.

**SCH-R122.** A paused or capacity-ineligible Run releases its lane after a
bounded admission or placement attempt, so it cannot indefinitely occupy all
execution capacity.

**SCH-R123.** A deferred Run ranks behind pending work for 30 seconds after it
defers (LIM-SCH-8); it then competes in its own state's tier again, so a Run
that stays blocked takes at most one claim per window and newer Runs cannot
starve it.

**SCH-R124.** Scheduler claims WorkflowRuns with its authoritative lifecycle
query; the Queue read model and its lack of position guarantees are specified
in [PRJ-R90 to PRJ-R92](../artifacts/projects.md).

**SCH-R164.** The claim reads candidates of its pool's lane class in claim
order from indexes that lead with the class, and locks the first one it can
claim; it never sorts the candidates. Its work grows only with the Runs of
that class it skips ahead of that one: Runs claimed by a lane (at most that
pool's size), Runs deferred within their window and pending Runs or unstarted owner replies of paused
owners (SCH-R163, SCH-R194). A progression attempt reads the Run's lifecycle
state and its one active StageExecution (SCH-R114), not the Run's Stage
history of up to 1,024 attempts (LIM-RUN-2); it reads the whole Run again only
when its state changed since the claim. The bounded action provenance check
in SCH-R194 follows only committed edges of one private branch. Apart from
dedicated source checks, two decisions consult the history,
and neither selects a snapshot column (StageSpec, StageContext, candidate or
accepted result, termination). A Run without an active StageExecution, whose
first Stage is not yet created or whose state the Scheduler cannot progress,
proves which with one existence probe that returns one boolean. An automatic
escalate decision counts the escalation attempts of its Stage (SCH-R89) from
one statement that reads only the identity, Run, Stage name, attempt, state,
execution configuration variant, escalation ordinal and previous and resume
source columns of that Stage's attempts: at most LIM-RUN-2 narrow rows. A
cancelling Run reads only the attempts whose allocation release is incomplete
(SCH-R179).

**SCH-R125.** Focused tests drive the Scheduler through `RunOnce`, a
deterministic single-claim helper that only the Scheduler's tests compile and
that may perform one maintenance tick before its claim. Production lanes use
the claim and progression primitive directly; the supervisor owns
maintenance, lane creation and resizing and never wraps concurrent calls
around `RunOnce`.

**SCH-R126.** All objects shared across lanes must be proven concurrency-safe.
In particular, Planner factories, allocation coordination, Artifact and
credential services, Run cancellation registration, clocks and ID generation,
and test doubles may not rely on serialization by a single production loop.
PostgreSQL transaction and claim boundaries remain the source of durable
ordering.

The durable Scheduler claim also fences Planner-side journals such as the
scan-planning journal, which only the claim owner may mutate
([Scanners](../tools/scanners.md)).

### Global concurrency limits

**SCH-R127.** [Operations](../operations/operations.md) owns one limit per
model profile and one limit for `tool` work. The steady model pool size
is the smaller of the sum of all saved profile limits and the technical
model lane ceiling ([LIM-SCH-6](../platform/limits.md)). The tool pool
size is `maxConcurrentToolRuns`. Neither the aggregate nor a second
deployment-wide model limit may be edited. SCH-R135 covers decreases.

**SCH-R128.** These bounds span all owners, standalone and Project Runs,
Audit children and Eval Runs on the single active Server. All use ordinary
Run claims, lane ordering and capacity deferral. No producer, label, owner,
role, credential or Gateway route gets its own copy of model capacity.

**SCH-R129.** A model place counts one distinct StageExecution using that
profile, including its provisional reservation. An execution may take one
place from several profiles while holding only one lane. Neither a role
count, an HTTP request count nor the number of durable `running` records
measures occupancy. A limit makes no promise about concurrent requests
within one Stage or work outside the Server.

**SCH-R189.** For the current attempt derive a set of profile IDs from the
pinned effective Planner and Worker selections and enabled summarizer and
compactor inference sources ([TPL-R121](../configuration/agent-templates.md),
[CAT-R89](../configuration/catalog.md)). Include an auxiliary model even
if its trigger may never fire. Ignore unused defaults, other Stages and
unselected branches. Recompute for each new attempt including escalation,
summary continuation and manual resume. A `tool` Stage has the empty set.
An unresolved model in a stored attempt must fail closed under SCH-R102.
A missing profile in the current deployment must be caught before dispatch
under CAT-R82. Neither condition is capacity deferral.

**SCH-R190.** Before new placement, atomically test every required profile
against the same applied revision and reserve all places or none. Serialize
this decision with settings application. Bind the reservation to the exact
StageExecution and its live claim. Re-entry by that owner is idempotent.
A late release must never free another attempt's places. Confirm that the
candidate allocations have the same model set before durable placement.
Never hold the accounting lock over I/O. Use the existing single active
Server and Run claim fences ([PER-R1](../platform/persistence.md), SCH-R120)
and bounded process-local accounting (LIM-SCH-28, LIFE-SCH-7).

**SCH-R191.** On saturation, defer the Run through SCH-R121 to SCH-R123
without holding a place, a Runtime reservation, a placement hold or a
Gateway probe. The unadmitted Stage stays `preparing`. Its execution budget
has not started. Other eligible profiles and tools can progress. Report
capacity pressure separately from a Gateway outage, without a new Run
state, a retry attempt or a second queue (FAIL-SCH-20).

**SCH-R192.** Discard a failed provisional reservation on placement failure,
pause before admission, route denial or cancellation. Reconcile uncertain
placement or admission using the same claim, Stage and allocation records
before reuse. Hold admitted places across live invocation recovery waits
including Gateway backoff. Stop new calls and join or fence outstanding work
before releasing the set exactly once at the end of model execution.
Cancellation, abort, finalization and release must not wait for fresh model
places. A replacement Server interrupts previous invocations under SCH-R96
through SCH-R103 and reconciles allocations before reuse. No reservation
survives the process and an interrupted invocation cannot be adopted.

**SCH-R130.** Reaching a limit never rejects ordinary Run creation. Newly
created Runs remain in the existing Queue read model until a lane and
compatible Runtime capacity are available; the setting is execution control,
not a queue-length quota.

**SCH-R131.** `0` is invalid for each member of `modelLimits` and
`maxConcurrentToolRuns` ([LIM-OPS-7, LIM-OPS-34](../platform/limits.md)).
Owner Queue Pause is the explicit way to stop new normal Stage admission for
one owner, and it never stops cancellation, recovery, finalization or release
(SCH-R148).

That a Run does not pin the setting, and what editing it can and cannot change,
is specified in [OPS-R46, OPS-R51 and OPS-R52](../operations/operations.md).

**SCH-R133.** Apply only complete validated settings snapshots and ignore
older revisions. A commit wakes the supervisor. Bounded periodic refresh
reconciles lost notifications. Failed refresh stops new normal admissions
until a valid read, without stopping cleanup or active claims (FAIL-SCH-17).

**SCH-R134.** A raised limit permits waiting work at the next admission
after application, without restart. A wake is a hint, never a capacity grant.

**SCH-R135.** A decrease drains existing reservations without cancellation.
Once applied, no new reservation at or above the affected limit can succeed.
During drain compute the desired model lane count as in SCH-R127 using
the greater of occupancy and limit for each profile, still subject to the
technical ceiling. Excess work on one profile therefore does not subtract
from another profile's allowance. Never use that excess to authorize new
reservations. Recompute on release. In either pool, lanes above the desired
size finish their bounded claim and no replacement claim starts while the
pool is at or above its desired size.

**SCH-R136.** Each Run holds at most one lane across both pools, including
initialization and cancellation. A pool may exceed its desired size only
during drain and must always respect the hard bounds of LIM-SCH-6.

**SCH-R137.** Restart preserves every confirmed profile limit independently
and the tool limit ([OPS-R49](../operations/operations.md)). It cannot
multiply a shared budget by the number of newly deployed profiles.

**SCH-R138.** A settings update that commits immediately before process failure
is still observed by the restarted Server. The HTTP response does not promise
that a newly added lane has already acquired Runtime capacity before returning
(FAIL-SCH-17).

**SCH-R139.** Each Runtime Agent process supplies its configured 1..8 allocation slots
([LIM-CTL-4](../platform/limits.md)). One WorkflowRun counts as one Scheduler
lane (LIM-SCH-7) even when its selected Stage needs several named Workers and therefore
several Runtime Agent slots. Compatible slots are an additional
constraint on progress. Profile capacity does not reserve a Runtime slot.

**SCH-R140.** Runtime incompatibility or insufficient slots can lower actual
concurrency but cannot make a deferred Run monopolize all lanes of its pool.

**SCH-R141.** Adding or removing Runtime Agents does not automatically rewrite
any configured limit.

**SCH-R142.** Audit child Runs consume the same lane pools as every other
Run, by the lane class of the Stage each progresses (SCH-R175). AuditProfile contains no concurrency knob; its internal dispatch
look-ahead follows the current global settings, one window per role lane class,
and its total submitted-Run budget remains independent
([Audit execution](../audits/execution.md)).

**SCH-R143.** The concurrency settings API is Operations-authorized, strict,
CSRF-protected, CAS-safe, restart-durable, audited and represented by the exact
OpenAPI contract.

**SCH-R144.** The independently deployed UI handles initial load, invalid
input, pending update, stale revision, reconnect invalidation, Server error and
refresh of the concurrency setting without guessing an effective value.

### Owner queue pause

**SCH-R145.** Queue pause is an owner-scoped durable admission gate stored as
`OwnerQueueControl`, not a process-local toggle and not a new WorkflowRun
state. `owner_id` is derived from authentication.

**SCH-R146.** Absence of an `OwnerQueueControl` row means running.
`GET /v1/queue/control` returns the effective state. `PUT /v1/queue/control`
accepts exactly `{"paused": true|false}` and a strong `If-Match` for an
existing representation; repeating the same desired state is idempotent
(FAIL-SCH-18).

**SCH-R147.** The Queue tab renders one authoritative **Pause queue** or
**Resume queue** action and refetches after mutation.

**SCH-R148.** Pause blocks only new normal semantic work; cancellation,
recovery, finalization and release cannot be paused and must continue to make
progress. Pausing has drain semantics.

**SCH-R149.** Server may continue accepting new Runs while paused; they remain
visible and wait.

**SCH-R150.** A semantic Stage already admitted before the pause linearization
point may finish normally, including finalization and release.

**SCH-R151.** Scheduler must not admit the owner's next normal Stage after the
pause commits.

**SCH-R152.** A pending Run's not-yet-admitted Stage, such as a manual
continuation or a capacity-deferred attempt created before the pause, reserves
no Runtime slot while paused: Scheduler reads the gate before placement, as it
does for lack of capacity, and admission still rechecks it atomically. When a
pause commits after placement became durable but before admission, admission
observes the pause and Scheduler discards that never admitted, unprepared
placement: under the exact Run claim and the Run-then-Stage locks, it deletes
its durable allocation rows and retracts their expected cost reports from
all owning totals in the same transaction. It relinquishes any recovery probe its admission
reserved and drops its live reservation, so no slot stays reserved for the
pause. A failure before the live discard keeps the placement durable and live.
If COMMIT rolls back after the live discard, its rows can remain without
live grants; if the success response is lost, either durable outcome is
possible. The next claim of that preparing, never-admitted pending Stage
reconciles the same discard before placement, including while the queue is
still paused. The Stage ID is its existing idempotency key; no new receipt or
attempt is created. An unavailable store defers reconciliation to the next
claim and no Worker starts. The first claim after resume places the Stage
again as the same attempt, consuming no retry. A partially missing live batch
cannot be the atomic discard and retains ordinary allocation-loss handling;
an admitted Stage retains its ordinary interruption rules.

Decision: the registry and PostgreSQL cannot share a rollback. Reconcile their
existing unadmitted state instead of treating a Worker that never started as
lost. Deferring the live discard until a confirmed COMMIT alone would retain a
slot after an ambiguous COMMIT whose rows were already deleted, hiding it from
paused-Run claims. Reopen if preparation is ever allowed before admission,
since absence of admission would then no longer prove that re-placement is safe.

**SCH-R153.** Cancellation, abort, recovery of an already admitted Stage and
allocation release continue while paused; result acceptance and output
publication also continue when they do not admit another Stage. A Project
deletion request can therefore always make progress
([DEL-R50](../artifacts/retention-and-deletion.md)).

**SCH-R154.** Resume makes waiting Runs eligible after a restart without
rewriting them.

**SCH-R163.** The claim does not take a pending Run whose owner's Queue is
paused: admission could not start its Stage (SCH-R151), so claiming it would
only defer it again. It still takes such a Run while one of its active
StageExecutions is aborting or holds an allocation whose release has not
completed, because that release work continues while paused (SCH-R148,
SCH-R153), including the discard of an unadmitted placement that failed
before (SCH-R152). A pause that commits after a lane claimed the Run is still
observed by the gate before placement and by admission. Resume makes the
skipped Runs claimable again in their claim order (SCH-R121, SCH-R154).

**SCH-R155.** If completion would admit a next Stage, retry or escalation,
acceptance of the current result or termination, output mapping, transition
decision and creation of the new attempt remain one transaction, and pause
defers that transaction. The current StageExecution retains its durable
`finalizing` candidate or `aborting` termination, with the same operation ID
and deadline; drain and two-phase allocation release may finish while admission
waits (SCH-R68). Resume applies the saved outcome without invoking the previous
Planner again. Cancellation and completion that only terminalizes the Run
remain available while paused.

**SCH-R156.** The pause update and normal Stage admission share one database
serialization boundary: a process that observed an older state cannot begin a
new semantic Stage after the pause transaction commits (FAIL-SCH-18). Pause
does not suspend an in-flight HTTP or model call and does not promise an exact
queue position.

**SCH-R157.** Owner Queue Pause, the global concurrency setting and Runtime
placement solve different problems: Queue Pause controls normal Stage admission
for one owner. Profile and tool limits bound work across all owners.
Runtime placement decides whether the selected Stage's exact allocation set can
run on currently eligible agents.

**SCH-R158.** A paused owner must not prevent another owner from using
available lanes. Already admitted work drains under the Queue pause contract.
Cancellation of a Run currently owned by a lane interrupts that lane through
the in-process cancellation path; other cancelling Runs retain claim priority.

### Maintenance

**SCH-R159.** Allocation-loss polling, terminal allocation-release recovery,
expired telemetry cleanup and comparable safety and recovery maintenance are
not semantic Workflow execution and consume no execution lane. They run through
bounded dedicated maintenance loops, so lowering the limit or pausing an owner
cannot disable cleanup. Their control calls may overlap lane work without
allowing another StageExecution for the same Run.

**SCH-R160.** Cancellation, Project deletion, terminal release, allocation-loss
recovery and cleanup converge at every valid limit. Project deletion's use of
ordinary cancellation is specified in [DEL-R44,
DEL-R46](../artifacts/retention-and-deletion.md).

**SCH-R185.** Streamline and Router include their separate Planner allocation in the same
all-or-nothing placement batch as their fixed Workers. Scheduler excludes that
executor from logical Worker handles passed to Planner operations. Planner
model execution runs in Runtime, while Server retains claim ownership, Stage
acceptance, canonical plan writes and sequential dispatch through WorkerInvoker.
Cancel, deadline, allocation loss or Server loss use existing interruption and
retry rules; this change does not resume a live Planner or adopt an allocation.

## Interfaces

- Owner queue control: `GET /v1/queue/control` and `PUT /v1/queue/control`
  (SCH-R146) in
  [contractor-public-v1.yaml](../../../api/openapi/contractor-public-v1.yaml);
  public API conventions are in [Public API](../api/public-api.md).
- The concurrency setting endpoint `/v1/operations/settings/scheduler` and its
  `/operations/settings` UI are specified in
  [Operations](../operations/operations.md).
- The private `finalize` command and the Control Plane and Runtime side of
  `abort` are specified in [Control Plane](control-plane.md); the abort order
  and its idempotence are SCH-R55 and SCH-R56.
- `StageResult`, `StageError` and `StageTermination` are given under
  [Terminal facts](#terminal-facts); ExecutionReport, RuntimeReport and
  StageMetrics shapes are in [Observability](../platform/observability.md).

## Limits, failures and errors

Limits ([registry](../platform/limits.md)):

- LIM-SCH-1 — active StageExecutions per WorkflowRun: at most 1 (SCH-R114).
- LIM-SCH-2 — root Planner instances, Planner invocations and Planner Sessions
  per StageExecution: at most 1 each, and exactly 1 Planner invocation and 1
  Planner Session in `running` and normal `finalizing` of a Planner Stage.
  Server operations have neither. An ADK-backed strategy has at most one
  live in-memory ADK conversation (SCH-R1, SCH-R8, SCH-R43).
- LIM-SCH-4 — terminal facts per terminal StageExecution: exactly 1 accepted
  StageResult or StageTermination, never both (SCH-R1, SCH-R5, SCH-R43,
  SCH-R44).
- LIM-SCH-5 — escalation `maxAttempts`: integer of at least 1 (SCH-R84).
- LIM-SCH-6 — hard lane ceilings and desired sizes (SCH-R115, SCH-R136).
- LIM-SCH-28 — model places and membership accounting (SCH-R190).
- FAIL-SCH-20 and LIFE-SCH-7 — ownership through deferral and cleanup
  (SCH-R191, SCH-R192).
- LIM-SCH-7 — Run claims per lane and lanes per Run: at most 1 (SCH-R116,
  SCH-R136, SCH-R139).
- LIM-SCH-8 — deferred (paused or capacity-ineligible) Run ranked behind
  pending work: 30 seconds, at most 1 claim per window while it stays blocked
  (SCH-R123).
- LIM-SCH-11 — leased probes per blocked model-availability route: at most 1
  (SCH-R106).
- LIM-SCH-12 — transition decisions per source StageExecution outcome:
  exactly 1 (SCH-R77).
- LIM-SCH-13 — actions in the `then` of a retry or escalate action: exactly 1
  `next` or `fail` (SCH-R81).
- LIM-SCH-14 — terminal facts per `aborting` StageExecution: exactly 1
  StageTermination and no accepted StageResult (SCH-R43).
- LIM-SCH-16 — decoded Workflow snapshots kept per Server process: at most 128
  Runs and 128 MiB of stored snapshot text (SCH-R167).
- LIM-SCH-19 — Stages whose preparation secrets one Server process keeps for
  report redaction: at most 128 (SCH-R178).
- LIM-SCH-20 — terminal release recovery Stage operations one Server process
  runs at once: at most 4 (SCH-R180).
- LIM-SCH-21 — lanes of one pool claiming at once outside a replacement after
  useful work: at most 1, so at most 1 claim attempt per idle pool and fill
  round (SCH-R181).
- LIM-SCH-22 — allocations one release-marker statement names: at most 128
  (SCH-R182).
- Used here, owned elsewhere: concurrent A2A Tasks per Worker
  ([LIM-CTL-6](../platform/limits.md), SCH-R10), slots per Runtime Agent
  process ([LIM-CTL-4](../platform/limits.md), SCH-R139), the
  `modelLimits` and `maxConcurrentToolRuns` ranges and defaults
  ([LIM-OPS-7, LIM-OPS-34](../platform/limits.md), SCH-R131, SCH-R137), retry `maxAttempts`
  ([LIM-WFL-5](../platform/limits.md), SCH-R80) and the bound of the logged
  cause of an unprogressable Run ([LIM-OBS-6](../platform/limits.md),
  SCH-R170).

Errors ([registry](../platform/errors.md)):

- `context_artifact_missing` — a required Stage context binding is missing
  (SCH-R17).
- `result_contract_violation` — Scheduler replaced an invalid claimed success
  with a failed result (SCH-R35), including a rejected result or summary
  artifact reference (SCH-R177); non-retryable.
- `result_verification_unavailable` — a candidate artifact could not be
  verified because the store did not answer; retryable (SCH-R177).
- `scheduler_state_invalid`, `unsupported_workflow_shape` — durable state the
  Scheduler cannot progress (SCH-R102).
- `control_lease_expired`, `runtime_state_mismatch` — allocation-loss reasons
  of an interrupted StageTermination (SCH-R95); a control lease expiry records
  a retryable StageTermination (SCH-R162).
- `stage_deadline_exceeded`, `planner_execution_config_unavailable`,
  `worker_execution_config_unavailable`, `model_route_binding_failed`,
  `control_plane_state_lost`, `allocation_fence_failed` — Scheduler Stage
  failure codes (SCH-R184).
- Planner and Worker error codes (`worker_input_required`,
  `worker_auth_required`, `worker_budget_exhausted` and
  `planner_invocation_in_progress`) are owned by [Planners](planners.md) and
  [Worker](worker.md); `memory_forbidden` by [Memory](../tools/memory.md).

Failure outcomes ([failure model](../platform/failure-model.md)):

- FAIL-SCH-1 — Runtime capacity for a Stage (SCH-R19, SCH-R176).
- FAIL-SCH-2 — allocation batch initialization (SCH-R23).
- FAIL-SCH-3 — StageContext resolution (SCH-R17).
- FAIL-SCH-4 — Planner invocation (SCH-R37).
- FAIL-SCH-5 — `finalizing` versus `aborting` (SCH-R53).
- FAIL-SCH-6 — A2A Task cancellation (SCH-R54).
- FAIL-SCH-7 — abort control command (SCH-R56, SCH-R57).
- FAIL-SCH-8 — finalize control command (SCH-R99, SCH-R63).
- FAIL-SCH-9 — allocation release (SCH-R69, SCH-R71, SCH-R180, SCH-R182).
- FAIL-SCH-10 — progression transaction (SCH-R78).
- FAIL-SCH-11 — allocation loss (SCH-R93, SCH-R118).
- FAIL-SCH-12 — Server restart (SCH-R96).
- FAIL-SCH-13 — unprogressable durable state (SCH-R102), including a stored
  lane class that disagrees with its Stage (SCH-R175).
- FAIL-SCH-14 — model call under the recovery gate (SCH-R108, SCH-R109).
- FAIL-SCH-15 — recording an observed model outcome (SCH-R111).
- FAIL-SCH-16 — Run claim renewal (SCH-R119, SCH-R120, SCH-R166).
- FAIL-SCH-17 — concurrency setting update (SCH-R133, SCH-R138).
- FAIL-SCH-18 — owner queue control update (SCH-R146, SCH-R156).

Lifecycle ([registry](../platform/lifecycle.md)):

- LIFE-SCH-1 — StageExecution (SCH-R44, SCH-R45).
- LIFE-SCH-2 — durable Stage allocation and its grant (SCH-R70).
- LIFE-SCH-3 — Run claim (SCH-R116).
- LIFE-SCH-6 — Worker-preparation secret values kept for report redaction
  (SCH-R178).
- Run hard deletion, which removes StageExecutions and durable allocation rows
  with all other execution state once allocation release has completed, is
  owned by
  [Retention and deletion](../artifacts/retention-and-deletion.md).

## Security

- Durable provenance never records ephemeral access material or
  secret-bearing RuntimeSettings values (SCH-R7).
- The write fence revokes allocation writes at the `finalizing` or `aborting`
  transition (SCH-R46, SCH-R60, [ART-R86](../artifacts/artifact-store.md));
  `context.artifacts` is not an authorization allowlist
  ([ART-R83](../artifacts/artifact-store.md)).
- A Runtime Agent holds no PostgreSQL or long-lived telemetry credential
  (SCH-R74).
- Secret values kept from a Stage's Worker preparation for report redaction
  stay in process memory as self-redacting values, at most LIM-SCH-19 Stages
  and only until the Stage's terminal release (SCH-R178).
- `OwnerQueueControl` is keyed by an owner derived from authentication
  (SCH-R145); the concurrency settings API is Operations-authorized and
  CSRF-protected (SCH-R143).
- The trusted Server envelope binds each execution report to Run,
  StageExecution, allocation and logical Agent name
  ([Observability](../platform/observability.md)).

## Observability

- StageMetrics is a separate StageExecution field populated while finalizing or
  aborting and rebuilt once per report-persistence phase; missing telemetry
  never invalidates a terminal fact (SCH-R51).
- Memory content never enters durable session facts or execution telemetry
  (SCH-R61).
- The cause of a Run the Scheduler could not progress is observable in one
  Server log entry per ending, redacted and bounded like an execution-report
  error message (SCH-R170).
- Report shapes, completeness and idempotent report delivery are specified in
  [Observability](../platform/observability.md).

## Invariants

These properties follow from the cited requirements, which are authoritative.

1. One StageExecution is one attempt and owns at most one Planner invocation
   and one Planner Session; both are required only after Planner starts
   (SCH-R8, SCH-R9).
2. The Planner or Server operation supplies the candidate. Workflow Scheduler
   is the only durable StageExecution writer (SCH-R2, SOP-R3).
3. Every terminal StageExecution contains exactly one accepted StageResult or
   one StageTermination (SCH-R44).
4. `finalizing` and `aborting` are mutually exclusive compare-and-set outcomes;
   a late Planner candidate cannot replace a durable StageTermination
   (SCH-R53).
5. The candidate result and exact referenced artifact versions are durable
   before normal Worker drain begins; the StageTermination and its abort
   deadline are durable before abort drain begins (SCH-R47, SCH-R52).
6. Finalization and abort perform no semantic work or artifact mutation, and
   neither A2A cancellation delivery nor terminal Task observation extends them
   past their durable deadline (SCH-R59).
7. Missing telemetry never invalidates an otherwise valid StageResult or
   StageTermination (SCH-R51).
8. Planner Session persistence does not imply Planner resume (SCH-R103).
9. Allocations are released after the StageExecution is terminal, except when
   Queue Pause defers atomic next, retry or escalation admission (SCH-R67,
   SCH-R68).
10. Planner never receives a partial WorkerHandle map (SCH-R14).
11. No Run ever has two lanes or two active StageExecutions, and a Run is in
    the lane pool of the StageExecution it progresses next (SCH-R114,
    SCH-R136, SCH-R175).
12. Increasing a pool's limit admits waiting work of its class without
    restart; decreasing it drains that pool without cancelling active Runs or
    starting replacement work above the new limit (SCH-R134, SCH-R135).
13. Pause is owner-scoped and durable and blocks only new normal semantic work;
    cancellation, recovery, finalization and release cannot be paused
    (SCH-R145, SCH-R148).
14. Cancellation, Project deletion, terminal release, allocation-loss recovery
    and cleanup converge at every valid limit (SCH-R160).
15. Every commit that makes a Run `succeeded`, `failed` or `cancelled`
    freezes the Run's output bindings in the same transaction, including the
    end of an unprogressable Run (SCH-R102) and of a cancelling Run without
    an active StageExecution ([ART-R92, ART-R94](../artifacts/artifact-store.md)).
16. A new `tool` placement skips all slots on a process held for a waiting
    `model` Stage (SCH-R176). Direct Server operations need no placement.

## Examples

With one place for profile A and four for B, a Planner and two Workers
using A occupy one A place. A second Run needing A and B waits without
reserving B. Four Runs using only B may start if compatible Runtime slots
are available. Once the first Run finishes, the mixed Run must still wait
for a B place. A direct Server operation needs a tool lane and no model
places or Runtime slots.

A Run whose scan Stage is followed by a triage Stage
with a model leaves the `tool` pool when the scan Stage's result commit
creates the triage StageExecution, and a `model` lane claims it next.

## Non-goals

The Scheduler does not provide:

- concurrent StageExecutions within one WorkflowRun; adding them would require
  a bounded failure-drain state before other active executions are allowed;
- per-owner, per-Project, per-Workflow or per-Audit execution quotas;
- user-visible queue positions, priority editing, or fairness guarantees beyond
  the capacity-deferral rotation of SCH-R121 and SCH-R123;
- automatic scaling or automatic limit changes based on Runtime Agent count;
- manual force-release, force-run or force-cancel Operations actions;
- resuming a Planner invocation from its persisted ADK Session or private
  plan;
- active-active Server replicas: two independently active Schedulers would
  each apply their local lane counts; the supported topology is specified in
  [Operations](../operations/operations.md).

Other non-goals of Planner and Control Plane execution, such as dynamic
Worker pool expansion and concurrent Tasks inside one allocation, are listed in
[Planners](planners.md) and [Control Plane](control-plane.md).

**SCH-R186.** Every ordinary Stage attempt uses the Workflow's pinned
`stageTimeoutSeconds` (WFL-R98), or the Server `PlannerTimeout` when omitted,
from its own admission. Recovery keeps that admission and absolute deadline
except for an explicit durable wait under SCH-R195. Retries and explicit
new attempts receive their own allowance at admission.
The same bound reaches model-free Planners, modeled Planners, Server operations
and Runtime invocations through the existing absolute deadline. A modeled
Planner must not reapply a smaller process-default wall allowance to an explicit
Workflow selection. Summary continuation also applies SCH-R172. Physical model
request, finalization, abort and joined cleanup budgets stay separate.

**SCH-R195.** A parked operation commits its owner question and returns
without a result. Release the claim and lane. Exclude dormant Runs from
both ordinary claim indexes. Probe cancellations first, then expired
questions by lane and expiry, then ordinary and deferred work. Each probe
locks at most one candidate and skips live claims. Use the existing polling
loop even if a wakeup is lost. No separate controller is needed.

Record the unspent admitted allowance at opening in microseconds. Waiting
has its own absolute database deadline. A reply received during Queue Pause
is durable but cannot start the continuation. The first eligible claim
sets the resumed deadline once from the remaining allowance. Recovery
cannot extend either deadline. The existing Audit and Eval deadlines still
bound their children through cancellation. An expired unanswered request
terminates with `human_input_expired`. A separate subsequent Stage has
its own admission under SCH-R186. The same author's continued work must
retain its remaining allowance across any change of allocation.

### Exact-result repeat progression

**SCH-R188.** A compiled Workflow `resultGate` is evaluated only for a successful,
non-summarized Stage result. Scheduler verifies its exact named Artifact revision,
JSON media type and 32 KiB metadata limit before reading and validating the bytes.
A permanent rejection follows the existing `result_contract_violation` abort;
transient storage failure follows existing candidate-verification handling.
Direct finalization reuses the verified target without another payload read. Before
committing a finalizing candidate, recovery reads the same immutable revision and
selects the same ordinary `next` action. The existing finalization deadline bounds
transient retries. An unavailable condition at or after that saved deadline ends
through SCH-R102 with `scheduler_state_invalid`, retaining the candidate without
progression or output binding; terminal release recovery releases its allocations.
A successful exact read may still progress after a long Queue Pause. Neither
restart nor a failed read renews the deadline, and cancellation retains precedence.
Invalid durable state cannot cause repeated interpretation.

The accepted result and chosen progression use the existing atomic transaction
and source-execution transition receipt. No new loop table, claim or controller is
created. Cancellation takes precedence and suppresses progression. A lost commit
acknowledgement reconciles the already recorded Stage transition, and a restart
uses the pinned expanded graph without rerunning accepted iterations. Iteration
names describe graph positions, not retry attempts or evidence sufficiency.

### Worker-selected calls

**SCH-R194.** For [WFL-R113](../configuration/workflows.md) pin the external
sources in a private part of the producing StageContext before selection.
Never pass these pins as extra Planner aliases. Read a successful candidate
once by exact revision within the result gate limit. Check the closed
[TLS-R50](../tools/toolsets.md) variant, current producer execution ID,
declared alias and complete parameter contract before finalization.
Reject invalid data as a permanent result contract violation. An unavailable
read uses the existing verification and finalization budgets. A recovered
completed Planner result goes through the same checks without dispatch.
A write alone does not establish a completed Planner invocation.

Commit the accepted revision, ordinary transition and first private context
atomically. Carry only the selected inputs, producer ID, decision revision,
alias, bound parameters and exact private results through the join. Include
these pins in the normal transactional revision checks. Before admitting or
resuming private work, follow the committed incoming edges through at most
eight private predecessors and the producer. Check the accepted revision,
alias, exact pins and recomputed arguments within the operation timeout.
Retry and manual resume keep the same context. A mismatch fails as invalid
Run state. Passing the join restores caller parameters and hands the next
reader the accepted copy revision. Keep ordinary cancellation, cost,
deadline, deletion and retention rules. Never allocate a child Run or wait
inside a Server operation for a Worker.

**SCH-R196.** For [WFL-R114](../configuration/workflows.md), require a
joined Worker pause, matching admitted upload, invocation and remaining
active time. Upload alone cannot open a question. Use SCH-R195 for the
request, encrypted decision, receipt and active allowance.

With a positive hold, verify the exact snapshot and commit the question
and hold together before finalizing the author. PostgreSQL samples opening
time once. Subtract it from the active deadline and store the positive
remainder in microseconds. The owner deadline is opening plus
`timeoutSeconds`. The allocation deadline is opening plus the smaller of
ServerConfig `scheduler.askHumanHold` and Workflow `timeoutSeconds`. Keep both absolute instants. Neither
heartbeat, restart, Queue Pause nor answer changes them. Release the
Scheduler claim, lane, model capacity and Gateway route. The Runtime slot
stays occupied under its ordinary confirmed lease. No A2A call spans the wait.

On the first eligible claim after an answer, resume the unspent clock once.
While the original Worker and confirmed lease survive, reacquire model
capacity and route admission. Under the Run lock check Queue Pause, claim,
Stage, request, answer and both applicable deadlines. Admit one continuation
on the same allocation only strictly before the hold and active deadlines.
The original Stage admission no longer measures elapsed active time. A
second question repeats the same calculation with the unspent remainder.
Each question has its own identity and receipt. Preserve parent cancellation.
Expiry of the hold alone never expires the question or resets active time.

On expiry or loss before local admission, close the original Planner request,
fence the producer and transfer its exact holds on ordinary `next` edges.
The first edge publishes nothing. Materializing an already opened wait
uses its reserved request ID even under Queue Pause. No new work starts
there. Require completed release before admitting a fresh receiver. For
zero hold, release before opening the question and use the earlier of the
source and operation deadlines at opening. Bound placement and fresh
execution by the resumed deadline. Keep the original StageContext pins.
Never resolve a newer binding or transfer a workspace. Only the finishing
author publishes the report. Neither path consumes a failure retry.

**SCH-R197.** At upload record the absolute active deadline of the author.
Use the resumed deadline on local continuation. Recovery requires the
committed park or a completed Planner pause with the matching invocation
and exact revision. Recover the same question and receipt after process
loss. Reconcile a completed continuation from the saved result. Once local
dispatch is admitted an interrupted invocation follows the ordinary
interruption policy. Never redispatch it from the older snapshot.

Use the indexed allocation deadline to claim one overdue parked or
finalizing author at a time outside the lanes, including under Queue Pause.
Exclude active local Runs, live claims and locked rows. Use ordinary claim
renewal through finalization. Drain due work after success and poll again
after an empty or failed pass. This pass cannot start a continuation clock
or invoke a model. Local eligibility ends at the recorded instant even
when poll, finalization, cleanup and heartbeat acknowledgements delay
physical slot reuse. Retry incomplete release through terminal recovery.

At each release-monitor poll, attempt one expired upload outside Workflow
lanes, including during Queue Pause. Use the deadline index and exclude
active local Runs, live claims and locked rows. Under the Run lock claim
and end the expired unaccepted generation with `stage_deadline_exceeded`
in one transaction. Acceptance checks the database clock under that same
lock. A phase change removes the upload from this pass. Use the existing
terminal release monitor to reconcile grants independently. Apply
[LIM-WRK-42](../platform/limits.md), [LIFE-WRK-7](../platform/lifecycle.md)
and [FAIL-SCH-21](../platform/failure-model.md). Reconsider the pass size
if observed expiry throughput cannot sustain admitted uploads.

**SCH-R198.** For [WFL-R115](../configuration/workflows.md), start the
common deadline at Run start. Cap all allocations and model work by the
same explicit Workflow stage timeout measured from that instant. An
admission, restart or release cannot extend it. Each Stage still uses its
own normal grant, admission and finalization protocol. A joined capture
with a matching private upload authorizes the first branch. Fence and
release the original allocation before starting it. No lane or model
reservation spans the sequence. Use SCH-R78 for each ordinary success
edge, including the last branch. Advance the reader position, accept
one exact output and release the finished reader in that transaction.
Use the accepted revisions and final fenced candidate for the join.
Never select a newer current revision. On a lost acknowledgement,
recover the committed successor or retry the pending progression.
A missing or mismatched required result fails the Run. Do not retry
a permanently invalid progression. Preserve cancellation and Queue
Pause. Permit no partial join, branch replay or second continuation.
