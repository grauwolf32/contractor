# Workflows

Requirement prefix: `WFL` · [Specification index](../README.md)

## Purpose and scope

A Workflow defines a reusable application security check or supporting
analysis as a sequence or graph of Stages. Workflows can run independently or
be selected by an [Audit](../audits/audits.md) as part of a broader assessment.

This document owns the Workflow definition: the `v1alpha1` document shape,
string parameters, presentation metadata, Stages and their `objective`,
`instructions`, Planner or Server operation selection, Worker `session` policy and Agent bindings,
the `on` transitions and their typed actions, the retry action and its attempt
count, the escalation action and the inline `executionConfig`,
Workflow input and output slots, Stage context and result artifacts, the slot
payload contract and media-type matching, the output-slot `primary` marker,
`workflowOutputs` mappings and the built-in workspace Workflow variants.

It leaves to other documents:

- the responsibility split between Workflow Scheduler, Planner and Worker, and
  the end-to-end path of one Run: [Overview](../overview.md);
- the configuration envelope, the `(kind, name, version)` identity, the
  `<id>@<version>` selector grammar, WorkflowCatalog loading and selector
  resolution, and the configuration-root text-resource ref contract used by
  Stage `instructions`: [Configuration catalog](catalog.md);
- AgentTemplates, the Workflow `spec.executionConfig`
  defaults, executionConfig layering and what an escalation override may
  select: [AgentTemplates](agent-templates.md);
- Runtime labels: [Runtime configuration](runtime-config.md);
- the WorkflowRun resource, Run creation and the Run snapshot:
  [Runs](../execution/runs.md);
- StageExecution lifecycle, transition decisions, retry eligibility, escalation
  attempt counting and pinning: [Scheduler](../execution/scheduler.md);
- Planner strategies: [Planners](../execution/planners.md); the runtime meaning
  of the `isolated` and `shared` session modes:
  [Worker](../execution/worker.md);
- Namespaces, reserved Namespaces, media-type grammar, Run input forks, and
  the transaction and lineage of the Workflow output binding:
  [Artifact store](../artifacts/artifact-store.md);
- the use of `primary` outputs in a Project:
  [Projects](../artifacts/projects.md);
- `context.workspace`: [Workspace](../tools/workspace.md);
- the code-analysis AgentTemplates used by the built-in Workflows:
  [Code analysis](../tools/code-analysis.md);
- the `auditTask` declaration of an Audit scan Workflow:
  [Audit scans](../audits/scans.md).

## Concepts

Terms are defined once in the [glossary](../glossary.md).

| Term | Meaning here |
| --- | --- |
| Workflow | A reusable, versioned definition of an application security check or supporting analysis as a sequence or graph of Stages. |
| WorkflowRun (Run) | The execution created by one Workflow invocation. |
| Stage | A Workflow node with one executor (Planner or Server operation), context, result contract and transitions. |
| Server operation | A registered deterministic operation that Scheduler calls directly under WFL-R89. |
| Entry Stage | The Stage named by `entryStage`, where the graph starts. |
| Outcome | The transition key selected from the Stage result or interruption, including the optional `summarized` branch (WFL-R38). |
| Transition action | The one typed action an outcome selects: `next`, `retry`, `escalate`, `succeed` or `fail`. |
| Workflow parameter | A named string input declared in `spec.parameters`. |
| Input slot / output slot | A named public artifact slot of the Workflow, declared in `spec.inputs` / `spec.outputs`. |
| Context artifact | A Stage-local name bound to a versionless RunScope `(namespace, name)` in `context.artifacts`. |
| Result artifact | A Stage-local name in `result.artifacts` that may appear as a key of `StageResult.artifacts`. |
| `workflowOutputs` | The Stage's explicit mapping from Workflow output slots to its result artifact names. |
| Primary output | An output slot marked `primary: true`: a canonical user-facing result. |
| Logical Agent name | The key of a Stage `agents` mapping, visible to Planner. |
| Stage Agent binding | An AgentTemplate selector with optional artifact and Memory namespaces and context management for a logical Worker. |
| Session policy | The session mode shared by the Workers of a Planner Stage. |
| Presentation metadata | Optional authored Catalog strings (`displayName`, `description`) with no execution semantics. |

## Model

### Workflow document

A Workflow definition declares:

- named string input parameters with required/optional status;
- named input artifact slots, including required/optional status and accepted
  media types;
- named output artifact slots, their acceptance contract and optional
  Project-recommendation `primary` marker;
- Stages, dependencies and product transition/escalation rules.

```mermaid
flowchart TB
    W["Workflow: apiVersion, kind, metadata.name, metadata.version"] --> S["spec"]
    S --> PA["parameters?: name to {required}"]
    S --> IN["inputs?: slot to {required, mediaTypes}"]
    S --> OU["outputs?: slot to {required, mediaTypes, primary?, projectMaterial?}"]
    S --> PR["presentation?: {displayName, description}"]
    S --> EN["entryStage: Stage name"]
    S --> ST["stages: Stage name to Stage"]
    S --> TM["stageTimeoutSeconds?"]
    ST --> EX{"Choose one executor"}
    EX --> PL["planner: exact selector"]
    PL --> OB["objective and instructions.ref"]
    PL --> SE["session?: isolated or shared"]
    PL --> AG["agents: template, namespace?, memoryNamespace?, contextManagement?"]
    PL --> PC["plannerContextManagement? for Streamline and Router"]
    PL --> WS["context.workspace?"]
    EX --> OP["operation: ref and arguments"]
    OP --> OO["objective? defaults to operation ref"]
    ST --> CX["context.artifacts?"]
    ST --> RE["result?.artifacts: name to {required, mediaTypes, from (omitted only by a workspace export slot, WFL-R63)}"]
    ST --> WO["workflowOutputs?: output slot to result name"]
    ST --> ON["on: succeeded, failed, interrupted and optional summarized or conflict"]
```

A Workflow `spec` may also carry `executionConfig` defaults
([AgentTemplates](agent-templates.md)) and, for an Audit scan Workflow, an
`auditTask` declaration with `auditTask.contract` (for example
`openapi-scan@1` or `web-scan@1`) and `auditTask.stage` ([Audit scans](../audits/scans.md)).

### Bounded repeat

An optional `spec.repeat` compiles a bounded sequence into ordinary Stages:

```yaml
repeat:
  maxIterations: 3
  stages: [select, measure, update]
  state:
    name: state
    initial: {namespace: producer, name: proposals}
    next: {namespace: update, name: proposals}
  until: {artifact: decision, field: kind, equals: stop}
  onStop: stopped
  onExhausted: exhausted
```

Body and exit contexts consume the carried state with
`{repeat: state, required: true}` instead of `namespace`/`name`. The first body
Stage returns the stop-check JSON. Its ordinary success proceeds to the second
Stage; the last body Stage names `onExhausted` in its authored success transition.
The two exit Stages are distinct terminal success paths, commonly ordinary
`artifact-copy@1` operations publishing the final state. The stop exit receives
state entering the iteration; the exhausted exit receives the final updated state.

**WFL-R102.** One Workflow may declare one non-nested repeat, with 1–16 iterations
and 2–8 ordered, distinct body Stages (LIM-WFL-14). All entries go through the first
body Stage. An optional linear prelude precedes it. Both named exits must exist,
be outside the body and terminate successfully. Failure paths in prelude, body
and exits terminate, directly or after an ordinary bounded retry. Summary
escalation and `auditTask` are not supported inside this construct. Arbitrary
`next` cycles remain invalid. Body Stages cannot bind Workflow outputs; exit
Stages do so under the ordinary path-sensitive output rules.

**WFL-R103.** Repeat state declares one required initial binding from a Workflow
input or the prelude and one required result of the last body Stage. Body-owned
result namespaces are distinct, including the exit namespaces. Fixed Workflow inputs
and earlier prelude results remain available. Within an iteration a body Stage
may bind only earlier body results or the explicit carried state as context. The stop
exit sees the first Stage's result and the state entering that iteration.
The exhausted exit sees the completed body and final updated state. Compilation
rejects a required binding unless its exact namespace and name identify a
required input or a required result already available on that path. Compilation
rewrites Stage and produced namespace identities to `r<iteration>_<name>`;
authored collisions or names exceeding their existing grammar limits are invalid.
The first iteration carries the initial binding; each later iteration carries
the preceding last Stage's output. Unique namespaces plus ordinary exact Stage
context pinning preserve revisions without a mutable current-state pointer.

An explicit `memoryNamespace` on a body Agent stays literal across every
iteration (WFL-R25). The compiler rejects collisions with generated names.
Omitting the field keeps the notes local to the expanded Agent namespace.
Memory survives a retry, so use the required state and result artifacts for
decisions, exact evidence, and stop conditions. Use notes for observations
that the next iteration should consult. Memory does not carry a model session.

For example, the following bindings on two different body Stages share notes
when both templates select the relevant operations from `memory-tools@1`.

```yaml
# Excerpt from spec.stages
check:
  agents:
    worker: {template: researcher@1, namespace: check, memoryNamespace: journal}
update:
  agents:
    worker: {template: researcher@1, namespace: update, memoryNamespace: journal}
```

The first two iterations publish results under `r1_check`, `r1_update`,
`r2_check` and `r2_update`. Their MemoryTools use `journal` throughout.
An exit Stage can opt into that same notebook. A separate Run starts empty.

A repeat may declare one `companion` with the same three fields as `state`.
Use a distinct name and distinct initial and next bindings. Its initial
binding must also be guaranteed before the body, and its next binding
must be a required result of the **first** body Stage. Both aliases refer
to the entering pair throughout the iteration and at the stop exit.
Both advance at the next iteration or the exhausted exit. This permits
one checked document and its gate report to travel together, without a
second copy of the document. Ordinary resolved bindings still pin all
reads. No new mutable state is introduced.

**WFL-R104.** `until` selects a required `application/json` result of the first
body Stage, a top-level field (1–64 ASCII name characters) and a nonempty UTF-8
string comparison (at most 128 bytes). It has no expression or nested path
language. The compiled first Stage retains `resultGate` with `artifact`, `field`,
`equals` and `nextStage`; a match takes that ordinary next transition, otherwise
`actionGate` applies when declared, or `on.succeeded` without a call.
Missing, malformed, duplicate-key, oversized or non-string
condition data is a permanent result contract violation. Other JSON fields are
allowed. The exact result is limited to 32 KiB before payload retrieval.

**WFL-R105.** The immutable expanded graph is execution authority: at most 145
repeat/exit Stages plus the authored prelude, within the existing 2 MiB snapshot
limit. Each iteration has an independent ordinary Stage identity; retry attempts
retain their existing meaning. Stage execution defaults and per-Stage overrides
are copied to each generated Stage. Native deadlines, model budgets, receipts,
cancellation, retention and deletion apply. Public read models show both possible
success edges. Studio shows the declared repeat bound and both exits; Server
validation owns compilation and publication.

The user selected this boundary on 2026-12-14. Workflow declares the
cycle, Server owns its lifecycle and Workers return domain artifacts.
A bounded graph reuses atomic progression and carries one artifact
through the loop. Revisit dynamic scheduling only for a caller whose graph
cannot be bounded at Run creation.

### Run token accounting

**WFL-R109.** An optional `spec.tokenBudget` object pins `maxTotalTokens`
and `verificationReserve` (default zero) for the entire Run. Both are exact
nonnegative integers and the reserve cannot exceed the limit. The limit
applies across the prelude, repeat iterations, retries and final output.
A callee with its own limit must match the parent selection. Control flow
does not replenish tokens. See [Run admission](../execution/runs.md#RUN-R116).

**WFL-R110.** In a budgeted Workflow every modeled Stage declares
`tokenGrant` with a nonnegative `planner` sublimit, an `agents` map of
positive sublimits keyed by modeled logical Worker name and a boolean
`verification` (default false). A model-free Planner has a zero share.
Declare no grant for a fully model-free Stage. The sum must fit one exact
integer. Include all planned finalization and auxiliary calls in each
participant's share. Grants are accounting reservations. They do not prove
a pre-send provider limit. Escalations changing participants are unsupported.

### Pinned Workflow calls

**WFL-R106.** An authored Workflow can declare one non-entry `call` Stage
and `spec.actions` with one to eight distinct alias keys. The explicit
Worker selection form is defined in WFL-R113. In the shared-input form
each value contains
`workflow` with an exact installed selector. Only for a
[SOP-R37](../execution/server-operations.md) producer, also require `kind`
on every alias. Pin the sum of all participant grants in each callee and
verify it on snapshot read. Each paid Stage must match its action's
verification class. Reject paid retry paths in those callees. Use
`decision.kind` for the stop test and `decision.action` for dispatch.
The call requires
`selector: {artifact: copied, field: action}` with the name of a required
JSON result of its single success predecessor and a top-level field.
In the shared-input form its only optional field is `checkWorkerResults: true` (WFL-R99). Omission
preserves the ordinary private handoff. The compiler copies the selection
to `checkBeforeNext` on every private Stage of every action and iteration.
It does not change the pinned child, join, token grants or model selections.
Reject a partial or unsupported checked path at graph validation.
The Stage has required `context.artifacts` bindings by callee input name,
one required `copied` result with explicit `from` and an ordinary success
continuation. Failure paths terminate, possibly after bounded retry. In a
repeat, place the call after its producer in the body. The repeat stop
condition takes precedence and needs no action. When both select the same
Stage result they use distinct fields in that one exact revision.

**WFL-R107.** When [SOP-R43](../execution/server-operations.md) is enabled,
require identical evidence, calibration and origin literals across all
compiled decisions. Start at the selecting Stage with the initial state
from Workflow inputs. Carry the exact update and source into each subsequent
selection and the sole terminal `finish`. Each early exit copies the
corresponding decision directly to a Workflow output and succeeds.
The exhausted exit publishes its final decision directly. Neither exit
may dispatch another action. Validate these bindings on snapshot read too.

Resolve every choice at publication and snapshot creation,
including an inactive choice. A target has one to eight linear isolated
Stages, no nested calls, repeat, Audit role, scan planning, summary or
escalation. Stage timeout and subtask limits must match the caller exactly.
The shared-input form also requires identical parameter declarations. Require matching media and required slots, with
ordinary inputs from the parent inputs or producer results. A research
call may also forward `state` when the required binding is exactly the
current SOP-R37 producer's carried JSON state. This grants no access to
other earlier results. An SOP-R42 update requires the same state and
source, the producer's decision and the selected joined result, or the
exact preceding comparison and its selection and tree. Internal reads
must follow explicit required outputs. Each terminal maps one required
Workflow output `result`. Reject private namespace collisions, including caller
Memory selectors. An inlined callee receives its call prefix on both its
ordinary namespaces and explicit Memory selectors. Keep the
pinned template, model, execution policy and placement requirements of
every expanded Stage. Bound the total graph with calls to 145 Stages
including copies and all alternatives, and the snapshot to 2 MiB.

**WFL-R108.** The producing Stage stores `actionGate` with artifact, field
and a closed table of aliases, exact Workflow or AgentTemplate refs, resolved content digests
and target Stage names. Check the same 32 KiB JSON contract as WFL-R104.
Missing, unknown and malformed choices fail before dispatch. The ordinary
success fallback is fail. Only the selected branch can execute. A final
`artifact-copy@1` in that branch binds the selected result at the shared
per-turn location before continuing. All Stages use the parent Run's
existing transition receipt, cancellation and retention. Resuming a Run
uses its pinned graph without a new catalog lookup.

**WFL-R113.** For model selection use one isolated `passthrough@1` predecessor
with one [TLS-R50](../tools/toolsets.md) Agent, one required
`application/json` result named `decision` at its own `decision` binding and
no summarizer. The call declares `selector: {artifact: decision, field: action}`,
`arguments: {field: arguments}` and an explicit `visibleParameters` list
(possibly empty). Only declared, distinct caller names are visible. The
entry-only parameter of [SOP-R38](../execution/server-operations.md) is
unavailable both for visibility and for child arguments. A repeat can test
`kind` for `stop` on this same result. Other stop tests are invalid.
Use one mode for the whole table. Resolve every alternative before admission.

Each choice has an explicit `inputs` mapping from local name to required
call-context alias. Use required, type-compatible ordinary Workflow inputs.
A `workflow` target declares its own nonblank `spec.description` and an
explicit `parameters` map. Bind each required child name once. Each binding
selects a string `literal` with `value`, a caller `parameter` with `name`,
or a `decision` with no other data. A required binding cannot depend on an
optional caller value. Omit absent optional values. Check fixed bindings at
Run admission, including unselected choices. Validate the complete projection
when selecting. No implicit inheritance, templating or coercion is allowed.

An `agent` target pins the exact template and its description, an objective,
an instruction ref, a required `task` from `decision` with description and
positive maximum length, and one `result` with name and media types.
Compile one ordinary isolated passthrough Stage with logical Agent `worker`,
the caller's Worker execution defaults and its own grant when budgeted.
Use the real template digest and selector in the gate. A target is either
a Workflow or an AgentTemplate. The public gate shows identity, digest and
continuation. It omits the private mapping and menu.

For this mode allow isolated single model Workers without active-check
tools or workspace side effects and fixed-argument Run-local
`artifact-copy@1`, `document-validate@1` and `manifest-check@1` transformations.
A pinned Workflow may contain only an operation. With no open fields its
function and structured alternative both take an empty argument object.
Decision strings are Worker parameters only. They cannot override the
pinned operation, its inputs or arguments, select a Project write, a tool
Worker, a model, a credential or an output binding.
Use the ordinary join and release the scope after the copy. The Scheduler
owns transitions, so no Worker holds a slot while waiting for another.
Reconsider the restricted operation set only with a caller and a verified
input, effect and recovery contract.

### Outcomes and transition actions

```mermaid
flowchart LR
    SR["StageResult"] --> SUC["succeeded"]
    SR --> FAI["failed"]
    TE["StageTermination"] -->|otherwise| INT["interrupted"]
    TE -->|permanent document conflict and declared handler| CON["conflict"]
    CON --> A4["next or fail"]
    SUC --> A1["next, succeed or fail"]
    SR --> SUM["Trusted incomplete summary"]
    SUM -->|on.summarized present| ESC["Strategy escalation"]
    SUM -->|otherwise| FAI
    FAI --> A2["next, retry, escalate or fail"]
    INT --> A3["next, retry, escalate or fail"]
    CAN["Run cancelling"] -.-> NO["on transitions not evaluated"]
```

### Artifact contract levels

Workflow artifact contracts have three distinct levels:

- `spec.inputs` and `spec.outputs` declare the public input and output slots of
  the reusable Workflow;
- `stage.result.artifacts` declares the Stage-local artifact names that may
  appear as keys in its `StageResult.artifacts` and the versionless RunScope
  binding used to resolve each Worker or Server operation output;
- `stage.workflowOutputs` explicitly maps Workflow output slots to those
  Stage-local result names.

```mermaid
flowchart LR
    RQ["Run request: bindings only for declared input slots (required ones must be supplied)"] --> IS["RunScope inputs/input-slot"]
    IS --> CA["context.artifacts: Stage-local name to namespace/name"]
    CA --> AG["Logical Agents write in their Stage Agent Namespaces"]
    AG --> RA["result.artifacts: name with versionless from namespace/name"]
    CA --> OP["Server operation with declared bindings"]
    OP -->|"successful output"| RA
    RA --> SR["StageResult.artifacts: exact versioned ArtifactRef"]
    SR -->|"workflowOutputs, accepted success, Run running"| OS["RunScope outputs/output-slot"]
```

## Requirements

### Workflow definition

**WFL-R1.** One Workflow invocation creates one `WorkflowRun` (`Run`).

**WFL-R2.** A Workflow definition declares named input and output slots.
The reusable definition owns these slot contracts; concrete input and output
bindings belong to one WorkflowRun, not to the reusable Workflow definition.

**WFL-R98.** Optional `spec.stageTimeoutSeconds` selects the execution allowance
for each Stage attempt, including retries and explicit resumptions. It is an
integer from 1 to 3600 seconds (LIM-WFL-13). Explicit null, zero, negative,
fractional and non-integer values are invalid. Omission uses the Server's
`plannerTimeout`, whose default is 30 minutes. The selection is retained in the
immutable Workflow snapshot and copied exactly to every derived Stage snapshot;
readers reject drift. Published changes need a new Workflow identity.

The Scheduler computes the absolute deadline from that attempt's `admitted_at`;
queue waiting consumes no execution allowance and recovery does not reset it.
A durable owner wait freezes the remaining allowance under
[SCH-R195](../execution/scheduler.md). The closed form and its immediate
reader are validated together under [SOP-R47](../execution/server-operations.md),
including after expansion of calls.
Summary continuation applies the smaller of this allowance and its own explicit
`deadlineSeconds`. Modeled Planners and Server operation Stages honor the same
selection. Individual model requests, call/token limits, cleanup, heartbeats,
Eval member deadlines and whole-Audit deadlines remain independent. This is not
a whole-Run budget or an Eval concurrency setting.

```yaml
spec:
  stageTimeoutSeconds: 3600
```

**WFL-R87.** Optional `spec.maxSubtasks` selects the maximum number of
subtasks in each modeled Planner invocation of this Workflow. It is an integer
from 1 to 1000; omission has the contract-defined meaning 32. Explicit null,
zero, negative, fractional and non-integer values are invalid. The selection is
retained in the Workflow snapshot and copied exactly to every derived Stage
snapshot. Streamline, Router, retries, manual resumptions and summary
continuation use that immutable selection; it is not a Workflow-wide aggregate
counter. Shipped defaults remain unchanged when the field is omitted.

```yaml
spec:
  maxSubtasks: 64
```

The shared plan controller and retained Planner session enforce the effective
count. The independent model-call, token and deadline limits, the 2 MiB
Planner session state ([LIM-PLN-9](../platform/limits.md)) and the WebSocket
frame-size limits continue to apply; increasing this count does not
raise another budget. Oversized event frames retain the existing resync and
HTTP snapshot recovery behavior.

**WFL-R3.** The `v1alpha1` schema is an explicit state-machine graph
with a versioned document envelope, exactly one entry Stage (LIM-WFL-1), a
mapping of stable Stage names and Stage-local typed transitions.

WorkflowCatalog resolution of the `planner`, `template` and escalation
execution selections into exact refs, the rejection of unknown or
ambiguous selectors, the Run snapshot that stores the resolved refs and the
rule that Scheduler never re-resolves the authoring strings while executing a
Run are owned by [CAT-R29 to CAT-R35](catalog.md).

### Parameters

**WFL-R4.** `spec.parameters` is a mapping of stable parameter names to
string-slot contracts. Each contains the mandatory boolean `required`
without a default. Optional `description`, `minLength`, `maxLength` and `enum`
constrain direct and bound values alike (LIM-WFL-17). Compare without
trimming, case folding or normalization. An open decision field requires a
nonblank description and a finite enum or explicit maximum length. Enum
values must also satisfy the length constraints. Optional `spec.description`
(up to 2000 code points) describes when to select this Workflow and is
independent of presentation metadata.

**WFL-R5.** `v1alpha1` has no parameter type declaration, because
every accepted parameter value is a string.

### Presentation metadata

**WFL-R6.** A Workflow may carry an optional `spec.presentation` object of
authored Catalog metadata with no execution semantics.

**WFL-R7.** When `presentation` is present, `displayName` and
`description` are both mandatory, strict UTF-8 and non-whitespace.
`displayName` is at most 160 Unicode code points (LIM-WFL-2) and `description`
at most 2000 Unicode code points (LIM-WFL-3). Unknown fields are invalid.

**WFL-R8.** The loader preserves the authored strings rather than
trimming or interpolating them; the length limits and the non-whitespace check
are validation only.

**WFL-R9.** The resolved `presentation` object is part of the complete
immutable Workflow definition and is persisted in every new Run snapshot.

**WFL-R10.** `presentation` does not alter the graph, inputs,
outputs, Planner prompts, placement or any other execution behavior.

**WFL-R11.** A persisted snapshot or authoring document without
`presentation` decodes with presentation absent and retains its existing
serialized shape.

**WFL-R12.** `presentation` is Workflow content, not separately editable
metadata: adding or changing it changes the exact `(name, version)` like any
other content change, under [CAT-R44](catalog.md) and, for the pre-production
shipped catalog, [CAT-R74](catalog.md).

**WFL-R13.** `presentation` does not introduce a Workflow digest; the
complete durable Run snapshot remains execution authority
([CAT-R34](catalog.md), [RUN-R24](../execution/runs.md)).

### Stages

**WFL-R14.** A Stage declares:

- either a Planner with one literal objective, Stage-specific instructions,
  exact factory/version and one or more uniquely named Worker bindings, or a
  registered Server operation under WFL-R89;
- its Stage context and references to available Run artifacts;
- named result-artifact slots and their required/optional and media-type
  contracts.

**WFL-R116.** A Planner Stage with at least one Podman Worker may
specify `sandboxEnvironment: math@1` using an installed exact selector
([CAT-R91](catalog.md)). Validate the binding at authoring and publication.
The resolved Stage owns the selector and platform digests in the Workflow
snapshot and StageExecution. Retry, repeat, nested expansion and resume use
that value without a new catalog lookup. A call cannot override the callee.
Apply it to all `podman@1` and `podman-network@1` Workers on that Stage only.
Omission uses the fixed operator image. Null, unknown selectors, raw image
references, operation Stages and Stages without Podman Workers are invalid.
Profile and workspace requirements remain [EXE-R21](../tools/code-execution.md).

**WFL-R89.** A resolved Stage selects exactly one of `planner` or `operation`.
An authored `call` expands before execution (WFL-R106–WFL-R108).
`operation` is a non-null object containing an exact registered `ref` and an
`arguments` map. Arguments reuse the shared literal/parameter binding grammar;
artifact inputs use required `context.artifacts` aliases. A parameter argument
names a declared required Workflow parameter or supplies an explicit default.
The operation's registered contract validates argument/input/output names.
Operation Stages forbid Planner instructions, Worker bindings, model selections,
workspace and shared sessions. `objective` is optional for this variant and
resolves to the operation ref when omitted; the persisted session marker is
`isolated`, without creating a Worker session. An operation cannot summarize.
Common context pinning, result media types, explicit `from`, Workflow output
mappings and transitions remain in force. Execution and recovery are owned by
[Server operations](../execution/server-operations.md), never Planner.

**WFL-R90.** A Stage whose Planner is `streamline@1` or `router@1` may declare
`plannerContextManagement`, a strict union whose `strategy` selects the branch.
`strategy: none`, the default when the member is omitted, accepts no other
field and keeps the whole Planner conversation. `strategy: compact@1` requires
an `instructions.ref` resource pinned by digest like Planner instructions
(WFL-R19), and accepts
`contextWindowRatio` (exclusive 0 to 1, default 0.75, LIM-PLN-10),
`keepRecentGroups` (1 to 16, default 4, LIM-PLN-11) and `maxCompactions` (1 to
16, default 8, LIM-PLN-12). A null member, a null or unknown field, a
duplicate key, a mixed branch, a Planner summarizer or terminal setting and any
other strategy are invalid. The member is invalid on a `passthrough@1`, other
model-free or operation Stage. The context block forbids `modelPolicy`, including
null or a value inherited through YAML merge. Workflow executionConfig must
select its effective `compactorModelPolicy` (TPL-R117); there is no context-block
base policy. `compact@1` also requires the Stage's effective
Planner ModelPolicy to declare `contextWindowTokens` with `maxOutputTokens`
below it; the compactor policy rules are TPL-R118. The resolved Stage carries
the `compact@1` branch with every default made explicit and no member for
`none`. For Planner Stages the public read model always shows the branch,
including `{strategy: none}`. Server operations omit it. Runtime execution is owned by
[Planners](../execution/planners.md#context-compaction) (PLN-R125).

Native YAML anchors, aliases and merge keys may reuse an authored Planner block
within a Workflow file. They are resolved by the YAML parser before ordinary
closed-shape validation and exact pinning. Resolved snapshots contain the full
independent policies and never require a YAML reference resolver.

**WFL-R15.** Every Planner Stage declares a mandatory non-empty literal
`objective` and one mandatory Planner-instruction resource ref,
`instructions`:

```yaml
objective: |
  Produce an OpenAPI description that matches the service implementation.
instructions:
  ref: instructions/build-openapi.md
```

**WFL-R16.** `objective` states the Stage-specific desired outcome.
The resolved `instructions` text gives Planner Stage-specific operating
guidance and constraints, including how the logical Worker names may be used.

**WFL-R17.** Scheduler performs no parameter interpolation, expression
evaluation or prompt-template rendering in `objective` or the resolved
`instructions` text.

**WFL-R18.** A Planner Stage rejects empty or whitespace-only objective or
instruction text. WFL-R89 defines the objective for a Server operation.

**WFL-R19.** The Stage `instructions` object is a configuration-root
instruction resource ref; its shape (exactly one `ref`, not an ArtifactRef),
grammar, resolution and confinement to the configuration root are owned by
[CAT-R36 to CAT-R39](catalog.md).

**WFL-R20.** `objective` and `instructions` are semantic input, not
executable policy. Scheduler does not try to infer success from their text,
and they cannot override result contracts, Workflow transitions, budgets,
artifact grants, RuntimeSettings or platform safety constraints.

**WFL-R21.** Worker-wide reusable behavior remains in the selected
`AgentTemplate`; Stage instructions do not mutate that template.

### Stage Agent bindings

**WFL-R22.** Each Planner Stage declares at least one logical Worker
(LIM-WFL-4). Its `agents` mapping associates each name with an object
containing `template` and optionally `namespace`, `memoryNamespace` and `contextManagement`
(WFL-R91). The authoring schema has no list or scalar shorthand. A Server
operation has no Worker bindings (WFL-R89).

```yaml
agents:
  oas_builder:
    template: openapi_builder@1
    namespace: oas
  reviewer:
    template: openapi_validator@1
```

**WFL-R23.** The mapping key remains the stable logical name visible
to Planner and the key of the resolved binding. Physical placement is
independent of this name.

**WFL-R84.** Stage names and logical Agent names use the shared name grammar
`[A-Za-z0-9][A-Za-z0-9_.-]*` of at most 128 characters (LIM-WFL-8), the public
`ConfigId` schema in which the public API and Operations show them. The rule
applies wherever a name is declared or referenced: `stages` keys,
`entryStage` and `next` targets; `agents` keys, the Stage and Agent keys of a
Workflow `executionConfig`, the `agents` keys of an inline escalation override
and of an escalation `executionConfig`, `scanPlan.tools[].worker`, and an
AuditProfile `workerCompletion` Stage and Agent. WorkflowCatalog rejects any
other name at load, a persisted Workflow or Stage snapshot carrying one is
invalid on read, the Workflow transition schemas
and the private AllocationSpec `logicalAgentName` use the same grammar,
Control Plane rejects a placement binding outside it, and a Planner dispatch
and the Run events that record it accept only such a Worker name. So every
allocation Operations shows and every dispatch the Run detail shows has a
valid logical Worker name.

**WFL-R24.** `template` is an exact versioned selector
([CAT-R18 to CAT-R22](catalog.md)). Each
[resolved binding](../../../internal/config/resolved/types.go) stores
the full template with its digest-bearing `AgentTemplateRef`
([AgentTemplates](agent-templates.md)), the effective `namespace`,
any explicit `memoryNamespace` and the explicit `contextManagement` selection
(WFL-R91). The public Workflow detail exposes the same selections.

**WFL-R25.** `namespace` defaults to the mapping key (`name`) and
sets the ordinary artifact namespace. An optional `memoryNamespace` selects
the namespace used exclusively by [MemoryTools](../tools/memory.md) and
the corresponding Planner operations. Omission selects the resolved
`namespace`. A supplied value must be a non-reserved Agent namespace string
(WFL-R84, ART-R114) and the template must select `memory-tools@1` with at
least one operation. Reject invalid selections at load and snapshot read.
The selector grants no additional operations and does not change ordinary
artifact bindings, workspace, completion, result slots or session policy.

**WFL-R26.** Mapping order has no execution semantics. Names are
unique by construction; WorkflowCatalog also rejects duplicate YAML mapping
keys before schema validation rather than accepting a parser's last value.

How Scheduler resolves and carries each binding's effective Namespace
([ART-R27](../artifacts/artifact-store.md)), the Run-reserved Namespaces and
their access rules ([ART-R14](../artifacts/artifact-store.md)), the rule that
`inputs`, `outputs` and `skills` cannot be selected as an Agent Namespace
([ART-R16](../artifacts/artifact-store.md)), and the uniqueness of the
Namespaces of specialized namespace-bound toolsets within one Stage, with
deliberate reuse by a later Stage ([ART-R29](../artifacts/artifact-store.md)),
are owned by the Artifact store.

### Worker context management

**WFL-R91.** Each object-valued Agent binding has one closed
`contextManagement` selection: `template@1`, which keeps exactly what the
AgentTemplate defines (its terminal summarizer or none), or `compact@1`, which
lets an isolated Worker compress old history and continue the same subtask.
Omitting the member in authored YAML normalizes to `{strategy: template@1}`.
Resolved bindings, Workflow and Stage snapshots, AuditProfile-embedded
Workflows and the public Workflow read model always carry the explicit
strategy; snapshot readers never infer it, and a snapshot without it is
invalid (no legacy reader). `template@1` has no other member.

```yaml
agents:
  analyst:
    template: workspace_taint_analyst@1
    contextManagement:
      strategy: compact@1
      instructions:
        ref: instructions/worker-compaction.md
      includeReasoning: false
      contextWindowRatio: 0.75   # default
      keepRecentGroups: 4        # default
      maxCompactions: 8          # default
```

**WFL-R92.** `compact@1` resolves an exact `compactorModelPolicy` through
Workflow executionConfig or its canonical default (TPL-R117), an `instructions.ref` resource and an explicit YAML boolean
`includeReasoning`; a quoted or otherwise textual value is invalid.
`contextWindowRatio` (LIM-WFL-11), `keepRecentGroups` (LIM-WFL-10) and
`maxCompactions` (LIM-WFL-9) default during resolution and are explicit
afterwards. The compactor policy satisfies the one compactor ModelPolicy rule
([TPL-R118](agent-templates.md)) that Planner compaction also uses. The
instruction text is non-blank and at most 8,000 Unicode characters
(LIM-WFL-12). The effective Worker ModelPolicy must define
`contextWindowTokens` and `maxOutputTokens`. A `compact@1` binding wholly
replaces the template summarizer, its instructions, ratio and
`cumulativeBudget` for that binding only; the AgentTemplate and its digest do
not change. Both Worker call windows renew only at a committed checkpoint
(WRK-R185/R186); Planner admission remains cumulative under PLN-R127.

**WFL-R93.** Configuration resolution rejects `compact@1`, instead of
falling back to terminal summarization, for: a model-free (`tool@1`) template;
a Stage with `session: shared` (until shared compaction is specified); a Stage that declares
`on.summarized`; and an effective `workers.summarizerModelPolicy` selection,
which would have no consumer. The same combinations are rejected when a
persisted snapshot is read and when an allocation is admitted
([WRK-R184](../execution/worker.md)).
Isolated Audit completion permits `compact@1` under
[AWC-R130](../audits/worker-completion.md#AWC-R130); its effective terminal
summarization remains prohibited.

Every modeled Worker binding requires a compatible effective main
`modelPolicy` from Workflow executionConfig. A binding using terminal
summarization also requires an effective `summarizerModelPolicy`.
The loader supplies the canonical auxiliary budget for an enabled consumer
when omitted under [TPL-R112 and TPL-R117](agent-templates.md). New shipped
versions must omit redundant canonical summary and compactor selectors
when inheritance, behavior and budget are identical. Remove empty selection
leaves after omission. Preserve explicit exceptions and any selector needed
to override a different inherited policy. Neither selection falls back to
AgentTemplate. A small model and a stronger model can therefore use the
same exact template in different bindings or Workflows (TPL-R15, TPL-R112).

**WFL-R94.** Resolution pins the compactor policy body, the instruction
ref, digest and text and every resolved member into the Workflow, Run, Stage
and allocation snapshots. The inherited inference source is captured at execution
resolution under [TPL-R121](agent-templates.md). Later changes to server
or Project defaults cannot retarget it. A changed policy or instruction text therefore
changes the Workflow digest, and an AuditProfile embedding the Workflow reports
it like any other pinned dependency.

**WFL-R95.** What the Worker does with a `compact@1` selection is owned by
[WRK-R184 to WRK-R195](../execution/worker.md). A continuation that ends in
a valid result is an ordinary Stage result with `summarized: false`;
`compact@1` never produces a summary artifact, a `summarized` outcome or a
Planner handoff.

### Worker session policy

**WFL-R27.** All Worker bindings of a Planner Stage share one `session`
policy. The separate Runtime Planner allocation always uses an isolated
session ([CTL-R174](../execution/control-plane.md)). A Server operation
retains the `isolated` marker without creating a session (WFL-R89).

```yaml
session: isolated  # or shared
```

**WFL-R28.** The authoring field is optional only to keep
ordinary Workflow YAML concise. Omission in a newly loaded Workflow resolves to
`isolated` before the resolved Workflow can be snapshotted.

**WFL-R29.** An explicit value must be the exact YAML string
`isolated` or `shared`; null, an empty or unknown string, a number, a sequence
or a mapping is invalid.

**WFL-R30.** Resolved Workflow and Stage snapshots and the
public Workflow read model always contain the effective value.

**WFL-R31.** The policy is immutable Stage semantics. Retry and
escalation create new StageExecutions and allocations but retain the Stage's
selected mode; an executionConfig override cannot change it.

**WFL-R32.** Planner, its dispatch tools and
`StageContentRequest` carry no session override, reset operation or ADK
session identifier.

**WFL-R33.** Persisted execution authority must contain the
explicit `isolated` or `shared` value in every Stage, including Workflows
embedded in AuditProfile snapshots. Missing, null, empty, unknown and
non-string values are invalid.

**WFL-R34.** Snapshot readers never infer a session mode or
repair the stored authority. Snapshots written before this field existed are
unsupported.

What each mode means for Worker conversations, including Router Stages, is
owned by [WRK-R65](../execution/worker.md).

### Transitions

**WFL-R35.** `entryStage` must name one key in `stages`.

**WFL-R36.** In `v1alpha1`, `on` must contain `succeeded`, `failed`
and `interrupted`, each with one action object. Optional keys are
`summarized` (WFL-R86) and `conflict` (WFL-R100). Null and unknown
branches are invalid.

**WFL-R81.** Each transition selects exactly one typed action: `next`,
`retry`, `escalate`, `succeed` or `fail`.

**WFL-R37.** There are no ordered rules, error-code predicates,
expression language or implicit fallback in `on`.

**WFL-R82.** A future schema version may add ordered predicates without
changing snapshots validated as `v1alpha1`.

**WFL-R38.** A StageResult selects `succeeded` or `failed`; a
StageTermination selects `interrupted` except for WFL-R100. `cancelled` is intentionally absent,
because it is handled only by the enclosing WorkflowRun cancellation path.
The trusted incomplete summarized result selects `summarized` when declared,
otherwise `failed`; summary retention is independent of that selection
([SCH-R171](../execution/scheduler.md)).

**WFL-R39.** Workflow cancellation is not a graph edge: once the Run is
`cancelling`, Stage cancellation does not evaluate `on` transitions
(FAIL-WFL-1).

**WFL-R40.** Action validity is constrained by outcome:

- `succeeded` allows `next`, `succeed` or `fail` (WFL-R97);
- `failed` allows `next`, `retry`, `escalate` or `fail`;
- `interrupted` allows `next`, `retry`, `escalate` or `fail`;
- `summarized` allows only the strategy escalation of WFL-R86;
- `conflict` allows only `next` or `fail`.

**WFL-R100.** Only `document-merge@2`, `document-rebase@1` and
`document-apply@1` may declare `on.conflict`. It selects the action for a
permanent `conflict` interruption. Without it, `on.interrupted` applies.
The branch participates in target, cycle, reachability and required-output
checks exactly as an interruption. Only successful results map Workflow
outputs. After a merge or rebase a handling Stage can select the Run-local conflict
report of [SOP-R24](../execution/server-operations.md) as ordinary context.
A stale apply produces no edit report. The same
pinned edits cannot resolve the conflict by retry or escalation.

**WFL-R41.** `next` names another Stage, and every `next` target must
exist.

**WFL-R42.** `retry` and `escalate` create a new StageExecution for the
same Stage rather than reopening the prior attempt.

**WFL-R43.** Every graph path must reach `succeed`, `fail` or a
bounded retry or escalation exhaustion action.

**WFL-R44.** Arbitrary cycles through `next` are rejected in
`v1alpha1`; the only permitted cycles are explicitly bounded `retry` and
`escalate` actions. The bounded repeat authoring construct (WFL-R102) compiles
to an acyclic graph before validation and execution.

Rationale: this leaves a direct mapping to a future block editor without
introducing a second Scheduler DAG.

How Scheduler records the transition decision for an outcome and commits the
progression is owned by [Scheduler](../execution/scheduler.md).

### Retry action

**WFL-R45.** The only `v1alpha1` retry form is:

```yaml
retry:
  maxAttempts: 3
  then:
    next: fallback
```

**WFL-R46.** `maxAttempts` is an integer greater than or equal to two
(LIM-WFL-5) and counts the initial StageExecution. Thus `maxAttempts: 3`
permits at most two new retry executions.

**WFL-R47.** Every retry creates a new StageExecution with the next
attempt number, a `previous_execution_id` pointing to the prior attempt and,
after successful preparation, new allocations, a new Planner instance and a
new Planner Session (FAIL-WFL-1).

When a `retry` action creates the next attempt and when Scheduler evaluates
`then` instead (the `retryable` flag of StageError and StageTermination, the
attempt limit and the Run state), the allowed content of `then`, and the
absence of retry delay, backoff, error-code predicate and runtime override are
owned by [SCH-R80 to SCH-R83](../execution/scheduler.md). Whether capacity
backoff consumes a Workflow attempt is owned by
[SCH-R20](../execution/scheduler.md).

### Escalation action

**WFL-R48.** Escalation is a Workflow Scheduler decision, never a
model-facing Planner operation.

**WFL-R49.** An escalation declares its Stage-local execution override inline:

```yaml
escalate:
  maxAttempts: 1
  executionConfig: &strong_review
    agents:
      reviewer:
        modelPolicy: oas-reviewer-strong@1
  then:
    fail: {}
```

**WFL-R50.** `executionConfig` contains a non-empty `planner`/`agents` object.
Unknown fields, including `ref`, are invalid. There is no standalone
`ExecutionConfig` configuration kind or cross-file profile lookup.

**WFL-R51.** Standard YAML anchors, aliases and merge keys may reuse inline
settings within one Workflow. An anchor is declared at its first valid use;
no additional definitions section is introduced. YAML expansion produces the
same normalized Stage-local override as an expanded inline mapping. Each use
is validated against its consuming Stage and pins its own effective variant.

The inline override body, which refs an override may select and what it cannot
change, and the rule that the Workflow author declares the escalation tier
intentionally are owned by [TPL-R83 to TPL-R88](agent-templates.md). The escalation
`maxAttempts` bound (LIM-SCH-5), what it counts, the effective executionConfig of an
escalated StageExecution and its pinning in the Run snapshot are owned by
[SCH-R84 to SCH-R90](../execution/scheduler.md).

### Summary continuation policy

**WFL-R86.** A summarizer-enabled, single ADK Worker Stage using
`passthrough@1` may declare:

```yaml
summarized:
  escalate:
    maxAttempts: 1
    planner: streamline@1
    deadlineSeconds: 1800
    plannerContextManagement:
      strategy: compact@1
      instructions:
        ref: instructions/planner-compaction.md
    executionConfig:
      planner:
        modelPolicy: planner@1
        compactorModelPolicy: compactor@1
        llmGateway: local-litellm@1
        credential: development-planner
```

The optional `plannerContextManagement` controls only the target Planner. It
uses the closed `none`/`compact@1` policy and bounds of WFL-R90; authoring
omission or `none` leaves target compaction off. In this escalation scope the
compactor ModelPolicy is selected through the existing
`executionConfig.planner.compactorModelPolicy` or its canonical default (TPL-R117), including when an
inline execution selection supplies it. A `modelPolicy` inside the context block is
invalid here. Compact instructions and every threshold are resolved and pinned
in the transition, then copied to the target StageSpec. Null or malformed
policies and context settings on non-summary escalation are invalid. The
source Passthrough and Worker keep their own existing behavior. The shipped
catalog explicitly enables target compaction with `compactor@1`.

The target factory is exactly `streamline@1`; its independent compatible
ModelPolicy, Gateway and optional matching credential are resolved and pinned
before Run admission. Only a Planner execution selection may be overridden;
the Worker and original task authority stay unchanged. The existing
inline executionConfig shape applies. The deadline is bounded by
[LIM-SCH-18](../platform/limits.md) and has the admission semantics of SCH-R172.
No `then` is accepted: this source can summarize only once, and continuation
errors use the unchanged `failed` or `interrupted` branches. A Stage combining
this strategy policy with model-only escalation is rejected.

Rationale: a typed one-shot continuation preserves work without model-selected
routing or an unreachable exhaustion edge. Model-tier composition is excluded
until a caller needs an explicitly pinned composition of strategy and model
changes; catalog validation enforces that restriction.

### Artifact slots

**WFL-R52.** All slot names and Stage-local context and result names are
stable identifiers in their containing mapping.

**WFL-R53.** At Run creation, the caller supplies bindings only for
declared Workflow input slots; each supplied binding is forked to
`inputs/<input slot>` ([ART-R74, ART-R76](../artifacts/artifact-store.md)).

**WFL-R54.** Every artifact slot uses the same minimal payload
contract:

- `required` is a mandatory boolean; it has no default;
- `mediaTypes` is a mandatory, non-empty list of unique media types
  (LIM-WFL-6).

**WFL-R55.** Each media type in a slot must be a valid canonical media
type as defined by [ART-R63](../artifacts/artifact-store.md) (LIM-ART-2);
the artifact store, Audit packages, schemas, Runtime and UI share
[these cases](../../../api/testdata/v1alpha1/media-type-cases.json).

**WFL-R56.** Slot matching compares the artifact version's stored media
type ([ART-R64](../artifacts/artifact-store.md)) exactly, except that the
single value `*/*` explicitly accepts any media type. Other wildcards are
invalid, and `*/*` cannot be combined with specific values.

**WFL-R57.** An ordinary slot binds at most one ArtifactRef (LIM-WFL-7).
The explicit `materialSet: true` input of WFL-R96 instead binds one checked
flat-set descriptor; its members follow ART-R143. Other cardinality, payload
schema, size or filename-extension constraints are not inferred.

**WFL-R58.** For a required Workflow input, the Run request must supply
a binding; an optional input may be absent.

**WFL-R83.** The trusted Run-creation operation
([ART-R76](../artifacts/artifact-store.md)) validates the media type of the
exact selected source version against the input slot before creating any Run
input forks.

### Stage context artifacts

**WFL-R59.** `context.artifacts` is a mapping from a Stage-local name to
an authoring binding with exactly three fields: `namespace`, `name` and the
mandatory boolean `required`. Scope is implicitly the current RunScope.

**WFL-R60.** A `revision` is invalid in a context binding in Workflow
YAML, because revisions belong to one concrete Run:

```yaml
context:
  artifacts:
    source:
      namespace: inputs
      name: source
      required: true
    previous_report:
      namespace: analysis
      name: report
      required: false
```

`context.workspace`, which sits next to `context.artifacts` in a Stage and
refers to context artifact aliases, is owned by
[Workspace](../tools/workspace.md) (WSP-R10 to WSP-R21).

Outside the restricted profile, `existing_openapi` requests allocation-time document
preparation for an OpenAPI path author ([TLS-R21](../tools/toolsets.md)).
Declare the alias even for a builder whose seed is optional. Its pinned absence
allows creation. A validator Stage uses `openapi_candidate` and explicitly loads
that document. Neither alias mounts the document in the project workspace.

**WFL-R101.** Declaring `context.workspace.files`, `context.workspace.sets` or `context.documents`
selects [WSP-R181](../tools/workspace.md). Require a `passthrough@1` Stage
with one `adk@1` Worker on `local-workdir@1`. Any ZIP sources must be
required. Each set refers to a Workflow input marked `materialSet: true`.
Each editable file declares a distinct `output` under [WSP-R186](../tools/workspace.md).
When present, `documents` contains exactly one declared `artifact` alias
with `toolset: openapi@1` and `target: openapi` or `toolset: likec4@1` and
`target: architecture`. Require a matching document author for each role
(OpenAPI path upserts or LikeC4 append or replace). An explicitly absent optional seed permits
creation under [TLS-R21](../tools/toolsets.md).

Check the resolved tools and Run bindings at publication, snapshot load and
allocation. Source, state, file, set and document inputs use distinct bindings,
excluding model-hidden bindings and fixed Worker outputs. Permit filesystem
reads, declared `save_file`, workspace changes inspection and rollback,
`text-artifacts@1` `write_report` and the selected document tools.
Exclude `read_openapi_document` and `write_likec4`. Reject other toolsets, generic Artifact
reads, listings, writes, sandbox execution and source edits. This keeps generic
access out of the Worker even if it guesses a binding. Only explicit mounts
and the prepared session expose inputs. Other context aliases remain
dependencies for the Planner.

An incremental document may also select `scope: reminder` or `scope: groups`
under `context.documents`. Require exactly one prepared source and the
corresponding incremental check tool. For a continuation set `progress`
to a distinct required prior result alias and require the seed alias.
The Scheduler passes the pinned progress binding privately in
`preparedDocument`. The initial batch omits the progress alias.
See [TLS-R49](../tools/toolsets.md#TLS-R49).

### Stage result artifacts

**WFL-R61.** A Stage result artifact has, in addition to the slot payload
contract, a mandatory versionless `from` binding with exactly `namespace` and
`name`. On a Planner Stage its Namespace must be assigned to at least one
logical Agent of that Stage, unless the Planner's descriptor binds its results
through its own Stage contract ([CAT-R79](catalog.md)): `scan-plan@1` publishes
its aggregate report in a namespace separate from its Workers
([SCN-R209](../tools/scanners.md)). A Server operation uses ordinary explicit
output bindings without Worker namespaces (WFL-R89).

**WFL-R62.** A revision is invalid in `from`, because the concrete
revision is created or observed only inside one Run.

**WFL-R63.** The sole exception to a mandatory `from` is a
Runtime-owned overlay `workspace_state` or `workspace_diff` export slot: it
omits `from`, and `context.workspace.export` supplies the trusted mapping
([WSP-R21](../tools/workspace.md)).

**WFL-R64.** `from` is invalid on Workflow input and output slots and
is never shown as a result-selection instruction to the Worker model.

**WFL-R65.** For a successful StageResult, every required Stage result
slot must be present. Optional result slots may be absent, but every present
result ref is validated against its declared media types regardless of Stage
outcome. Unknown result names are invalid.

### Workflow outputs

**WFL-R66.** Only `spec.outputs.<slot>` accepts the optional booleans
`primary` and `projectMaterial`. Omission means false for each. Reject null,
strings, unknown spellings and either value of `projectMaterial` on inputs
or Stage results. Retain the declaration in the immutable Workflow snapshot
and expose it in the public Workflow resource.

**WFL-R67.** Both markers leave StageResult validation, required-output
checks, freezing, Scheduler transitions and Run success unchanged.

**WFL-R68.** `primary` identifies canonical results for display.
`projectMaterial: true` designates a reusable result, including a secondary
one. [Projects](../artifacts/projects.md) owns recommendation and publication
(PRJ-R48–PRJ-R52, PRJ-R102).

**WFL-R69.** Check the trusted producer when resolving and reading a
Workflow. Workspace state and changes, reserved internal bindings, tool
receipts, control decisions, material-set descriptors, work queues, memory
snapshots, technical manifests, provenance checks, manifest and document
validation reports from SOP-R39 and SOP-R40, research handoffs and
apply confirmations cannot opt in. They may remain inspectable Run outputs.
An alias, another mapping of the same binding or an exact copy chain shares
the restriction. Reject conflicting declarations even across branches.
A transformation that creates new content owns the new role. Never infer
the role from filename, media type, model text or identical content bytes.

An `artifact-manifest@1` result is technical unless its selection is the
portable set consumed by `analysis-provenance-check@2`. Require exactly
three required sources. Bind `source` to an ordinary required Workflow input
and `dependency_report` and `project_report` to the distinct exact bindings
of their corresponding required Stage results. Both reports must independently
map to required Project materials with consistent bindings across branches.
The manifest needs its own opt-in. The reader checks digest, media type and
size against the supplied source and reports without resolving any prior Run
reference. A match proves content agreement only. A build manifest recording
the document and validation report remains private.

**WFL-R70.** Each `workflowOutputs` key must name a declared Workflow
output, and its value must name a result artifact declared by the same Stage.

**WFL-R71.** Scheduler considers the mapping only for an accepted
successful StageResult while the WorkflowRun is still `running`. The
StageResult value is an exact versioned ArtifactRef; Scheduler binds that
version to `outputs/<output slot>` without resolving the source's current
binding again, and creates that binding at most once per Run. The transaction,
the lineage and the outcome of a mapping that meets an existing binding are
owned by [ART-R90](../artifacts/artifact-store.md).

**WFL-R72.** There is no implicit output mapping based on artifact
Namespace, name, list position or matching slot names.

**WFL-R73.** Workers cannot write the reserved `outputs`
Namespace directly.

**WFL-R74.** A required Workflow output must be bound before Run
success; an optional output may remain absent.

**WFL-R75.** When applying `workflowOutputs`, Scheduler validates the
selected artifact against both the Stage result slot and the destination
Workflow output slot, so an incompatible concrete artifact can never be
accepted through the mapping.

**WFL-R76.** A mapping whose Stage result slot and Workflow output
slot declare media-type sets that cannot intersect is rejected at catalog
load.

**WFL-R85.** A Workflow graph in which a Stage maps a Workflow output that an
earlier successful Stage on the same path from `entryStage` already maps is
rejected at catalog load. With WFL-R40 and WFL-R44, a Run therefore maps each
Workflow output at most once ([ART-R90](../artifacts/artifact-store.md)).

### Built-in workspace Workflows

**WFL-R77.** The graph-backed workspace Workflows of the default
catalog ([CAN-R90](../tools/code-analysis.md)) are:

| Workflow | Planner | Discovery AgentTemplate | Placement effect |
|---|---|---|---|
| `openapi-from-workspace@5`, `openapi-from-workspace@8` | `passthrough@1` | `workspace_source_graph_analyst@2` | Selects all eleven operations; waits for complete local graph capacity |
| `likec4-from-workspace@5`, `likec4-from-workspace@7` | `passthrough@1` | `workspace_source_graph_analyst@2` | Same graph placement contract |
| `openapi-from-workspace-streamline@4`, `openapi-from-workspace-streamline@5` | `streamline@1` | `workspace_source_graph_analyst@2` | Same graph placement contract with modeled Stage decomposition |
| `likec4-from-workspace-streamline@4`, `likec4-from-workspace-streamline@5` | `streamline@1` | `workspace_source_graph_analyst@2` | Same graph placement contract with modeled Stage decomposition |

**WFL-R78.** Direct builders `openapi-from-workspace@7`,
`openapi-from-workspace@9`, `likec4-from-workspace@6` and
`likec4-from-workspace@8` omit the discovery Stages. Historical source-backed
and shallow workspace definitions are outside the default catalog. Their
former identities remain reserved where locked (CAT-R74).

**WFL-R111.** The primary incremental document Workflows
`openapi-from-workspace@10` and `likec4-from-workspace@9` start with one
prepared pass and repeat at most eight times under WFL-R102 through WFL-R105.
They carry only the checked document. Each Worker records its own progress
under TLS-R49. A stop exit copies the just-reviewed revision to `openapi`
or `likec4`. Exhaustion copies the last carried revision to `draft_openapi`
or `draft_likec4` only. Failure or interruption publishes neither Workflow
output. The optional overview comes from an explicitly selected input.
Project discovery remains a separate Audit.

The opt-in `openapi-with-reminder@2`, `likec4-with-reminder@2`,
`openapi-with-groups@2` and `likec4-with-groups@2` variants carry
`progress` via the ordinary copy operation and the original checked
document as companion. Their output slots and bounds are identical
to the primary builders. At exhaustion the last checked report remains
available alongside its document in the last builder namespace.

**WFL-R112.** A prepared document may opt into per-pass Project writes with
`context.documents[].projectOutput`. Name the matching primary
`projectMaterial` output. The entry document must select a single ordinary
Project input. Later participating Stages use the same toolset and output
and a required Run-local predecessor. Require the exact Worker bindings
`document` for the prepared target and `progress` for its JSON check. Both
results are required and the document media types must agree with the
declared output. Private call expansion removes this authority. The model
cannot supply the destination. See [PRJ-R111](../artifacts/projects.md#PRJ-R111).

`openapi-from-workspace@11`, `likec4-from-workspace@10` and version 2 of
each reminder and groups variant use this rule on the first pass and each
extension. Their Run outputs and pass limits follow WFL-R111. The earlier
versions retain their exact pinned semantics.

**WFL-R79.** The portable `search_def` and `list_symbols` operations
remain available to operator-authored AgentTemplates, but the built-in project
Workflows never silently downgrade to them. There is no analyzer-aware
Scheduler branch or placement fallback.

**WFL-R80.** Built-in generator Workflows use canonical semantic
output slot names, including `openapi`, `likec4`, `docs` and domain-qualified
report names.

The discovery and taint AgentTemplates and the one-Stage
`taint-trace-from-workspace@3` Workflow are specified in
[Code analysis](../tools/code-analysis.md) (CAN-R90, CAN-R92, CAN-R132,
CAN-R133).

## Interfaces

A Workflow is a configuration document with the envelope
`apiVersion: contractor/v1alpha1`, `kind: Workflow` and `metadata.name` /
`metadata.version` ([Configuration catalog](catalog.md)); see the complete
example under [Examples](#examples).

`spec` fields:

| Field | Meaning | Rules |
| --- | --- | --- |
| `description` | Selection guidance | WFL-R4, WFL-R113 |
| `parameters` | Named string parameters | WFL-R4, WFL-R5 |
| `inputs` | Public input artifact slots | WFL-R53 to WFL-R58, WFL-R83 |
| `outputs` | Public output artifact slots, optionally `primary` and `projectMaterial` | WFL-R54 to WFL-R57, WFL-R66 to WFL-R69, WFL-R74 |
| `presentation` | Optional `displayName` and `description` | WFL-R6 to WFL-R13 |
| `entryStage` | Name of the entry Stage | WFL-R35 |
| `stages` | Mapping of stable Stage names to Stages | WFL-R14; Stage fields below |
| `executionConfig` | Workflow-wide execution defaults | [AgentTemplates](agent-templates.md) |
| `auditTask` | Audit scan execution contract | [Audit scans](../audits/scans.md) |

Stage fields:

| Field | Meaning | Rules |
| --- | --- | --- |
| `objective` | Literal objective, optional for a Server operation | WFL-R15 to WFL-R18, WFL-R20, WFL-R89 |
| `instructions.ref` | Planner instruction resource | WFL-R19 |
| `planner` | Exact Planner factory selector | WFL-R14, [Planners](../execution/planners.md) |
| `operation` | Registered Server operation ref and argument bindings, mutually exclusive with `planner` | WFL-R89, [Server operations](../execution/server-operations.md) |
| `plannerContextManagement` | `none` or `compact@1` Planner context management | WFL-R90; [Planners](../execution/planners.md) PLN-R125 |
| `session` | `isolated` or `shared` | WFL-R27 to WFL-R34 |
| `agents` | Logical Agent name to `{template, namespace?, memoryNamespace?, contextManagement?}` | WFL-R22 to WFL-R26, WFL-R91 to WFL-R95 |
| `context.documents` | Optional prepared OpenAPI or LikeC4 document | WFL-R101, WFL-R112 |
| `context.artifacts` | Stage-local name to `{namespace, name, required}` | WFL-R59, WFL-R60 |
| `context.workspace` | Workspace hydration | [Workspace](../tools/workspace.md) |
| `result.artifacts` | Stage-local result name to slot contract plus `from` (omitted only by a workspace export slot) | WFL-R61 to WFL-R65 |
| `workflowOutputs` | Workflow output slot to result name | WFL-R70 to WFL-R76, WFL-R85 |
| `on` | Required `succeeded`, `failed`, `interrupted`; optional `summarized` and `conflict` | WFL-R36 to WFL-R51, WFL-R81, WFL-R82, WFL-R86, WFL-R100 |

The strict WorkflowCatalog loader is the one validator of the authored `on`
actions and the escalation `executionConfig` union (WFL-R36, WFL-R40, WFL-R45,
WFL-R46, WFL-R50, WFL-R81, WFL-R100). No JSON Schema describes the authored block: the
private schemas under `api/v1alpha1` cover only messages between the Server and
the Runtime, and the read model below carries the resolved transitions.

The public read model is `GET /v1/workflows` and
`GET /v1/workflows/{name}/versions/{version}` in
[contractor-public-v1.yaml](../../../api/openapi/contractor-public-v1.yaml); it
always contains each Stage's effective session value (WFL-R30). A Server
operation exposes `operation`, an empty `agents` object and `session: isolated`.
It omits `planner`, `instructions` and `plannerContextManagement`. Which Workflow
Stages pin an exact AgentTemplate body is listed by the read-only
workflow-bindings endpoint owned by
[TPL-R109 and TPL-R110](agent-templates.md).

**WFL-R88.** Only the optional Workflow input named `rulepack` may declare
`sourceScope: user`, with one or both custom Nuclei media types from SCN-R239.
It must be consumed by a `tool@1` `scan_nuclei` optional artifact argument
`rulepack_ref`, mapped through optional context to `inputs/rulepack`.
Other explicit sourceScope values, outputs, Stage results and Audit profile
slots reject this field. Absent sourceScope preserves endpoint source semantics.
Authored and retained resolved Workflows validate this same restriction.

## Limits, failures and errors

Limits ([registry](../platform/limits.md)):

- LIM-WFL-1 — entry Stages per Workflow: exactly 1 (WFL-R3).
- LIM-WFL-2 — `presentation.displayName`: at most 160 Unicode code points
  (WFL-R7).
- LIM-WFL-3 — `presentation.description`: at most 2000 Unicode code points
  (WFL-R7).
- LIM-WFL-4 — at least one `agents` binding per Planner Stage (WFL-R22).
- LIM-WFL-5 — retry `maxAttempts`: integer of at least 2, counting the initial
  StageExecution (WFL-R46).
- LIM-WFL-6 — slot `mediaTypes`: at least 1 unique entry (WFL-R54).
- LIM-WFL-7 — ArtifactRefs bound per slot: at most 1 (WFL-R57).
- LIM-WFL-8 — Stage and logical Agent names: at most 128 characters in the
  shared name grammar (WFL-R84).
- LIM-WFL-9 — `compact@1` `maxCompactions`: 1 to 16 per Worker invocation,
  default 8 (WFL-R92).
- LIM-WFL-10 — `compact@1` `keepRecentGroups`: 1 to 16, default 4 (WFL-R92).
- LIM-WFL-11 — `compact@1` `contextWindowRatio`: strictly between 0 and 1,
  default 0.75 (WFL-R92).
- LIM-WFL-12 — `compact@1` instruction text: non-blank, at most 8,000 Unicode
  characters (WFL-R92).
- Used here, owned elsewhere: LIM-ART-2 (media type length), LIM-SCH-5
  (escalation `maxAttempts`), LIM-WSP-1 to LIM-WSP-3 (workspace sources and
  targets).

Failure outcomes ([failure model](../platform/failure-model.md)):

- FAIL-WFL-1 — outcome of one Stage attempt handled by the declared `on`
  transition (WFL-R39, WFL-R42, WFL-R47).

This document defines no error codes. Errors of the AgentTemplate
workflow-bindings endpoint are owned by [AgentTemplates](agent-templates.md).

## Security

- Stage `objective` and `instructions` are semantic input, not executable
  policy, and cannot override result contracts, transitions, budgets, artifact
  grants, RuntimeSettings or platform safety constraints (WFL-R20).
- Stage `instructions` are configuration resources, never artifacts; their
  confinement to the configuration root is owned by
  [Configuration catalog](catalog.md) (WFL-R19).
- Workers cannot write the reserved `outputs` Namespace; Run outputs are bound
  only through explicit `workflowOutputs` (WFL-R72,
  WFL-R73).
- A result artifact's `from` binding is never shown to the Worker model as a
  result-selection instruction (WFL-R64).

## Invariants

- Every graph path ends in `succeed`, `fail` or a bounded retry or escalation
  exhaustion action; the only cycles are bounded `retry` and `escalate`
  (WFL-R43, WFL-R44).
- A Stage attempt is never reopened: retry and escalation always create a new
  StageExecution (WFL-R42).
- A Run maps each Workflow output at most once (WFL-R40, WFL-R44, WFL-R85).
- Every persisted Stage carries an explicit session mode (WFL-R33).
- `presentation` and `primary` never change execution behavior
  (WFL-R10, WFL-R67).

## Examples

### Two-Stage Workflow with retry and escalation

```yaml
apiVersion: contractor/v1alpha1
kind: Workflow

metadata:
  name: openapi-analysis
  version: "1"

spec:
  parameters:
    objective:
      required: true
    mode:
      required: false

  entryStage: build
  stages:
    build:
      objective: Build an OpenAPI description from the service source
      instructions:
        ref: instructions/build-openapi.md
      planner: passthrough@1
      session: isolated
      agents:
        builder:
          template: oas_builder@2
      on:
        succeeded:
          next: review
        failed:
          fail: {}
        interrupted:
          retry:
            maxAttempts: 2
            then:
              fail: {}

    review:
      objective: Review and improve the produced OpenAPI description
      instructions:
        ref: instructions/review-openapi.md
      planner: streamline@1
      session: shared
      agents:
        reviewer:
          template: oas_reviewer@1
      on:
        succeeded:
          succeed: {}
        failed:
          escalate:
            maxAttempts: 1
            executionConfig:
              ref: strong-oas-review@1
            then:
              fail: {}
        interrupted:
          fail: {}
```

### Slots, context, result and output mapping

```yaml
spec:
  inputs:
    source:
      required: true
      mediaTypes: [application/zip]

  outputs:
    openapi:
      required: true
      primary: true
      mediaTypes: [application/yaml, application/json]

  entryStage: build
  stages:
    build:
      objective: Build an OpenAPI description from the source
      instructions:
        ref: instructions/build-openapi.md
      planner: passthrough@1
      session: isolated
      agents:
        oas_builder:
          template: oas_builder@2

      context:
        artifacts:
          source:
            namespace: inputs
            name: source
            required: true

      result:
        artifacts:
          candidate:
            required: true
            mediaTypes: [application/yaml, application/json]
            from:
              namespace: oas_builder
              name: openapi

      workflowOutputs:
        openapi: candidate

      on:
        succeeded:
          succeed: {}
        failed:
          fail: {}
        interrupted:
          fail: {}
```

### Router Stage with two logical Agents

```yaml
objective: Build and review an OpenAPI description
instructions:
  ref: instructions/build-and-review.md
planner: router@1
agents:
  oas_builder:
    template: oas_builder@2
  reviewer:
    template: oas_reviewer@1
    namespace: shared_oas
context: ...
result: ...
workflowOutputs: ...
```

### Presentation metadata

```yaml
spec:
  presentation:
    displayName: OpenAPI from source
    description: Build and validate an OpenAPI document from a source archive.
```

### MCP requirement read projection

**WFL-R117.** Public Workflow detail includes `mcpRequirements` derived from
every resolved Stage and logical Agent, including inlined calls and later
Stages. Use the same eligible MCP selection rule as Run admission. Native-only
Workflows explicitly report no requirement. Count each Stage/Agent pair once,
independently of equal template identities. Preserve exact selected function
names in a deterministic Stage/Agent ordered preview under LIM-MCP-10. Always
return the total consumer count, required flag and explicit truncation flag;
truncation cannot remove the Run's connection requirement. This is a local,
reference-only projection and performs no MCP I/O. Run admission remains
authoritative for the pinned selection and connection.

## Non-goals

- Ordered transition rules, error-code predicates, an expression language or
  an implicit fallback in `v1alpha1` (WFL-R37).
- Parameter types other than string (WFL-R5).
- Arbitrary `next` cycles (WFL-R44).
- Artifact cardinality, size, filename-extension or structured payload schemas
  in slot contracts (WFL-R57).
- Implicit output mapping (WFL-R72).
- Retry delay, backoff, error-code predicates and runtime overrides
  ([SCH-R83](../execution/scheduler.md)).
- Workflow-declared Runtime labels
  ([Runtime configuration](runtime-config.md)).

### Exact material-set inputs

**WFL-R96.** Only a Workflow input may declare `materialSet: true`; false,
null, output/Stage-result use and combination with `sourceScope` are invalid.
Its `mediaTypes` constrain every selected member. The Project form may supply
exact members per PRJ-R23. Server builds the same descriptor for them. The ordinary exact Run input
ref names `application/json` bytes of `contractor.material-set.v1`, whose
`materials` array carries full scoped exact descriptors (scope kind/ID, ref,
digest, media type and size). The common Run preparation checks the entire
selection against actual authenticated owner/Project/Audit authority and creates
readable local bindings through ART-R143. A required set is nonempty; an
optional set may be absent or explicitly empty. A manifest grants no access.
Singleton inputs retain their own roles and normal semantics. No recursive
reference expansion, numbered slot adapter or new Run execution type is used.
The rewritten local JSON has its own exact digest and size. Trusted context
describes that local revision; result collection verifies its ordinary input
lineage before translating evidence back to the accepted source.

The Project inquiry binds `goal` and one required set named `materials`.
Pass the exact set as a named context Artifact to each design, inspection,
assessment and review Stage, including both repeat exits. ART-R157 owns
the role views. This does not require a filesystem mount.


**WFL-R97.** `on.succeeded` may explicitly select `fail: {}` to complete a Run
with failure after a successful cleanup or publication Stage. This does not
rewrite either Stage outcome. Scanner presets use a separate publication branch
after a failed/interrupted scan, preserving the Run's failure while retaining
complete positive Findings. The transition performs no scanner retry.

**WFL-R99.** Early Worker result feedback applies to a full single-model-Worker
Passthrough Stage with result bindings in the Worker's own namespace.
Failure, interruption and optional summary transitions must terminate
without dispatching additional work. Select exactly these boundaries.

- A mapped Workflow output with a successful terminal transition.
- Inside an explicitly checked call (WFL-R106), an isolated Worker with
  exactly one required result with explicit `from`, no Workflow outputs,
  summary transition or branch gates, and a single ordinary success edge
  to the next checked Worker or the copy join. That next Stage must require
  this exact namespace and name in its context. The check uses the Stage
  slot alone. Reject other call shapes and orphaned checked Stages. A
  standalone invocation of the callee keeps its own publication rules.

The allocation must use ordinary Worker completion and have no post-loop
workspace export. For an output mapped from a Stage slot, the advisory check
requires both sets of media constraints and treats either required flag as
required. Final publication still applies WFL-R75 independently. Generic
artifact writes retain their existing semantics, including intermediate
revisions with different media types.

### Optional owner question

**WFL-R114.** A single terminal passthrough author can declare an
`askHuman` form with `question`, `options` and `timeoutSeconds` under the
owner input limits. The declared question describes the intended decision.
The Worker supplies the actual question to display. The choices and timeout
are immutable. Require one isolated ADK author with effective context strategy `none` or
`compact@1` with `includeReasoning: false`,
one required report and output, `text-artifacts@1.write_text_artifact`,
required input pins only, no workspace,
documents, Skills, terminal summary, nested action menu, Audit or Run token
grant. Pin the same context policy and compactor model on the continuation.
Only ordinary Run creation with the encryption key configured is eligible.

The Server controls allocation retention with `scheduler.askHumanHold`
under [SCH-R196](../execution/scheduler.md). The compiled wait and receiver
are used if the original allocation cannot continue. The Workflow owns
the owner response deadline independently of allocation retention.

`askHuman.maxQuestions` is an optional integer, either 1 (the default) or 2.
Two questions require strategy `none`. For each permitted pause compile one
pinned `ask_human` action to an ordinary `human-input@1` Stage followed by
a copy of the exact author. Each wait reserves a distinct execution ID, the same
choices and the same timeout duration. The final copy has no question tool.
Validate the three or five positions and all edges on snapshot read.
Each author can finish early with the same required output contract.
Only the private pause selects the next wait. No decision artifact, open
arguments or handoff finalizer is needed.
Expose `actionGate.askHuman` and the selected target in Workflow inspection.

## Conversation branches

**WFL-R115.** A standalone Workflow can declare `fork` on its entry Worker.
For example, after a read batch, run two tasks in sequence and continue the author.

```yaml
fork:
  count: 2
  branches: [editor, architect]
  join: {worker: finish, resume: true}
```

Use a literal integer from 1 to 8. List exactly that many distinct Stage
names or name one Stage to repeat. The latter expands positions 2 through
count with a numeric suffix (`_2`, ..., `_8`) on the Stage and its output
namespace. Reject collisions, missing steps and unlisted Stages. Authored
success edges follow the listed order through the join Worker. The compiler
links repetitions and supplies the join's required inputs `branch_1` through
`branch_8` in order, one per position. A declared `resume: false` supplies
these inputs to a fresh Worker. For `resume: true`, require the original
author's exact AgentTemplate, namespace and model selection. Keep the
join objective and instructions specific to the next task. See the
[executable example](../../../testdata/context-fork/fork.yaml).

Compile once, retaining position, count and join policy in each immutable
Stage. Validate on publication, Run override and snapshot read. These
operations control the Workflow graph like an authored call. They require
no independently dispatched Server operation, extra Run or allocation.
Run each position with one isolated passthrough ADK Worker, context
management none, one explicit token grant covering its model limit, and
fail on failure or interruption. The sum of all grants must fit the
ordinary Workflow token budget with zero verification reserve. Require
an explicit stage timeout and apply the common ceiling in SCH-R198.

The entry Stage reads required exact Run inputs and has no result slot.
Each branch starts with an empty artifact map and produces one mandatory
artifact in its own namespace. The join alone maps Workflow outputs.
Each branch and any join with a mandatory result must select
`text-artifacts@1.write_text_artifact`. A file publisher requires a workspace
and cannot satisfy this requirement. A capture without a result can be read-only.
Disallow owner questions, compaction, nested calls, escalation, automatic
retries, workspaces, document bindings and Audit execution in this graph.
Reconsider multiple destinations when Workflow authorization can describe
the permitted view for each destination separately.
