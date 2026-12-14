# System overview

Requirement prefix: `SYS` · [Specification index](README.md)

## Purpose and scope

Contractor v2 is an Application Security orchestration platform. Workflows
define reusable security checks and supporting analyses. An Audit is the
higher-level abstraction that coordinates WorkflowRuns into a Project-bound
assessment with shared scope, evidence, findings, coverage and review.

This overview describes the deployment and trust boundaries, the Run
lifecycle and the division of work between the Scheduler, Server operations,
Planners and Workers. It also covers Stage interruption and the race between
Run cancellation and success.

Other documents own the details:

- Term definitions: [glossary](glossary.md).
- Workflow definitions, Stages, transitions and slots:
  [Workflows](configuration/workflows.md).
- AgentTemplates, ModelPolicies, ExecutionConfigs and toolset selection:
  [AgentTemplates](configuration/agent-templates.md).
- Managed configuration roots and their publication:
  [Configuration catalog](configuration/catalog.md).
- The WorkflowRun resource, creation, admission, cancellation and outputs:
  [Runs](execution/runs.md).
- StageExecution, claims, lanes, retry, owner pause and recovery:
  [Scheduler](execution/scheduler.md).
- Runtime Agent registration, mTLS identity, placement, allocation and
  release: [Control plane](execution/control-plane.md).
- The Runtime process, its startup probes and its A2A endpoint:
  [Runtime Agent](execution/runtime-agent.md).
- Direct Stage operations: [Server operations](execution/server-operations.md).
- Planners and Planner tools: [Planners](execution/planners.md).
- Worker results, observations, live state and session modes:
  [Worker](execution/worker.md).
- The ArtifactStore and RunArtifactSpace:
  [ArtifactStore](artifacts/artifact-store.md); payload backends:
  [Blob storage](artifacts/blob-storage.md).
- Audits, AuditProfiles and their coordination contract:
  [Audits](audits/audits.md).
- The security mechanisms behind each trust boundary:
  [Security](platform/security.md); browser sessions:
  [Public API](api/public-api.md).
- Supported host operating systems, sandbox host requirements and the
  deployment boundary: [Operations](operations/operations.md).

## Concepts

Each term is defined once in the [glossary](glossary.md). This document
defines:

- **Contractor v2** — an Application Security orchestration platform in which
  Workflows define reusable security checks and supporting analyses, and Audits
  coordinate WorkflowRuns into Project-bound assessments with shared scope,
  evidence, findings, coverage and review.
- **Catalog of checks** — the extensible set of security checks; check-specific
  behavior lives in versioned Workflow, Planner and AgentTemplate definitions,
  instructions, Skills and toolsets.
- **Execution core** — the generic machinery in which the Workflow Scheduler
  manages Run and Stage lifecycles without branching on security-check types.
- **Single-VM baseline** — the baseline deployment layout in which one
  Contractor Server process, PostgreSQL and one or more Runtime
  Agent processes with configured allocation capacity run on one VM.
- **Aborting path** — the path a Stage takes when Scheduler-owned cancellation
  or interruption wins before `finalizing`: StageTermination is stored, writes
  are fenced and a bounded best-effort drain ends in `cancelled` or
  `interrupted`.

The components and concepts this overview names, and the documents that own
them:

| Component or concept | Owning document |
|---|---|
| Workflow | [Workflows](configuration/workflows.md) |
| Workflow Scheduler | [Scheduler](execution/scheduler.md); WorkflowRun progression: [Runs](execution/runs.md) |
| Planner, Planner state tools | [Planners](execution/planners.md) |
| AgentTemplate | [AgentTemplates](configuration/agent-templates.md) |
| Worker session mode, Worker State | [Worker](execution/worker.md) |
| Control Plane | [Control plane](execution/control-plane.md) |
| Runtime Agent | [Runtime Agent](execution/runtime-agent.md) |
| Runtime label, Runtime adapter | [RuntimeConfig](configuration/runtime-config.md) |
| Run metadata label | [Runs](execution/runs.md) |
| ArtifactStore, UserScope, RunArtifactSpace | [ArtifactStore](artifacts/artifact-store.md) |
| Agent Skill, SkillCatalog | [Skills](tools/skills.md) |
| MemoryTools | [Memory](tools/memory.md) |
| WorkspaceFS | [Workspaces](tools/workspace.md) |
| HTTP/Caido tools | [HTTP and Caido tools](tools/http-caido.md) |
| Code analysis, Taint annotations | [Code analysis](tools/code-analysis.md) |
| Project, ProjectScope, Queue | [Projects](artifacts/projects.md) |
| Queue control | [Scheduler](execution/scheduler.md) |
| Audit, AuditProfile | [Audits](audits/audits.md) |

## Model

### Deployables and topology

A deployment consists of the Contractor Server with its Control Plane,
PostgreSQL, one or more Runtime Agent processes with 1..8 slots each and the UI static
service (SYS-R10 to SYS-R17). The diagram shows the single-host baseline and
the transport rules between deployables (SYS-R15, SYS-R18, SYS-R19).

```mermaid
flowchart LR
    B["Browser"]
    UI["UI: separate static service (host placement not specified)"]
    subgraph HOST["One VM or one physical host"]
        S["Contractor Server / Control Plane (one active)"]
        PG[("PostgreSQL: authority for execution and artifact metadata")]
        RA1["Runtime Agent 1: 1..8 Planner or Worker slots"]
        RA2["Runtime Agent 2: optional additional capacity"]
        SB["Separate tool sandbox, where a tool requires it"]
    end
    B -->|"public UI origin, browser-session rules"| UI
    B -->|"public API origin, browser-session rules"| S
    S --> PG
    S <-->|"gRPC over mTLS, including A2A and artifact streams"| RA1
    S <-->|"gRPC over mTLS, including A2A and artifact streams"| RA2
    RA1 -.->|"tool execution"| SB
    RA2 -.->|"tool execution"| SB
```

### Architecture views

Open the [LikeC4 model](artitecture.likec4) with `likec4 start docs/spec`.
Start at **System Context**. Follow a component link to inspect its
responsibilities, or open a section directly from the view list.

| Section | Start with | What to trace |
| --- | --- | --- |
| 01 Overview | Platform responsibilities | Which process owns a component and where durable state lives |
| 02 Product and API | Browser and API | How review queues, report readers and Run analytics share data |
| 03 Stage execution | Stage preparation | How a Run acquires inputs, uses slots and commits a Stage outcome |
| 04 Runtime | Allocation lifecycle | How Planner and Worker slots, document sessions and context limits interact |
| 05 Artifacts | Scopes and durable storage | How scopes, revision checks and retention govern shared documents |
| 06 Audits and findings | Coordination and ordinary Runs | How Tasks, hypotheses, review decisions and exports relate |
| 07 Evaluations | Managed Evals | How the Server tracks experiments and how portable evaluations run |
| 08 Fleet and configuration | Runtime fleet | How Agents register and how placement differs from configuration |
| 09 Operations | Execution reports and telemetry | Who reports usage, cost and performance, and who sets deadlines |

To follow one Run, open **Stage preparation**, hover over **Run creation**
and click the magnifying glass. On the next three diagrams, use the same
control on **Run snapshot and queue**, **Run and Stage store** and
**Scheduler transactions**, in that order. The first row below lists the
views this opens.

| Question | View path |
| --- | --- |
| How can I follow one Run across the Server and Runtime? | Run creation and pinned inputs → Placement and admission → Stage result and output binding → Stage recovery and release |
| What does a Run keep when the catalog changes? | Stage preparation → Run creation and pinned inputs → Skill pinning and loading |
| Why can a Stage wait before any Worker starts? | Stage preparation → Placement and admission → Model Gateway recovery |
| Who chooses and invokes the Worker? | Stage preparation → Planner and Worker dispatch → Streamline and Router in Runtime |
| What survives a restart after a Stage returns? | Stage preparation → Stage result and output binding → Stage recovery and release |
| What happens when two Runs edit one document? | Direct Server operations → Shared document review and adoption |
| When can a Worker edit an OpenAPI document? | Allocation lifecycle → Workspace and document preparation |
| How does the Runtime measure a request before a model call? | Sessions and result paths → Context selection and admission |
| Which tool result became evidence? | Trusted Worker completion → From tool call to retained evidence |
| Why can Spend show tokens without a price? | Run analytics and Eval efficiency → LLM costs and token usage |
| Which totals cover only a loaded page? | Inbox and report review → Run analytics and Eval efficiency |

Read the arrows between processes as message directions. The Server sends
A2A tasks to prepared allocations. A Runtime Planner calls back through
`PlannerOperation` to update the plan or request a Worker. The Server checks
that request and dispatches the Worker. Only the Server accesses PostgreSQL.

For example, Router with three logical Workers needs four slots, possibly
across several Agents. Passthrough with one Worker needs one slot. A direct
Server operation uses a tool lane and zero Runtime slots.

[![Go Server manages Runs and storage. Runtime Agents use separate Planner and Worker slots, call the inference Gateway and exchange tasks, callbacks and artifacts with the Server over mTLS.](../assets/architecture-overview.png)](../assets/architecture-overview.png)

### Single-VM baseline

The baseline deployment may use this layout (SYS-R14):

```text
one VM
  Contractor Server process
  PostgreSQL
  Runtime Agent process 1 (1..8 slots for Workers and model-backed Planners)
  Runtime Agent process 2 (optional additional capacity)
```

### End-to-end path of one Run

[Run creation](execution/runs.md#run-creation-transaction-and-snapshot)
commits the resolved Workflow, Run configuration, exact input forks and
Skill selections together. A replay with the same owner, key and request
digest returns that Run. The Scheduler initializes any selected Skills
before starting the first Stage.

A lane claims the Run and selects its active Stage (SYS-R25). Before placing a model
Stage the [Scheduler](execution/scheduler.md#global-concurrency-limits)
reserves one place per distinct effective profile, all or none. For a Planner
Stage, the Control Plane matches all roles to available slots. Run placement
labels constrain the machines. [RuntimeConfig bindings](configuration/runtime-config.md)
supply settings for each candidate. The Scheduler checks model routes before
placement commits and rechecks the owner queue at admission before
`Prepare`. If a pause wins this race, the Scheduler discards the placement.

Both execution paths use the same Stage result and output contracts.

```mermaid
sequenceDiagram
    participant S as Scheduler
    participant O as Server operation
    participant C as Control Plane
    participant P as Planner adapter (Server)
    participant L as Planner slot (Runtime)
    participant W as Worker slot (Runtime)
    alt Operation Stage
        S->>O: Invoke under the current claim and Stage deadline
        O-->>S: Candidate from the domain operation
    else Planner Stage
        S->>C: Match the fixed set of roles
        C->>S: Check candidate model routes before persisting placement
        S-->>C: Admit routes
        C-->>S: Return reserved slots
        S->>S: Admit Stage, verify Planner route and resolve credentials
        S->>C: Prepare reserved allocations
        S->>P: Run the selected strategy
        alt Streamline or Router
            P->>L: A2A Planner invocation
            loop For each dispatched subtask
                L->>P: Request dispatch by PlannerOperation
                P->>W: A2A task on a prepared handle
                W-->>P: Completion
                P-->>L: Bounded tool reply
            end
            L->>P: Request finish
            P-->>L: Accepted, stop the loop
            L-->>P: A2A completion
        else Passthrough or scan-plan
            P->>W: Dispatch one task or planned jobs
            W-->>P: Worker completion per task
        end
        P-->>S: Candidate from the completed Planner session
    end
    Note over S: Validate candidate and persist finalizing with ID and deadline
    opt Stage has allocations
        S->>C: Finalize and collect available reports
    end
    Note over S: Commit result, output bindings and transition together
    opt Stage has allocations
        S->>C: Release allocations after commit
    end
```

This sequence shows the successful paths. [Server operations](execution/server-operations.md)
run in the tool lane without a Runtime allocation. On the [Planner path](execution/planners.md#strategies),
Passthrough and scan-plan coordinate Workers directly. Streamline and Router
run the model loop in Runtime. The [callback sequence](execution/planners.md#model-backed-dispatch)
shows who admits a turn and what happens when the Server rejects a tool call.
An explicit successful Workflow transition freezes required outputs and
commits Run success.

### Stage completion

If Scheduler-owned cancellation or interruption wins before `finalizing`, the
alternative path is `aborting` (SYS-R22). The complete StageExecution state
machine is in [Scheduler](execution/scheduler.md).

```mermaid
flowchart TD
    E["Stage before finalizing"]
    E -->|"Operation or Planner returns a candidate"| F["finalizing: drain any allocations and collect reports"]
    F -->|"Run still active"| T["accept result, bind successful outputs and commit transition"]
    F -->|"Run cancelling"| K["accept result without new output bindings or a successor"]
    T --> L["release allocations after commit"]
    K --> L
    E -->|"Scheduler-owned cancellation or interruption wins before finalizing"| AB["aborting: store StageTermination, fence writes, bounded best-effort drain"]
    AB --> R["cancelled or interrupted, without waiting for terminal A2A Task state"]
    R -->|"Run cancelling"| L
    R -->|"interrupted while Run is running"| H["Select the declared interruption action"]
    H -->|"permanent document conflict with handler"| C["on.conflict"]
    H -->|"otherwise"| I["on.interrupted"]
    I --> L
    C --> L
```

A document conflict remains an interruption. Only the operations listed in
[WFL-R100](configuration/workflows.md) can select a conflict handler.
[Project document review](artifacts/projects.md#reviewing-a-shared-document)
shows which revisions can change.

For a successful Stage, the Scheduler binds the declared Workflow outputs
in RunScope in the transaction that advances the Workflow.
The Scheduler freezes those bindings when the Run ends. On success it can
also publish eligible outputs to the Project. Replacing an existing shared
document requires a separate operation with a revision check.

The diagram shows the usual release order. If queue pause blocks a next
Stage, retry or escalation, the Scheduler can release drained allocations
while the stored candidate or termination awaits acceptance. Resuming the
queue reuses that decision. A cleanup failure keeps the affected slot
fenced. See [Allocation release](execution/scheduler.md#allocation-release).

### Recovery after a Server restart

The Scheduler reads the active StageExecution from PostgreSQL. Agents
register again and report occupied slots. The Control Plane matches those
slots by allocation ID. The Scheduler never adopts a reconnected Worker to
resume a Planner conversation. The [recovery rules](execution/scheduler.md#recovery)
distinguish these cases.

| Durable record | Scheduler action |
| --- | --- |
| Running Planner Stage with a completed trusted summary | Check the Stage deadline and recover the summary before consulting live grants. No new model call is needed. |
| Planner Stage that lost its allocations without a recoverable result | Record the interruption and drain remaining allocations. A retry gets a new StageExecution. |
| Direct operation still running | Use the same Stage identity and deadline. The [operation contract](execution/server-operations.md) governs replay of committed effects. |
| `finalizing` with a candidate | Reuse the finalization ID and deadline. Missing reports cannot discard the candidate. |
| `aborting` with a termination | Reuse the abort ID, reason and deadline. Commit the recorded cancellation or interruption. |
| Terminal Stage with outstanding allocations | Scheduler maintenance retries release outside the execution lanes. The committed transition stands. |

## Requirements

### Responsibility split

**SYS-R1.** A Workflow defines a reusable application security check or
supporting analysis as a sequence or graph of Stages.

**SYS-R2.** A Workflow can run independently of an Audit or be selected by an
Audit as part of a broader assessment.

**SYS-R3.** An Audit coordinates ordinary WorkflowRuns.

**SYS-R25.** Each Run executes a selected Workflow through the
[end-to-end path](#end-to-end-path-of-one-run).

**SYS-R4.** The Workflow Scheduler executes the Workflow graph and owns the
Stage lifecycle.

**SYS-R5.** For a Planner Stage, the Planner owns decisions within that Stage.
The Server runs Passthrough and scan-plan. Streamline and Router split the
decision loop from plan storage and dispatch under [PLN-R135](execution/planners.md).
Only the Scheduler accepts a Stage result and advances the Workflow.

**SYS-R6.** Worker runtimes and their heavy dependencies must remain outside
the Server, Scheduler and Planner packages.

### Generic execution core

**SYS-R7.** The catalog of checks is extensible. Check-specific behavior
belongs in versioned Workflow, Planner and AgentTemplate definitions,
instructions, Skills and toolsets.

**SYS-R8.** The execution core remains generic: the Scheduler manages Run and
Stage lifecycles and must not branch on security-check types.

An AuditProfile defines how selected Workflows participate in an assessment;
[Audits](audits/audits.md) owns that coordination contract.

### Deployment topology

**SYS-R9.** The baseline deployment is one VM or one physical host (LIM-SYS-1).
Runtime Agents may additionally execute on remote local hosts or cloud VMs,
using the same private mTLS control, A2A and artifact transports. Their
advertised endpoints must be reachable from the Server; placement follows
the authenticated startup declarations in CTL-R156 through CTL-R161.

**SYS-R10.** One active Server/Control Plane (LIM-SYS-2; one active Server per
PostgreSQL database is [LIM-PER-1](platform/limits.md),
[PER-R1](platform/persistence.md)), PostgreSQL and one or more lightweight
Runtime Agent processes (LIM-SYS-3) may all run on, and share, that host.
Remote Runtime processes preserve the same single-active-Server authority.

**SYS-R11.** Each Runtime Agent has 1..8 allocation slots
([LIM-CTL-4](platform/limits.md), [CTL-R112](execution/control-plane.md)).

**SYS-R12.** Each Runtime Agent executes its Worker runtimes in-process
(LIM-SYS-5). Streamline and Router also run their model loops in-process
in separate `planner@1` allocations ([CTL-R174](execution/control-plane.md)).
The Server owns the plan, dispatch and result acceptance.

**SYS-R13.** Tool execution may still use a separate sandbox where a tool
requires it.

**SYS-R14.** The baseline deployment may use the
[single-VM baseline](#single-vm-baseline) layout: one Contractor Server
process, PostgreSQL, one Runtime Agent process with configured capacity, and additional
processes as resource use or isolation needs require (LIM-SYS-3).

**SYS-R15.** On the single VM, control, A2A and artifact transports may use
loopback.

**SYS-R16.** No deployment requires Kubernetes, a controller, a separate
control-plane service, distributed scheduling, a child Worker process or a
remotely managed AgentTemplate service; none of them is a prerequisite.

**SYS-R17.** The UI is a separate static service.

The host operating systems the Server and the Runtime target, the Linux host
capabilities the allocation-scoped Podman backend requires, and the
`unsupported_platform` result of platform-dependent resource observations are
specified in [Operations](operations/operations.md).

### Trust boundaries and authorities

**SYS-R18.** Public UI and API origins use the browser-session rules of the
[Public API](api/public-api.md).

**SYS-R19.** Server-to-Runtime control and A2A traffic use the private mTLS
contract ([Control plane](execution/control-plane.md),
[Security](platform/security.md)).

**SYS-R20.** PostgreSQL remains the authority for execution metadata and for
artifact metadata with either payload backend; the artifact side is
[BLB-R1](artifacts/blob-storage.md).

**SYS-R21.** Managed configuration storage must support the durable hard-link
publication of managed configuration
([Configuration catalog](configuration/catalog.md)).

### Stage and Run completion

**SYS-R22.** If Scheduler-owned cancellation or interruption wins before
`finalizing`, the Stage takes the alternative `aborting` path: the Scheduler
stores StageTermination, fences writes, performs a bounded best-effort drain
and reaches `cancelled` or `interrupted` without waiting for terminal A2A Task
state (FAIL-SYS-1). The abort sequence and its deadlines are in
[Scheduler](execution/scheduler.md) (SCH-R52 to SCH-R58).

**SYS-R23.** A WorkflowRun owns its states separately from the Stage: the
nonterminal `initializing`, `pending`, `running`, `waiting` and `cancelling`,
and the terminal `succeeded`, `failed` and `cancelled`.

**SYS-R24.** Cancel and success serialize on the durable Run row; the first
committed transition wins (FAIL-SYS-2). The per-order effects are in
[Runs](execution/runs.md) (RUN-R44).

## Limits, failures and errors

Registry entries owned by this document:

- [LIM-SYS-1](platform/limits.md): one host, a VM or a physical host, for the
  baseline deployment; remote Runtime hosts are permitted (SYS-R9).
- [LIM-SYS-2](platform/limits.md): one active Server/Control Plane on the
  deployment host, enforced by the advisory lease of
  [PER-R2](platform/persistence.md) (SYS-R10); see also LIM-PER-1.
- [LIM-SYS-3](platform/limits.md): one or more Runtime Agent processes; in the
  single-VM baseline, with additional processes when needed (SYS-R10,
  SYS-R14).
- [LIM-SYS-5](platform/limits.md): one process for a Runtime Agent and its
  in-process Worker and Planner executors (SYS-R12).
- [FAIL-SYS-1](platform/failure-model.md): the Worker drain of a Stage whose
  cancellation or interruption wins before `finalizing` (SYS-R22); see also
  FAIL-SCH-6, FAIL-SCH-7.
- [FAIL-SYS-2](platform/failure-model.md): concurrent cancel and success of a
  WorkflowRun (SYS-R24); see also FAIL-RUN-4.

The slot bound of SYS-R11 is [LIM-CTL-4](platform/limits.md), owned by the
[Control plane](execution/control-plane.md).

This document owns no error codes. The `unsupported_platform` result of
platform-dependent resource observations belongs to
[Operations](operations/operations.md).

## Security

The trust boundaries between deployables are SYS-R18 and SYS-R19.
[Security](platform/security.md) owns the deployment trust domain, mTLS
identity, authentication, secrets and the full trust-boundary model.
