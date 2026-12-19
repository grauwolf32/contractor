# Control Plane

Requirement prefix: `CTL` · [Specification index](../README.md)

## Purpose and scope

The Control Plane is the Server component that owns Runtime Agent
registration, availability and allocation. This document owns:

- the private Server/Runtime wire contract and the private control protocol;
- Runtime Agent registration, the process-scoped `instance_id` and the
  certificate-derived Runtime Agent principal;
- the registered startup capability snapshot and how placement checks it;
- heartbeat, the confirmed control lease and observed/authoritative
  reconciliation;
- the in-memory Runtime Agent Registry;
- capability-aware placement, atomic Stage reservation and allocation pinning;
- `AllocationSpec`, `WorkerHandle` and the Agent Card secret scan;
- slot capacity and the scope of one allocation;
- the private finalize, abort and release commands and two-phase release.

It leaves to other documents:

- StageExecution states, StageContext pinning, StageTermination, retry,
  escalation, capacity backoff, queue pause, Scheduler lanes, finalize and
  abort budgets, recovery of incomplete terminal releases and the Scheduler
  steps that call the Control Plane: [scheduler](scheduler.md).
- The WorkflowRun resource and its metadata labels: [runs](runs.md).
- The Runtime process, its startup capability probes, the Runtime-side
  watchdog and fencing actions, Worker creation and teardown inside the
  Runtime: [runtime-agent](runtime-agent.md).
- Planner construction and Planner non-goals: [planners](planners.md).
- The Worker State schema, Worker session modes and Worker results:
  [worker](worker.md).
- The deployment CA, mutual TLS and the reserved Control Plane URI SAN:
  [security](../platform/security.md).
- The single active Control Plane instance and its advisory lease:
  [persistence](../platform/persistence.md).
- AgentTemplate, ModelPolicy and ExecutionConfig layering:
  [agent-templates](../configuration/agent-templates.md).
- Runtime labels, RuntimeConfig resolution and merge, the content of
  `RuntimeSettings`, credentials and Gateways:
  [runtime-config](../configuration/runtime-config.md).
- Toolset capability granularity: [toolsets](../tools/toolsets.md); workspace
  capabilities and the `workspace` allocation value:
  [workspace](../tools/workspace.md); code-analysis capability levels:
  [code-analysis](../tools/code-analysis.md); the Caido adapter channel:
  [http-caido](../tools/http-caido.md); the Podman sandbox:
  [code-execution](../tools/code-execution.md); Agent Skill pinning:
  [skills](../tools/skills.md).
- Audit Worker completion contracts:
  [worker-completion](../audits/worker-completion.md).
- The Operations Runtime snapshot and performance-metrics collection:
  [operations](../operations/operations.md).
- The private Artifact API grant:
  [artifact-store](../artifacts/artifact-store.md).
- Shared registries: [limits](../platform/limits.md),
  [errors](../platform/errors.md),
  [failure model](../platform/failure-model.md) and
  [lifecycle](../platform/lifecycle.md).

## Concepts

Terms are defined once in [the glossary](../glossary.md); the ones this
document owns are:

- **Control Plane.** The Server component that owns Runtime Agent
  registration, availability, placement and allocation lifecycle.
- **Runtime Agent Registry.** The Control Plane's in-memory index of live
  Runtime Agent processes, their heartbeat state, control leases and slot
  availability.
- **`instance_id`.** The fresh random identity a Runtime Agent process
  generates at start; it correlates and routes, and is never reused after the
  process restarts.
- **Runtime Agent principal.** The stable `runtime_agent_id` derived from the
  authenticated leaf certificate's public key, with its durable Agent labels.
- **CapabilitySnapshot.** The immutable, positive set of WorkerRuntime,
  Toolset/tool, SandboxProfile and RuntimeAdapter capabilities a Runtime
  Agent proves before its first registration.
- **Slot.** One unit of Runtime Agent capacity; the per-process slot count is
  defined by CTL-R112.
- **Confirmed control lease.** The liveness lease that advances only through a
  new heartbeat request, acknowledgement and echo round trip.
- **Observed state.** A process admission state and an allocation list
  keyed by allocation ID. The Registry owns the authoritative reservations,
  grants and release acknowledgements (CTL-R172).
- **Reconciliation.** The Control Plane's handling of a mismatch between
  observed and authoritative allocation state.
- **Allocation.** A Runtime slot assigned to a Worker or the built-in
  Planner executor (CTL-R174), identified by a globally unique, never
  reused `allocation_id`.
- **AllocationSpec.** The complete, Server-generated construction input for one
  allocation.
- **WorkerHandle.** The immutable handle used to address a prepared Worker
  or Runtime Planner executor.
- **Placement requirement.** The runtime, sandbox, tools, adapters, workspace
  and location constraints of one Worker or Planner allocation.
- **Complete injective matching.** An assignment of each required allocation
  to a distinct compatible slot. Several slots may share a Runtime process.
- **Write fence.** The fence on an allocation's grant that the Control Plane
  establishes, together with the authoritative terminal phase, before any
  outbound finalize or abort call; a write-fenced allocation never continues
  Worker execution.
- **Two-phase release.** Runtime confirms cleanup while retaining the
  fenced allocation ID. A heartbeat action then removes that ID and
  the Server confirms its absence before offering the slot (CTL-R124).
- **Insufficient compatible capacity.** The temporary placement result
  returned when no complete matching currently exists.
- **Model Stage hold.** A process-local mark that keeps model-free placement
  off a live Runtime Agent for the hold window after a model Stage that could
  use it failed placement (CTL-R155).

## Model

### Runtime Agent registration

A Runtime Agent registration represents one running process. Its
[`AgentRegistration`](../../../api/v1alpha1/runtime.proto) contains:

```text
AgentRegistration
  api_version, instance_id, software_version, started_at
  control_url, a2a_url
  supported_runtimes, supported_toolsets, supported_sandbox_profiles
  supported_runtime_adapters, capabilities, workspace_capabilities
  supported_performance_metrics_versions, placement_labels
  allocation_slots      integer 1..8, immutable for this instance_id
  observed_state
  allocations[]         allocation_id, observed_state
```

The Runtime freezes its startup capabilities for the process lifetime.
The placement checks below distinguish runtime, tools, sandbox, adapters,
workspace and location (CTL-R71 to CTL-R83).

### Runtime Agent principal

The durable principal record is conceptually:

```text
RuntimeAgentPrincipal
  runtime_agent_id
  sorted labels
  monotonically increasing uint64 label_revision (starts at 1)
  created/updated timestamp and audit actor
```

### Heartbeat

A request contains:

```text
AgentHeartbeat
  api_version
  instance_id
  heartbeat_seq        positive process sequence
  echoed_ack_seq       zero before the first acknowledgement
  observed_state       idle | allocated | draining | fenced
  allocations[]        unique IDs within declared capacity, each allocated | draining | fenced
  sandbox_images[]     optional local manifest pins and status (CTL-R184)
```

Control Plane responds with:

```text
HeartbeatResponse
  api_version
  ack_seq              equal to the accepted heartbeat_seq
  action               continue | reregister
  allocation_actions[] at most 16 unique allocation IDs, each drain | release
  requested_sandbox_images[]  optional union of pins needed by waiting Stages
```

```mermaid
sequenceDiagram
    participant R as Runtime Agent
    participant C as Control Plane
    R->>C: registration (instance_id, CapabilitySnapshot)
    C-->>R: API version, heartbeat interval, lease duration
    R->>C: heartbeat (heartbeat_seq n, echoed_ack_seq m, allocations)
    Note over C: last_seen advances on every valid authenticated request
    C-->>R: ack (ack_seq n, action, allocation_actions)
    Note over R: new ack for a sequence it sent renews the local lease
    R->>C: heartbeat (heartbeat_seq n+1, echoed_ack_seq n, allocations)
    Note over C: echo names an ack this entry issued, so the confirmed lease advances
```

### AllocationSpec

```text
AllocationSpec
  globally unique allocation_id
  run and stage identity
  logical Agent name and resolved Namespace
  complete AgentTemplate + exact ref
  exact resolvedSkills refs and package digests selected by WorkflowRun
  effective ModelPolicy + exact ref for a model-backed allocation
  effective Worker contextManagement branch (none, terminal@1 or compact@1)
  summarizerModelPolicy for terminal@1 or compactorModelPolicy for compact@1
    as a separate field alongside contextManagement (WRK-R184)
  exact WorkerRuntimeRef
  RuntimeSettings supplied by Control Plane
  exact lease_expires_at, deadline and resource limits
```

The resolved settings travel as two fields; the content of `RuntimeSettings`
and of the provenance is specified in
[runtime-config](../configuration/runtime-config.md):

```text
AllocationSpec
  ...existing fields...
  runtimeSettings
  resolvedRuntimeConfigProvenance    safe refs/revisions/digests only
```

A Worker AllocationSpec also carries the Stage's pinned `workerSessionMode`
([worker](worker.md)), the sorted `resolvedSkills` list outside the
digest-bearing AgentTemplate body ([skills](../tools/skills.md)), an optional
`workspace` value ([workspace](../tools/workspace.md)), an optional
`preparedDocument` preparation request ([TLS-R21](../tools/toolsets.md)),
an optional
Server-pinned completion contract
([worker-completion](../audits/worker-completion.md)) and the optional
`performanceMetrics` field (CTL-R133). Optional `projectId` carries immutable
Run membership to allocation-local telemetry only; validation, replay identity
and per-span projection are defined by
[OBS-R104 and OBS-R128](../platform/observability.md).

### WorkerHandle

The Runtime returns these fields for each prepared executor:

- exact AgentTemplate ref;
- exact WorkerRuntime ref;
- globally unique `allocation_id`;
- external Agent Card;
- `leaseExpiresAt` from preparation (CTL-R107).

The Server adds `RuntimeAgentID` to its [in-memory handle](../../../internal/contracts/worker_handle.go)
for routing and authentication. This field never crosses the wire.

### Allocation states

The Control Plane's authoritative view of one allocation and its slot:

```mermaid
stateDiagram-v2
    [*] --> Idle: confirmed lease and free capacity
    Idle --> Reserved: complete matching found, Stage set reserved atomically
    Reserved --> Idle: pinned revisions changed or recomputed settings no longer fit the selected adapter capabilities; unprepared reservation released, placement retried
    Reserved --> Ready: this Runtime Agent reports ready with a compatible Agent Card
    Reserved --> WriteFenced: a batch member failed preparation, batch drained
    Reserved --> Lost: lease expired or conflicting state for this reservation
    Ready --> WriteFenced: finalize or abort issued, or another batch member failed preparation
    Ready --> Lost: lease expired or this active ID is absent or no longer allocated
    WriteFenced --> Lost: abort deadline passed without confirmed shutdown
    WriteFenced --> Released: StageExecution terminal (or Queue Pause exception), private Runtime cleanup acknowledged, route, grant and lease removed
    Lost --> Released: Runtime reconnects, reconciliation reissues abort or drain, cleanup acknowledged
    Released --> Idle: ID absent and release acknowledgement echoed
```

Readiness is per allocation; the complete `WorkerHandle` map is returned only
when every allocation of the Stage is `Ready` (CTL-R93).

## Requirements

### Responsibilities and boundaries

**CTL-R1.** Control Plane owns Runtime Agent registration, availability
and allocation. It checks the WorkerRuntime selected by each AgentTemplate,
chooses free Runtime Agent capacity and returns ready `WorkerHandle` values to
the Workflow Scheduler.

**CTL-R2.** Control Plane manages allocation lifecycle, not Planner
algorithms, Worker objectives or A2A Task semantics.

**CTL-R3.** Physical placement belongs to Control Plane, not to
the Workflow Scheduler or a Planner. Control Plane sends the resolved template
of a Stage binding to a Runtime Agent with a free slot. The allocation identity and
scoped access context are generated for that assignment. Ownership of product
semantics and of the binding's logical name and Namespace is specified in
[TPL-R66](../configuration/agent-templates.md).

**CTL-R4.** Control Plane verifies that the deployment supports the
template's runtime ref and places that ref directly in `AllocationSpec`. The
selected Runtime Agent validates it against its own build and creates the
Worker instance ([runtime-agent](runtime-agent.md)).

**CTL-R5.** Workflow YAML, AgentTemplate, Planner and public API input
cannot supply executable paths, modules, registry locations, raw image
references or process arguments. [WFL-R116](../configuration/workflows.md)
permits selection of a catalog environment for the sandbox only.

### Private wire contract

**CTL-R6.** The private Server/Runtime surface has one current set of
strict models under `apiVersion: contractor/v1alpha1`. Registration, allocation
settings, reports and their consumers use the current fields under the
original model names, with one schema and fixture catalog
(CTL-R8).

**CTL-R168.** An optional engagement projection on AllocationSpec is
resolved from the trusted Run/Stage reservation, outside Registry locks.
Ordinary Runs use the original typed input fork under RUN-R112–115; Audit-managed
Runs use the immutable Start baseline under AUD-R247–248. The product-layer
`internal/controlplane/engagementadapter` implements the core's synchronous
allocation-preparation port. It composes Run/Audit authority, infrastructure denyset
assembly and private identity material lifetime around the prepare call;
AuditService retains baseline interpretation and credential-reference authority.
The Runtime protocol client validates the completed AllocationSpec, rechecks its
grant immediately before dispatch and checks the returned Agent Card. It does
not resolve policy Artifacts or Audit data, or interpret engagement network policy. Composition
connects the adapter; the core package never imports it. It follows [AUD-R248](../audits/audits.md):
exact immutable attribution, no secret material, and only task-assigned routes
and identities. Offline preparation omits the typed `http`
assignment. Selected HTTP-consuming Workflow tools require `http-target@1`
from the selected Runtime advertisement; this requirement
is independent of RuntimeConfig adapter provenance. Both wire validators and
Runtime prepare reject an execution assignment whose enforcement is absent.
The assignment requires `identities`; non-anonymous entries select exact held
Basic, Bearer, supplied-cookie or combined API-key credentials.
The private projection carries no Audit ID; Run/Stage ownership already belongs
to AllocationSpec. After placement and trusted policy resolution, composition decrypts only the
exact held references through the existing synchronous credential consumer,
with its independent LIM-CTL-19 lookup deadline. It sends a secret-typed
`runtimeSettings.httpIdentities` map keyed by assigned identity, separate
from non-secret engagement attribution. Every entry's exact credential ID/kind
must match its assignment; missing, extra or mismatched entries/fields fail
prepare before target I/O. The grant is checked again after resolution and
materialization. Materialization failures retain credential, context and storage
error identity behind static safe messages, so Scheduler can apply SCH-R184;
raw provider text is never rendered. Plaintext buffers are wiped on every exit, and copied material
is dropped immediately after checking the prepare response's Agent Card,
before any later target tool call. The Runtime keeps only allocation-local private state
under [HTP-R140](../tools/http-caido.md); explicit model credential tools follow HTP-R143.

**CTL-R7.** There is no parallel legacy model, `V2` alias,
conversion fallback or separate `privateProtocolVersion` negotiation, and the
registration request and response contain no separate private-protocol version
field. Missing required current fields, including required arrays, and unknown
fields fail strict validation rather than selecting another protocol; there is
no legacy registration fallback.

**CTL-R8.** Native control and lifecycle RPC shapes are generated from
[`runtime.proto`](../../../api/v1alpha1/runtime.proto). Domain JSON schemas live in
[`api/v1alpha1`](../../../api/v1alpha1/) and shared valid/invalid fixtures in
[`api/testdata/v1alpha1`](../../../api/testdata/v1alpha1/). Go/Python wire
parity checks use this single catalog, and generated stubs, strict Go/Python
domain DTOs, JSON schemas and fixtures must change together. Generation uses
pinned tools and is checked for drift.

**CTL-R149.** Protobuf messages reject unknown fields recursively and project
explicit presence into the domain decoder; required values cannot disappear
into protobuf defaults. Standard protobuf singular-field/merge semantics apply,
without an additional binary parser. JSON document and A2A DataPart consumers
retain the strict JSON rules below. The Server decodes every private message it receives
(registration, heartbeat, lifecycle responses, Worker State and the
`WorkerCompletion` a Worker returns over A2A) with one strict decoder. Besides
duplicate keys, case aliases, unknown members and trailing data, it rejects a
message that omits a member its schema requires wherever the Go type is used,
or sets any member or typed map value to null where the schema does not allow
null, instead of reading the member's zero value. Optional members are omitted,
never null, unless their schema explicitly allows null. Untyped JSON retains
the nulls its schema permits. Required nullable Worker State members remain
present and nullable. The Go types declare these members, and a test holds the
declarations to the schemas' `required` and nullability rules; a member required
only in some branches or places stays with semantic validation. The generated
cases in
[`required-member-cases.json`](../../../api/testdata/v1alpha1/required-member-cases.json)
omit every required member and set to null every object member and map value
of every valid fixture whose null the schema rejects, and the
schema, the Server and the Runtime reject each. The only exceptions are the
isolated parts of a `RuntimeReport`: malformed adapter metrics
([OBS-R36](../platform/observability.md)) and a malformed resources block
(CTL-R136) are discarded as incomplete telemetry instead of failing the report.
Like the Runtime codec, the decoder classifies a missing or wrong `apiVersion`
as a version error before any member error. Runtime private JSON and A2A
readers enforce exact wire names in nested models too; Python field-name
aliases are not alternate protocol members. Optional positive ModelPolicy
limits reject an explicit zero instead of reading it as omission.

**CTL-R152.** A private wire text field that must not be blank, such as the
`StageContentRequest` objective or an error message, is blank when it is empty
or holds only Unicode White_Space characters, the characters Go's
`strings.TrimSpace` removes; a field that must be trimmed is compared with the
same set. The information separators U+001C to U+001F are text. The Server and
the Runtime apply one definition per language, pinned by
[`blank-text-cases.json`](../../../api/testdata/v1alpha1/blank-text-cases.json),
and the Runtime's checks of Audit result text, finding proposals and Skill
manifests that the Server repeats use it as well, so text one side accepts is
never refused by the other as blank.

**CTL-R153.** A private wire string that the Server and the Runtime bound in
UTF-8 bytes states that bound in its schema as `x-maxBytes` beside the
character bound `maxLength`, so the schema and both implementations reach one
verdict on the same document. The generated cases in
[`mutation-cases.json`](../../../api/testdata/v1alpha1/mutation-cases.json)
replace each `enum` or `const` member of every valid fixture with a value
outside it, lengthen each bounded string one character past `maxLength`, add a
member to each closed object and repeat a key of each object. The Server and
the Runtime reject every such case, and the schema every case but the repeated
key, which a JSON parser does not report; the isolated parts of a
`RuntimeReport` named in CTL-R149 are the only exceptions. A string of
`maxLength` characters that is one UTF-8 byte too long receives the same
verdict from all three.

**CTL-R9.** The document version does not collapse
independently versioned Toolsets, completion contracts, workspace packages,
Audit package formats or A2A envelopes; their own versions remain explicit.

**CTL-R10.** Changes to this private surface require compatible
Server/Runtime builds rather than a silent downgrade to an older shape.

### Private connection reuse

**CTL-R163.** The Server and the Runtime Agent reuse verified private TLS
connections instead of opening one per request. Every new connection
completes TLS 1.3 with full certificate verification, without session
resumption, and passes the caller's peer check before its first request byte:
the Server's check binds it to the expected Runtime Agent principal (CTL-R19,
CTL-R20), the Runtime's check requires the Control Plane role
([security](../platform/security.md)). A connection verified for one expected
principal is never offered to a request for another principal or another
endpoint: the Server keeps connections per expected principal and endpoint,
the Runtime per Control Plane origin. A connection carries no authority of its
own; the receiver derives the peer principal from each request's verified
certificate and authorizes the allocation, instance and grant that the
request names (CTL-R17, CTL-R18).

**CTL-R164.** Each set of reusable connections has one owner, which closes it,
and no connection outlives its owner. The Server's Runtime control client is
owned by the Server process: releasing an allocation retires the channels
of its Runtime principal (CTL-R124), closing them after active sibling calls finish, and Server shutdown closes the rest after
the Scheduler has stopped.

The Server's A2A invoker owns a separate channel set. Overlapping invocations
for the same verified Runtime principal and endpoint share the current HTTP/2
channel. Each retains the endpoint through `SendMessage`, polling and
best-effort `CancelTask`. Each RPC borrows a generation independently under
CTL-R165. A sibling can finish or cancel without closing the channel between
another invocation's polls. The last invocation retires the endpoint before
returning. Tenant, Task and context correlation remain invocation-local.

A dedicated connection per invocation would exhaust the shared TLS listener
(LIM-CTL-24) at full allocation capacity (LIM-CTL-4) with the control
connection still open. Multiplexing preserves the pre-handshake bound.
Reassess the transport budget if control or A2A owners change or either
call limit becomes smaller than supported simultaneous demand.

The Runtime process owns one gRPC channel for bootstrap, registration and
heartbeats, an allocation-domain channel owner and a separate connection set for Artifact payload traffic, so a heartbeat never waits
behind an Artifact transfer, and closes them at shutdown after its private
listener has stopped. Closing ends idle connections at once and a connection
in use when its exchange ends; an exchange started after its owner closed
fails without opening a connection. Invalidation follows from the keys: a
request for another principal or endpoint never uses a connection, and the
connections of a deleted principal or of an endpoint a Runtime left when it
registered again close at release or after the idle bound. A process
loads its own certificate, key and trusted CA at startup, so a change to them
takes effect at restart, which closes every set.

**CTL-R165.** Reuse is bounded on both sides. The Go Server's native channel
owner admits at most LIM-CTL-16 active calls per principal and endpoint,
using one current HTTP/2 channel. Exhaustion returns `ResourceExhausted` within
the caller's deadline. Retired channels finish only existing calls and remain
inside the same call bound. At LIM-CTL-17 it evicts the least recently used
idle endpoint. If every entry has an active RPC or retained invocation,
it rejects admission.

The Server closes idle channels at LIM-CTL-14 and replaces aged channels before
another call at LIM-CTL-15. Runtime control serializes calls within their
original deadlines. Independent allocation-domain and bulk owners each lease
at most four exclusive channels and admit at most 32 calls including waiters
(LIM-CTL-28/31). Within the allocation pool, at most three channels can serve
PlannerOperation. A callback can wait for a Worker on the same Runtime to
list or check artifacts. Planner calls count toward the 32 calls while waiting
for their sublimit, before taking a shared channel and within the original
deadline. Other operations can use all four channels. The pools retire
idle/aged channels before borrowing them. Closing
or cancelling a call cannot terminate a sibling allocation's leased channel.
No request starts on an aged channel, so later calls verify a renewed or
replaced peer certificate. Reuse never extends a call deadline.

The HTTP private Server listener and Runtime operational probe listener close
idle keep-alive connections under LIM-CTL-13; private clients retire their idle
channels earlier. There is no private HTTP origin pool or HTTP response parser.
The Go owner (`internal/mtls`) and Runtime native wire limits pin their shared
lifetime policy through
[`private-connection-reuse.json`](../../../api/testdata/v1alpha1/private-connection-reuse.json).
Its Server call ceiling is separate from the Runtime's channel admission.

**CTL-R166.** Reuse changes neither request deadlines, error classification
nor retry semantics (FAIL-CTL-11). Native retries and hedging are disabled;
reconnection does not authorize a new semantic mutation. Control calls
retire the affected generation on cancellation or transport or protocol
failure. Retirement never interrupts borrowed sibling calls. Cancelling one A2A RPC
cancels its stream. Best-effort Task cancellation uses the retained endpoint
before the invocation releases it. The original call deadline covers admission,
connection establishment, actual-peer verification, encoding and response
validation. A failed peer check sends no application bytes to that peer.

A lost response is reconciled only by the existing owner: heartbeat sequence,
finalization/abort identity, Artifact expected revision or the operation's
existing receipt. The connection owner never creates a new identity or silently
replays an append. Native error details have exactly bounded `code`, explicit
`retryable` and `request_id`; status code, unknown fields, correlation grammar
and optional bounded `RetryInfo` are validated before their values reach a
caller. Remote status text never becomes a domain diagnostic.

**CTL-R180.** The Server emits one operator warning per failed allocation
lifecycle call and none on success. A pre-dispatch failure without an
attributable call emits one batch warning. The warning records only the
existing bounded `request_id`, `allocation_id`, `runtime_instance_id` and
the following classifications. Invalid or unavailable resource IDs are
omitted or empty. The outgoing request and its warning use the same request ID.

- `operation` is `prepare`, `finalize`, `abort` or `release`. Each has its own
  record. Failed-prepare cleanup never replaces the initial failure.
- `phase` is `validation`, `prepare_spec`, `lease`, `admission`, `encode`,
  `channel`, `invoke`, `decode` or `response` (domain and identity checks).
- `grpc_status` uses only canonical gRPC names. Use `none` before an RPC
  status exists, `Canceled` or `DeadlineExceeded` for local cancellation or
  timeout, `Unknown` for unclassified invocation errors and `OK` for a
  successful transport whose reply fails decoding or validation.
- `acceptance` is `not_sent` before invocation. Once invoked it remains
  `unknown` on failure except for an explicit pre-dispatch refusal with a
  valid error detail matching the outgoing request ID. Only non-retryable
  `InvalidArgument` with `invalid_request` and retryable `ResourceExhausted`
  with `control_rpc_capacity` establish `rejected`. A status alone, missing
  reply or invalid response cannot prove acceptance or rejection.

No error text, remote code, payload, endpoint, credential or configuration
value enters this warning. It provides no receipt or authority to retry,
release or change placement. Live heartbeats do not prove delivery of a
Server-initiated RPC.

**CTL-R11.** On process start a Runtime Agent generates a fresh random
`instance_id`. It retains that value in memory across registration retries and
Control Plane reconnects, but does not reuse it after its own restart.

**CTL-R12.** Registration with the same `instance_id` is idempotent
(FAIL-CTL-1). The `instance_id` is a correlation and routing identity, not an
authentication credential; mTLS authenticates the agent and derives its stable
principal.

**CTL-R151.** Control Plane answers a rejected gRPC request with a status and
one typed `ErrorDetail` containing `code`, `retryable` and `requestId`.
Remaining HTTP families use the JSON envelope `code`, `message`, `retryable`
and `requestId`. `retryable` is its
verdict on whether the same request can succeed later: a registration that
fails strict validation (`invalid_request`) is not retryable; a conflict with the
current Runtime Agent state and an internal failure are. The Runtime Agent
follows the flag ahead of the transport status and never logs remote error text
([RTA-R113](runtime-agent.md)).

**CTL-R13.** For the live instance, Control Plane records the last
accepted registration/heartbeat request, the issued and confirmed heartbeat
sequences, and the configured capacity and observed and authoritative allocation facts.

**CTL-R14.** `software_version` is a bounded version string reported by
the Runtime Agent binary itself. It is observation metadata for Operations and
diagnostics; the Server neither substitutes its own build version nor treats
this string as a placement capability or trust assertion.

**CTL-R15.** The registration request carries the mandatory
`supportedRuntimeAdapters`, a sorted unique array that may be empty.

**CTL-R16.** The closed registration response contains only `apiVersion`,
`heartbeatIntervalSeconds` and `confirmedLeaseSeconds` (CTL-R39). Principal
identity, authoritative labels and their revision remain Server-owned facts
used for authentication, placement and allocation provenance; they are not
echoed to the Runtime. Unknown response fields are rejected.

**CTL-R17.** The accepted registration binds
`(runtime_agent_id, instance_id)` for the process lifetime. Every later
registration retry, heartbeat, private Artifact call and final report carrying
that `instance_id` or allocation must arrive through the same
certificate-derived principal; a different CA-valid peer is rejected.

**CTL-R144.** Control Plane associates lifecycle messages and final reports
with the Runtime Agent to which the allocation was issued.

**CTL-R145.** The principal binding (CTL-R17) and the report association
(CTL-R144) protect execution-state consistency only; they are not per-Agent
RBAC and give different Runtime Agents no different privileges.

**CTL-R18.** Control Plane and the private Artifact API bind every
live `instance_id`, allocation and report to that same principal, so a
different CA-valid Runtime Agent cannot claim the allocation or its
RuntimeSettings. This is consistency and secret-recipient binding, not a
label-derived permission model. The private Artifact API grant applies it as
[ART-R42](../artifacts/artifact-store.md).

**CTL-R19.** The registered control and A2A endpoints must present
a CA-valid leaf with the same SPKI fingerprint when Control Plane connects to
them; normal DNS/IP SAN verification still applies. A Runtime Agent therefore
cannot register another trusted agent's endpoint and cause Control Plane to
deliver that allocation's RuntimeSettings or A2A traffic to the wrong peer.

**CTL-R20.** A Runtime Agent cannot supersede another agent: only a
later process of the same certificate principal replaces an earlier
registration that shares its control or A2A endpoint. An overlapping endpoint
registered by a different principal leaves the other process, its allocation
and its control lease untouched.

**CTL-R21.** A restarted Runtime Agent under the same certificate
principal registers with a new `instance_id` and retains the Control Plane's
durable Agent labels. It cannot adopt a Worker or allocation belonging to its
previous process instance. The old registration becomes unavailable after its
confirmed control lease expires, and any active StageExecution using that
allocation enters `aborting`: the Workflow Scheduler records an interrupted
StageTermination, completes the bounded abort path and then applies the
declared interrupted policy, which is to retry with a new StageExecution, use a
configured escalation executionConfig or fail the Run
([scheduler](scheduler.md)).

### Runtime Agent principal and labels

**CTL-R22.** The Server derives the stable `runtime_agent_id` as
lowercase hex `SHA-256(DER SubjectPublicKeyInfo)` of the authenticated Runtime
Agent leaf certificate. The Runtime Agent does not claim this value in JSON.

Rationale: labels assigned through Operations need a stable subject, while
`instance_id` intentionally changes on every process restart.

**CTL-R23.** The principal binds durable Agent-label
configuration and observed process incarnations to an authenticated, trusted
peer but grants no different Runtime authorization role.

**CTL-R24.** Each concurrently running logical Runtime Agent must
use its own certificate/key pair, even on one VM; operators running two agents
on one VM issue two certificates from the same deployment CA. Two processes
using the same key are the same principal. The Registry rejects a second
live `instance_id` for that principal, regardless of slot count.

**CTL-R25.** Renewing a certificate with the same public key
retains the principal. Rotating the key creates a new unlabeled principal;
labels are not copied automatically between
fingerprints. Operations may assign the same desired label set to the new
principal before retiring the old certificate.

**CTL-R26.** Registration carries no RuntimeConfig label assignment. On the
first registration of an unseen principal, Control Plane atomically creates its
record with an empty label set and label revision 1 (LIFE-CTL-4). Later
registrations preserve its stored label set, revision and mutation metadata.
The Control Plane database is authoritative from creation; operators and
deployment scripts assign labels explicitly through the Operations API.

Rationale: certificate keys identify agents, Runtime startup owns process
capabilities and placement declarations, and Server owns per-agent infrastructure
overrides. Startup label seeding created an apparent second configuration owner
whose changes stopped applying after first registration. A single Server-owned
set avoids that ambiguity without adding declared/managed label layers. Revisit
this boundary only for an explicit deployment requirement to change assignment
authority; environment capabilities remain Runtime-owned.

**CTL-R27.** Durable certificate principals and their label
assignments are configuration records only; they never imply that a process is
live, leased or eligible.

**CTL-R28.** A label or configuration change affects only a future
allocation; an allocated Worker retains its immutable RuntimeSettings snapshot.

**CTL-R139.** The Runtime Agent receives no mutable label-update command, does
not restart or re-probe its environment on a label change, never interprets the
label name and never mutates an active RuntimeSettings snapshot. Label-set
replacement is specified in [runtime-config](../configuration/runtime-config.md).

**CTL-R29.** A mismatch between the adapters a principal's labels
require and the adapters its live instance advertises is not a label mutation
error, because the principal may be offline or restart with a different
immutable environment. It makes that live instance ineligible for placement and
is visible in Operations.

### Capability snapshot

**CTL-R30.** The `CapabilitySnapshot` maps directly to the
registration fields; there is no second capability document or Server-side
environment catalog.

**CTL-R31.** Only positive capabilities are registered. Probe
failures remain bounded, redacted Runtime Agent startup diagnostics and are not
sent as placement facts. A Toolset with no usable exported tool is omitted.

**CTL-R32.** If no WorkerRuntime or no SandboxProfile passes its
probe, the process fails startup readiness and does not register an `idle`
slot. Empty Toolset and RuntimeAdapter lists are valid and can serve templates
and resolved settings that require neither.

**CTL-R33.** The RuntimeAdapter list contains at most 64
sorted unique exact refs (LIM-CTL-3); the complete registration request remains
subject to the private registration body bound.

**CTL-R148.** Registration and heartbeat validation bound every value that
Operations shows, so Control Plane rejects a registration Operations could not
show when it arrives (FAIL-CTL-1) instead of failing every Operations list
afterwards. `supportedRuntimes`, `supportedToolsets` and
`supportedSandboxProfiles` each hold at most 128 exact refs of at most 256
characters; a Toolset capability holds 1 to 256 unique tool names in the
shared name grammar `[A-Za-z0-9][A-Za-z0-9_.-]*` of at most 128 characters;
`instance_id` and a reported `allocation_id` use the resource identifier
grammar `[A-Za-z0-9][A-Za-z0-9_.:-]*` of at most 256 characters (LIM-CTL-9).
Go registration validation, the private schemas, the Runtime models and the
public `RuntimeAgentObservation` schema read these rules from one set of shared
cases, and the Server's Toolset descriptor registry exports only tool names in
the same grammar.


**CTL-R186.** `supportedToolsets` may report
`{ref: "mcp@1", tools: [], allocationDiscovery: true}` to state local ability
to discover the explicitly selected functions during allocation preparation.
Require the explicit empty array and true flag together, only for this exact
ref and `adk@1` consumption. An omitted or false flag describes static
inventory, whose 1–256-name limit remains unchanged; it cannot report `mcp@1`.
Empty inventory alone grants no discovery support. Reject remote tool names
in the discovery capability and reject this flag on another ref. Operations
projects the same flag as local capability, without claiming a connected
service. Placement uses the flag and exact version; remote availability and
permissions remain preparation facts. Existing capability collection and ref
bounds remain unchanged.

**CTL-R34.** The computed snapshot is frozen for the lifetime of
`instance_id` and reused byte-for-byte across registration retries and Control
Plane reconnects. Control Plane rejects a registration retry that reuses the
`instance_id` with a different snapshot (FAIL-CTL-1). Heartbeats carry no
capability update.

**CTL-R35.** The deployment contract requires the process environment,
enabled factory set, executable resolution and local dependency configuration
to remain unchanged after registration. Applying an environment change,
including changed adapter code or local dependencies, requires restarting the
Runtime Agent, which creates a new `instance_id`, probes again and registers a
new snapshot.

**CTL-R36.** The `v1alpha1` registration shape treats the four
capability dimensions as composable sets, so a Runtime Agent must advertise
only runtimes, Toolsets/tools, sandboxes and Runtime adapters that can be
combined safely within that process. An environment with combination-specific
incompatibilities must expose their common safe subset or run separate Runtime
Agent processes with compatible registries.

**CTL-R37.** Capabilities cover only Runtime-owned prerequisites
available before an allocation ([runtime-agent](runtime-agent.md)). Availability of an LLM Gateway URL or token,
OTLP endpoint, HTTP proxy, Artifact API grant or other RuntimeSettings supplied
later in AllocationSpec is not a physical-agent placement capability; it
follows the ordinary bounded preparation or execution failure path.

**CTL-R38.** Advertised capabilities grant no different
authorization role to otherwise equal CA-trusted Runtime Agents. Runtime
Agents may advertise different execution capabilities because their immutable
process environments contain different runtime, tool or sandbox dependencies.

### Heartbeat and confirmed control lease

**CTL-R39.** The heartbeat interval is 10 seconds (LIM-CTL-1) and the
confirmed Runtime Agent control lease is 60 seconds (LIM-CTL-2). Control Plane
returns both values on registration, not in every acknowledgement, so that the
Server remains their authority and the agent does not depend on matching local
configuration.

**CTL-R40.** Each side measures lease expiry with its own monotonic
clock; no shared wall-clock timestamp is a lease authority.

**CTL-R41.** A Runtime Agent starts a strictly increasing heartbeat
`heartbeat_seq` at process start and does not reset it across reconnects.
The acknowledgement's `ack_seq` equals the accepted sequence.
`echoed_ack_seq` is required. It starts at zero and then echoes the newest
acknowledgement received by the process.

**CTL-R42.** Registration `last_seen` advances on every valid
authenticated heartbeat request and serves observation and routing
diagnostics.

**CTL-R43.** The confirmed control lease on Control Plane advances
only when `echoed_ack_seq` advances and names an ack that the current
in-memory registration entry previously issued. Repeating the same ack never
extends the lease again, and receiving heartbeat requests alone does not keep
an allocation live or a slot eligible for placement.

**CTL-R44.** The Runtime Agent likewise renews its local confirmed
lease only after receiving a new ack for a heartbeat sequence that it actually
sent; a duplicate, delayed or unknown ack does not extend its watchdog.
Requests that reach Control Plane while all responses are lost therefore cannot
keep the confirmed lease alive indefinitely: the echoed ack stops advancing and
both sides expire (FAIL-CTL-2).

**CTL-R45.** An active allocation is live only while the confirmed control
lease is valid and the observed allocation matches Control Plane's
authoritative record, subject to the preparation transition of
CTL-R52. Free capacity is eligible only after the same round trip is
confirmed. Each preparing, active, draining or fenced allocation consumes a
slot. Foreign observations and pending releases also occupy capacity until
reconciled (CTL-R172).

**CTL-R46.** A missing ID, an unexpected observation or a process fence
can trigger reconciliation. An observation alone never releases, adopts or
replaces an authoritative allocation.

**CTL-R47.** When the confirmed lease expires on Control Plane, it
excludes the Runtime Agent from placement and irreversibly reports any active
allocation lost to the Workflow Scheduler, which enters `aborting` with an
interrupted StageTermination. A late ack cannot revive that allocation; only
reconciliation and a new allocation may return the slot to service
(FAIL-CTL-8).

**CTL-R48.** The Runtime Agent maintains the symmetric monotonic
watchdog over the same 60-second lease (LIM-CTL-2); its expiry actions and its
fenced state are specified in [runtime-agent](runtime-agent.md). While the agent
keeps reporting a fenced allocation after a lost heartbeat response, Control
Plane repeats the addressed `release` action (FAIL-CTL-7).

**CTL-R49.** An allocation-free re-registration after local
watchdog expiry starts a fresh Control Plane claim deadline, so the Runtime's
new local deadline cannot outlive Server authority. When the process reports
`fenced` with no observed allocations and the Registry has neither allocations
nor pending release acknowledgements, reply `reregister` even if the Server
lease is still live. Ordinary heartbeat echoes cannot clear a process fence.

**CTL-R50.** After Registry loss, an echoed ack from the
former Control Plane process is not recognized because the new in-memory entry
did not issue it. After re-registration, Control Plane acknowledges the next
heartbeat, and only echoing that new response establishes the fresh confirmed
control lease. The `reregister` heartbeat response itself never renews the
Runtime watchdog: if registration keeps failing, the old local deadline still
expires (FAIL-CTL-1).

Rationale: the process-monotonic heartbeat sequence avoids collision with a
delayed response without introducing a durable Server epoch or registration
generation.

### Observed/authoritative reconciliation

**CTL-R51.** Matching live allocation IDs and a confirmed lease
allow `continue`.

**CTL-R52.** After reservation and before the private `prepare`
commits locally, the reserved ID may still be absent from `allocations`.
This is a normal preparation transition even when other allocations are
already active on the same process.

**CTL-R53.** Observed `draining` is valid only when Control Plane
has issued finalization or abort for that allocation.

**CTL-R54.** The write fence is a mandatory liveness signal: an
authoritative allocation whose grant is write-fenced is never allowed to
continue execution. While Control Plane owns the fenced grant, it sends
a `drain` action for that allocation ID in `allocation_actions`. The process
action may remain `continue` while the addressed allocation shuts down. This is the fail-safe
when a private finalize or abort request is lost: a Runtime that did not
receive the explicit call still stops its Worker through reconciliation, or
exits if stop cannot be guaranteed (FAIL-CTL-5, FAIL-CTL-6).

**CTL-R55.** Terminal recovery need not reopen the Stage or
invent a new semantic terminal operation: missing reports remain incomplete
telemetry, while drain plus idempotent release eventually recovers the slot.

**CTL-R56.** Once activated, an allocation whose ID disappears or whose
observed phase leaves `allocated` unexpectedly is lost (FAIL-CTL-8).
A write-fenced grant may report `draining` or `fenced` during cleanup.
A process fence affects all its active grants. An unrelated ID in the
same heartbeat does not by itself invalidate a matching grant (CTL-R172).

**CTL-R57.** Registration or a heartbeat that reports an active
`allocation_id` triggers reconciliation with durable StageExecution state
before that slot can receive new work. An allocation of a `finalizing`
StageExecution reissues its recorded finalization, one of an `aborting`
StageExecution reissues its recorded abort, and a terminal or unknown
allocation receives an idempotent drain/release action.

**CTL-R58.** Reconnection never adopts a Worker for continued
Planner execution.

**CTL-R59.** Each unresolved allocation occupies capacity until reconciliation
(CTL-R45, CTL-R172). A fenced process offers no slots. A mismatch confined to
one allocation leaves healthy neighboring slots eligible under CTL-R73.

**CTL-R60.** A late report may be accepted as incomplete telemetry
that enriches related telemetry, but lease loss cannot be reversed into
successful completion of the interrupted StageExecution and a late report never
changes the StageTermination.

**CTL-R61.** A lost allocation is not offered for placement. If its
Runtime Agent later reconnects, reconciliation reissues the same abort before
the slot may become idle. If it remains disconnected, the agent's control-lease
watchdog ultimately destroys the Worker or exits the process.

### Runtime Agent Registry

**CTL-R62.** Control Plane keeps the live Runtime Agent
Registry in memory. Registrations, last-seen times, issued/confirmed heartbeat
sequences, control leases and current slot availability are not PostgreSQL
state, and heartbeat processing does not write one database row every 10
seconds (LIM-CTL-1).

**CTL-R63.** PostgreSQL retains only the durable execution
facts that refer to allocations, including their StageExecution association
and terminal outcome (LIFE-CTL-3).

**CTL-R64.** After a Server restart the in-memory Registry
starts empty and is not a recovery authority. A Runtime Agent process that
remained alive registers again with its existing process-scoped `instance_id`;
an agent process that also restarted uses a new one. Recovery still interrupts
every affected `preparing` or `running` StageExecution through durable
`aborting` because its Planner is not resumable, then drains any Worker
reported by the reconnected agent (FAIL-CTL-9).

**CTL-R65.** The Registry is a current live and reconciliation
index, not process history. A superseded or control-lease-expired process entry
is retired from memory as soon as it owns no authoritative allocation; an entry
that still owns an allocation remains until that allocation is reconciled and
released (LIFE-CTL-1).

**CTL-R66.** Retirement removes the full entry from the bounded
in-memory live Registry, not merely from the Operations snapshot: a superseded
or control-lease-expired process stays visible only while it owns an
authoritative allocation that still requires reconciliation, and after that
allocation is released, or immediately when it owned none, it is retired rather
than shown indefinitely as a fenced slot. Durable Runtime Agent principals
remain visible through their separate configuration resource.

**CTL-R67.** Registration performs the same expiry/retirement
sweep before enforcing the Registry's bounded live-index capacity, so
process-scoped IDs accumulated across Runtime restarts cannot permanently
exhaust admission and a new process-scoped UUID can register after any number
of historical restarts.

**CTL-R68.** Historical connection or audit data, if
introduced, belongs in a separate bounded durable facility.

**CTL-R69.** Multiple active Control Plane replicas, shared
fleet coordination and durable liveness state must not be approximated by
sharing an unfenced `runtime_agents` table. The single active Control Plane
instance per PostgreSQL database, on which the in-memory Registry and its lock
rely, is specified in [persistence](../platform/persistence.md).

### Runtime placement declarations

**CTL-R156.** A process may advertise an optional non-null `placementLabels`
array. Its only namespaces are `cloud` and `local`; a label is either the root
or slash-separated non-empty segments matching `[a-z][a-z0-9_-]*`. Labels
obey LIM-CTL-11 and LIM-CTL-12, are sorted and unique, and form one ancestor
chain: each later label begins with the preceding label plus `/`. Disjoint
provider/site branches and mixed roots are invalid. Omission or an empty
array declares no location; it never infers `local` from the host or endpoint.
Wildcards, case aliases, leading/trailing slashes and empty segments are invalid.

**CTL-R157.** Startup arguments own `placementLabels` for one authenticated
Runtime process incarnation. Placement labels participate in the immutable
registration fingerprint, so changing them under the same `instanceId` is a
registration conflict. A new incarnation can declare a new location under the
same principal once the ordinary registration and lease rules permit it.
These values never read or mutate the durable principal's RuntimeConfig
labels (CTL-R26), and require no RuntimeConfig binding. A location is an
operator declaration from an authenticated deployment peer, not independent
cloud-provider attestation or a new authorization role.

**CTL-R158.** Operations exposes an incarnation's actual `placementLabels`
as a detached optional array in its Runtime Agent observation. Observation
validation uses the same grammar as registration; changing a returned
registration or observation must not mutate the Registry's stored declaration.
Declarations follow the existing incarnation retirement lifecycle.

### Runtime location matching

**CTL-R159.** Every placement request carries the Run's pinned
`requiredPlacementLabels`. A required path matches an actual declaration when
`actual == required` or `actual` starts with `required + "/"`. Each required
path must match at least one declared path; all requirements are combined with
AND. The slash boundary is significant: `cloud` matches `cloud/aws`, while
`cloud/aws` does not match `cloud/aws-test`. Empty requirements allow every
otherwise compatible Runtime, including undeclared locations; a non-empty
requirement never matches an undeclared location.

**CTL-R160.** Control Plane applies location matching while building candidate
edges, when reserving the complete Worker set under the live Registry lock,
when pinning allocations against the immutable Run, and when computing model
Stage holds (CTL-R155). It preserves the complete injective matching contract
of CTL-R83. A valid requirement without a complete compatible fleet returns
ordinary insufficient capacity, uses existing backoff and cancellation, and
never broadens to another location. A matching Runtime that connects later is
eligible at the next assignment. Existing allocations do not move.

**CTL-R161.** Allocation rows retain each selected incarnation's actual
`runtime_placement_labels` as a canonical immutable declaration, independent
of RuntimeConfig provenance and of current fleet liveness. Their API projection
uses `placementLabels`; no replacement incarnation can reinterpret historical
placement. A reservation receipt includes the required selection, and cached
receipt reconciliation rejects a changed placement request before resolving
mutable dependencies. Retention and purge follow the owning Stage allocation.

### Sandbox image readiness

**CTL-R184.** A new sequenced heartbeat replaces the process-local
`sandboxImages` inventory. Both inventory and response
`requestedSandboxImages` are optional, sorted by unique platform pin, one
architecture, 1–8 entries when present. A pin is `amd64@sha256:<hex>` or
`arm64@sha256:<hex>` using [CAT-R91](../configuration/catalog.md). Omission
means empty. Duplicate sequences replay the original response. Reregistration
never requests images. No heartbeat request grants an allocation or a lease
extension beyond ordinary acknowledgement.

**CTL-R185.** For an explicit environment, match all bindings using the
ordinary location, capability, principal, adapter and configuration rules
on live slots including busy ones. Prefer a complete ready assignment, then
include fetching and finally cold entries. An offline-only entry satisfies
only the isolated profile. No matching policy pin on an otherwise compatible
Runtime is a denial. If every possible assignment needs a failed or denied
image, return the classified preparation failure. An absent compatible fleet
still waits. Track at most eight waiting Runs per process, one pin per Run
on that process. Return their unexpired union on heartbeat. Keep at most
80,000 Run deadlines in the Registry (10,000 processes times eight slots).
At capacity, defer new cold requests without publishing pins. Expiring or
replacing a process frees its pins and preserves the Run deadline. Detach
on cancellation, settled failure or readiness. Server restart reconstructs
demand from ordinary claims. At reservation recheck readiness under the
Registry lock and send the exact matched pin as `AllocationSpec.sandboxImage`
only for bound Podman Workers. Replays match the full original binding.

### Capability-aware placement

**CTL-R70.** The currently connected fleet is not consulted while
loading a Workflow, resolving an AgentTemplate or creating a WorkflowRun; those
steps validate exact refs and tool names against Server descriptors. Physical
availability is ephemeral and is evaluated only while a StageExecution is in
`preparing`, so an eligible Runtime Agent may connect after the Run was
created.

**CTL-R71.** For one resolved Stage Agent binding, the placement
requirement is exactly:

```text
required runtime = AgentTemplate.runtime
required sandbox = AgentTemplate.sandboxProfile
required tools   = each AgentTemplate.toolsets[ref].tools
required adapters = RuntimeAdapters referenced by resolved Run + Agent label settings
required workspace mode = Stage context.workspace.mode, when workspace exists
required workspace storage = local for podman@1 or podman-network@1; otherwise no storage constraint
```

**CTL-R72.** For each candidate slot, Control Plane first
resolves the pinned default and Run-selected Runtime labels plus that
candidate's Agent Runtime labels and derives the required adapter set
([runtime-config](../configuration/runtime-config.md)).

**CTL-R73.** A Runtime Agent is a candidate only when it has a free slot,
has a confirmed control lease, is otherwise placement-eligible,
advertises the exact runtime and sandbox refs, its advertised tool set is a
superset of every selected tool for each exact Toolset ref, its advertised
adapter set contains every adapter required after combining that principal's
Agent labels with the pinned Run labels, and it satisfies the binding's
workspace requirements of CTL-R71. Placement checks the explicitly
reported exact runtime, tool, sandbox and adapter capabilities. For a
model-free Stage the Agent must also not be held for a waiting model Stage
(CTL-R155).

**CTL-R74.** Extra capabilities neither activate settings or
adapters, change Worker behavior nor become model-visible; extra advertised
tools are never exposed implicitly.

**CTL-R75.** Placement never requires a Run RuntimeConfig label name to appear in
the candidate's Agent RuntimeConfig label set: these labels are configuration inputs, never an
equality or affinity predicate between Run and Runtime Agent. A Run `debug`
configuration applies to an unlabeled Runtime Agent when that process
advertises the resulting required adapter; Agent labels are only the
higher-precedence candidate-specific configuration layer defined in
[runtime-config](../configuration/runtime-config.md).

**CTL-R76.** When a candidate lacks a required adapter, Control Plane
tries another candidate or reports temporary insufficient compatible capacity.

**CTL-R77.** Placement rejects a selected Caido Toolset when the
effective labels do not resolve the `caido-graphql@1` adapter, and chooses an
Agent advertising that adapter ([http-caido](../tools/http-caido.md)).

**CTL-R78.** For a binding selecting `podman@1` or `podman-network@1`, placement requires
the exact runtime, profile, selected tools and local direct workspace
capability, as well as the registered profile/tool compatibility. These are
binding-specific requirements: a different Worker in the Stage may continue to
use its own compatible profile ([code-execution](../tools/code-execution.md)).

**CTL-R79.** Apart from the Podman profiles' requirement, workspace
`storage` is operational diagnostics: placement requires the requested
workspace mode and the exact Toolset/tool capabilities,
and the Scheduler does not prefer local over memory storage
([workspace](../tools/workspace.md)).

**CTL-R80.** When a binding pins an Audit completion contract,
placement requires a Runtime Agent that advertises the contract in
`capabilities.completionContracts` as well as the selected Toolset capability.
This capability, unlike resource diagnostics, constrains placement and direct
preparation and fails closed when unsupported; retry and placement preserve the pinned choice and
never downgrade silently to ordinary completion on an older Runtime
([worker-completion](../audits/worker-completion.md)).

**CTL-R81.** The optional resource-diagnostics capability
(`supportedPerformanceMetricsVersions`) does not constrain placement or change
the allocation lifecycle: a Server must not filter placement on it.

**CTL-R82.** The Server derives placement requirements from the reserved
WorkflowRun metadata keys `cloud` and `local` before capability matching
(CTL-R159). Other metadata labels do not participate in Runtime capability
matching or RuntimeConfig merge provenance, and a Runtime process does not
interpret `purpose` or `eval.*` ([runs](runs.md)).

**CTL-R83.** Before reserving any capacity, Control Plane must match every
required Worker and the additional Planner executor when present (CTL-R174)
to distinct eligible slots across Runtime Agents. It must not greedily consume a
broadly capable agent when that would hide an existing complete assignment. A
deterministic maximum bipartite matching or an equivalent complete algorithm
satisfies this contract; the particular equally valid assignment is not
Workflow semantics.

**CTL-R84.** If no complete matching currently exists,
Control Plane returns temporary insufficient compatible capacity (FAIL-CTL-3).
This is not a Stage failure: the StageExecution remains `preparing`, no slot is
reserved and the Scheduler's bounded capacity backoff applies until capacity
appears, the execution deadline expires or cancellation is requested
([scheduler](scheduler.md)). It covers both busy compatible agents and an
environment capability that is not yet represented in the live fleet, and,
for a model-free Stage, compatible slots held for a waiting model Stage
(CTL-R155).

**CTL-R179.** An explicit deterministic configuration rejection is distinct
from missing capacity. After the ordinary placement/principal-refresh pass
cannot place the Stage, Control Plane checks configuration resolution for all
location- and template-capability-compatible live candidates, including busy
ones. Model-free work performs this check after its placement pass observes
a configuration rejection; insufficient idle slots alone remain a capacity
condition. If a binding has a candidate-local configuration rejection and no live
candidate with a successfully resolved configuration, it returns a permanent
configuration rejection rather than insufficient capacity. This includes
unauthorized main, compactor and summarizer policies, missing selected
credentials/configuration, and model-free Runtime configuration failures.
A successfully resolved busy alternative, a candidate missing an adapter,
absent fleet/location/capabilities and insufficient slots remain capacity
conditions. No partial reservation is exposed. Before rejecting, any busy
principal not already refreshed in the attempt is read once; a changed
principal defers the decision to a fresh attempt. Opaque repository/provider
errors and cancellation remain their original outcomes, not configuration
rejections. Scheduler owns the durable result ([SCH-R187](scheduler.md)).

**CTL-R155.** On a Runtime Agent that model and model-free Stages share, a
model Stage comes first ([SCH-R176](scheduler.md)). A placement request
states whether its Stage is model-free, that is of lane class `tool`
(SCH-R175); a model-free request that binds a model Worker is invalid. When
placement of a Stage that is not model-free returns insufficient compatible
capacity, Control Plane resolves the Stage's placement requirements against
every live Runtime Agent, idle or allocated, exactly as placement resolves
them (CTL-R71 to CTL-R83). If a complete matching exists among those Agents,
every live Agent that some binding of the Stage could use is held for the
hold window (LIM-CTL-10); otherwise nothing is held, so a Stage that could not
be placed even with every allocation released never holds an Agent.
Placement of a model-free Stage treats a held Agent as unavailable; placement
of any other Stage, and the replay of a reservation that already exists,
ignore holds. Only a later failed placement of a model Stage extends a hold,
and nothing ends it early. A hold is advisory, process-local Registry state
like a reservation: it reaches no database, Runtime or public API, a Server
restart clears it, and a failure in the Registry hold computation itself
holds nothing and never changes the placement outcome. The preceding
configuration classification and its repository/provider errors follow
CTL-R179.

**CTL-R85.** Planner never chooses, observes or changes physical
placement.

### Atomic Stage reservation and allocation pinning

**CTL-R86.** Control Plane reserves capacity for the complete Stage
allocation set as one in-memory operation. Under the single Control Plane
instance's registry lock it either moves enough `idle` slots to `reserved` or
changes no slot at all; a Stage requiring three Workers therefore never holds
two slots while waiting for the third, and the Planner never receives a partial
`WorkerHandle` map.

**CTL-R87.** No database or network operation occurs while holding the
in-memory Runtime Registry lock.

**CTL-R88.** Allocation resolution has one durable linearization
point before any Runtime prepare request. Control Plane first reads candidate
principal label-set revisions and the current binding revisions for those
Agent labels; default and Run-selected Runtime-label refs already come from the
immutable Run snapshot. It then computes a complete compatible matching. After
reserving the complete slot set in memory, it locks the relevant Agent-label
binding rows in lexical order and the selected principal rows by
`runtime_agent_id`, verifies those revisions, re-resolves the settings and
durably records each exact revision plus the non-secret allocation config
snapshot. It sends no AllocationSpec before that transaction commits.

**CTL-R89.** All Run creation, binding mutation, Agent-label mutation
and allocation-pinning transactions use the same binding-then-principal lock
order. A transaction locks its binding set with one statement and its
principal set with one more, each in the bytewise order of its keys (label,
`runtime_agent_id`), which the statement keeps whatever the database
collation, so overlapping sets cannot deadlock. Run creation, Agent-label
validation and allocation pinning lock bindings shared, so their sets never
wait for one another; a binding mutation locks its bindings exclusively and
so waits for, and excludes, every transaction that holds one of them.
Principal rows are always locked exclusively. A duplicate or malformed key
refuses the set before any statement, and a missing row fails the whole set.

**CTL-R90.** If any revision changed or the recomputed settings no
longer fit the selected adapter capabilities, Control Plane releases the
unprepared reservation and retries placement for the same StageExecution
(FAIL-CTL-4). A concurrent Agent-label or binding mutation serializes on those
rows: if allocation pinning commits first, the mutation affects the next
allocation; if the mutation commits first, this allocation observes the new set
or binding. Control Plane likewise drops a committed reservation that no
Runtime was asked to prepare when Queue Pause defers its Stage's admission
([SCH-R152](scheduler.md)): no Runtime observed a prepared allocation, so the
slot needs no reconciliation heartbeat, and unlike the release of a prepared
allocation no released reservation remains, so placement for the same
StageExecution can run again. A write-fenced, lost or prepared reservation is
not dropped this way.

**CTL-R162.** A placement attempt is one evaluation of a placement request:
its first pass; when that pass returns insufficient compatible capacity, one
re-read of the durable principals of location-matching candidates with free slots
and, when any principal changed, one more pass; and, for a model Stage that
still finds no capacity, the configuration classification and hold computation
(CTL-R179, CTL-R155). A model-free Stage with an observed configuration
rejection also checks live alternatives before classifying it. Within one attempt
Control Plane reads each pinned default and Run-label version, each
Agent-label binding with its version and each LLM or Runtime credential's
metadata at most once, and resolves each binding for one exact ordered
Agent-label set at most once, however many candidates or passes share them;
a candidate-local resolution failure is reused the same way. A candidate first
considered by a later pass, such as an allocated Agent that only the hold
sees, is resolved there from the same observations. A principal re-read that
changed any principal, and a pinning transaction that found a changed
revision or setting (CTL-R90), prove that a mutation committed after the
attempt's reads, so the attempt discards every binding, credential and
resolution observation before its next pass or hold and keeps only the
immutable pinned versions. A repository or credential backend error in a
placement pass or the principal re-read still ends the attempt with that
error; this includes reads needed to classify busy alternatives (CTL-R179).
Each principal is re-read at most once in the attempt, including the busy
principals checked before rejection. The advisory Registry hold has no
repository reads of its own. No observation outlives the attempt: the
next attempt, such as the next Scheduler poll of a waiting Stage, reads
principals, bindings and credentials again, and the pinning transaction
always re-reads and re-resolves the selected edges under its locks
(CTL-R88), so a reused observation never becomes a committed allocation.

**CTL-R91.** Each reserved slot has a globally unique `allocation_id` and
one AllocationSpec. Each Worker receives its applicable model policies,
resolved RuntimeSettings, exact label/config provenance, Run-pinned
`resolvedSkills` manifest and the Stage's pinned `workerSessionMode`.
The extra Planner executor uses `isolated` and the settings of CTL-R174.
Preparation may run concurrently under CTL-R143.

**CTL-R92.** Reservation replay identity includes the Worker session mode
and the complete WorkflowRun metadata-label map. A retry of the same
`stage_execution_id` cannot reinterpret the mode: replay with another mode
conflicts rather than replacing an existing allocation, and a stale or altered
replay is rejected before Worker construction.

**CTL-R93.** Infrastructure preparation completes before the Planner
starts: the Planner starts only after every Runtime Agent reports ready and
Control Plane can return the complete `WorkerHandle` map.

**CTL-R94.** If any initialization fails, times out or returns an
incompatible Agent Card, including one incompatible with the required A2A
protocol, Control Plane drains and releases every allocation from that batch,
including Runtime Agents that became ready (FAIL-CTL-3).

**CTL-R146.** When any required allocation fails preparation, the Workflow
Scheduler receives no partial `WorkerHandle` map and no partial Planner
subagent set.

**CTL-R147.** After a failed preparation the Workflow Scheduler moves the
StageExecution through `aborting` with an interrupted StageTermination whose
code and cause-specific retryability follow SCH-R184. When the batch is cleared or
the abort deadline expires, the execution becomes terminal and Workflow policy
decides whether to create a new attempt (FAIL-CTL-3).

**CTL-R95.** Stage preparation is idempotent for `stage_execution_id`. A
retry after a lost response observes the same in-memory reservation/preparation
operation and cannot create a second Worker set. Loss of the Control Plane
process instead uses the interruption and cleanup recovery path of
CTL-R64 (FAIL-CTL-3).

### AllocationSpec

**CTL-R96.** AllocationSpec carries the complete resolved AgentTemplate and
applicable exact model policies as specified in
[TPL-R62](../configuration/agent-templates.md); the Runtime's digest checks are
in [TPL-R63](../configuration/agent-templates.md).

**CTL-R97.** Control Plane includes a resolved `RuntimeSettings`
snapshot in every AllocationSpec and sends it as one immutable snapshot over
mTLS; it never sends a RuntimeConfig document. `RuntimeSettings` contains
resolved connection and execution settings, not Worker semantics; its content,
precedence, pinning, adapter isolation and credential rules are specified in
[runtime-config](../configuration/runtime-config.md).

**CTL-R98.** `lease_expires_at` is copied from Control Plane's
confirmed allocation lease; the Runtime Agent does not derive a later value
from its local heartbeat settings.

**CTL-R99.** Private wire timestamps are normalized to UTC
microsecond precision, which Go, Python and PostgreSQL preserve exactly.

**CTL-R100.** Agent Skill packages are allocation data pinned by the
WorkflowRun, not Runtime environment capabilities or A2A Agent Card operations;
the Runtime never resolves an owner UserScope current skill binding
([skills](../tools/skills.md)).

**CTL-R101.** Each Worker AllocationSpec carries the Stage's explicit
immutable Worker session mode ([worker](worker.md)). The separate
`planner@1` allocation always carries `isolated` (CTL-R174).

**CTL-R102.** Every allocation receives a globally unique
`allocation_id` that is never reused. Scheduler-owned retry, configured
escalation and replacement create new StageExecutions and new allocation IDs.
This ID is the sole lifecycle, routing and report-correlation key; there is no
separate allocation generation.

**CTL-R103.** Repeated control commands for an active `allocation_id`
are idempotent, while commands and A2A requests for a released or unknown ID
are rejected. Stale, draining or released allocation identities cannot address
the current or a replacement Worker instance.

**CTL-R104.** Allocation identity is not A2A Task identity: one allocation
may serve a sequence of Tasks. Allocation, A2A Task/context, Contractor
invocation and ADK session IDs are distinct, and only the Runtime may create or
observe the ADK session identity.

### WorkerHandle and Agent Card

**CTL-R105.** One declared Stage Agent name maps to one allocation and
one handle (LIM-CTL-7), and one Stage binding produces one allocation and one
in-process Worker instance in one Runtime Agent.

**CTL-R106.** A ready `WorkerHandle` contains only the fields
listed in the model, and reports the exact template ref, runtime ref and
allocation identity returned by the prepared Runtime Agent.

**CTL-R107.** The ready handle echoes the exact `lease_expires_at`
supplied in `AllocationSpec`; it does not renew or reinterpret that
authoritative Control Plane lease. That timestamp proves that preparation
happened inside the then-current confirmed lease; it is not a frozen lifetime
deadline for later Planner calls.

**CTL-R108.** Successful sequenced heartbeat acknowledgements renew
the live Control Plane and Runtime watchdogs without mutating the immutable
`WorkerHandle`. Every A2A call keeps the Stage deadline, while authoritative
lease loss independently cancels the Scheduler invocation and the Runtime Agent
self-fences its Worker.

**CTL-R109.** A `WorkerHandle` contains no host path,
tool-sandbox handle or in-process Worker object, and no LLM Gateway token or
other RuntimeSettings secret.

**CTL-R110.** The Runtime before returning a handle and the Server
before accepting it scan the Agent Card for those secrets. A card value matches
a secret of any length exactly, and one of at least 16 UTF-8 bytes (LIM-CTL-5)
anywhere, except the exact protocol- or Server-fixed value at a trusted path
(such as the template description or the `stage` skill tag), so that a short
credential may coincide with fixed vocabulary. Every object key is scanned,
whatever its path, for secrets of at least 16 UTF-8 bytes.

**CTL-R111.** Both implementations share the trusted path table, the
Runtime's card shape and the leak cases in
[`agent-card-secret-scan-cases.json`](../../../api/testdata/v1alpha1/agent-card-secret-scan-cases.json).

### Capacity and execution scope

**CTL-R112.** One Runtime Agent process supplies the capacity configured at
startup with `--allocation-slots`: an integer from 1 through 8, default 4
(LIM-CTL-4). Each allocation has one in-process executor and its own
lifecycle lock. Different Runtime processes may declare different capacities.
Capacity is part of immutable registration identity; changing it requires a
restart with a fresh `instance_id`, including a restart at lower capacity under
the same certificate principal. Every unreleased predecessor of that principal on the same endpoint blocks
placement, including across successive restarts.

**CTL-R142.** A preparing, active, draining or fenced allocation consumes its
slot until confirmed cleanup and the existing two-phase release complete.
Long preparation, shutdown or state serialization for one allocation cannot
hold the process admission lock or block another allocation's A2A dispatch.
An unconfirmed producer stop retains the process-fatal fence: all allocations
in that process lose authority together. Released ownership is removed;
transient replay and reconciliation state is bounded by live capacity.

**CTL-R143.** A Planner Stage needs one compatible slot per named Worker
and, for Streamline or Router, one additional slot for the Planner (CTL-R174).
Several slots may belong to one Runtime process. Direct Server operations
bypass placement ([SCH-R183](scheduler.md)).
The complete Stage assignment is reserved atomically; candidate snapshots
confer no capacity, and the Registry rechecks free slots under its existing
mutex. Model Stage holds apply to compatible process capacity, including busy
slots which could become available; no partial matching reserves or holds slots.

Preparation dispatch uses at most LIM-CTL-33 concurrent calls per reserved
Stage batch under its one prepare deadline; existing process admission still
applies. The coordinator joins the complete batch before marking it active or
starting the Planner. On failure it stops queued admission, cancels and joins
started calls, then fences and cleans every reservation under the independent
cleanup deadline. Late successful replies cannot promote an allocation during
cleanup. Internal sibling cancellation preserves the original preparation
failure classification and is never reported as caller cancellation. No additional
retry or reservation mechanism is introduced.

How slots relate to Scheduler lanes is specified in [scheduler](scheduler.md).

**CTL-R113.** One allocation lasts for the complete Planner
invocation and its finalization. The Planner may send multiple sequential A2A
Tasks to its Worker while the allocation is active; a Worker executes at most
one Task at a time (LIM-CTL-6), while separate Stage allocations may execute
concurrently.

**CTL-R114.** A draining allocation rejects new A2A work and
remains reserved until its StageExecution is terminal, except under
CTL-R123. A fenced slot rejects all work and remains unavailable
until authoritative reconciliation and release acknowledgement complete.

**CTL-R115.** The Planner cannot expand or replace the prepared set
during the invocation. Changing the set requires a new StageExecution decision
by the Workflow Scheduler under the Workflow policy.

### Finalization and abort

**CTL-R116.** Preparation, finalization, abort and acknowledged
release are always a private control protocol rather than A2A skills.

**CTL-R140.** Transport DTOs are defined by the versioned schemas under
`api/v1alpha1`.

**CTL-R141.** Finalization and abort enter through the Runtime Agent's
existing private control endpoint and do not wait for A2A cancellation to reach
a terminal Task state.

What the Runtime does inside finalization and abort is specified in
[runtime-agent](runtime-agent.md), the StageExecution lifecycle in
[scheduler](scheduler.md) and the report contracts in
[observability](../platform/observability.md).

**CTL-R117.** Finalization follows this flow:

```text
Workflow Scheduler
  -> Control Plane: finalize(finalization_id, allocations, deadline)
  -> Runtime Agent: mark allocation draining and reject new A2A Tasks
  -> same process: destroy Worker, close Toolsets, flush adapters and build one ExecutionReport
  -> Runtime Agent: return ExecutionReport plus RuntimeReport
  -> Workflow Scheduler: accept terminal StageResult
  -> Control Plane: release route, sandbox, lease and slot
```

**CTL-R118.** The finalize command is idempotent for
`finalization_id` (FAIL-CTL-5). When the Runtime Agent cannot guarantee by the
supplied deadline that its Worker stopped, it exits its own process rather than
reusing the slot ([runtime-agent](runtime-agent.md)); Control Plane then
records an incomplete report from the facts it can observe, and the Scheduler
accepts the already durable candidate.

**CTL-R119.** Abort uses a separate idempotent private control command,
`abort(abort_id, allocations, deadline)`, issued after the Workflow Scheduler
has recorded `aborting`, the StageTermination, the `abort_id` and the deadline;
the full abort flow is specified in [scheduler](scheduler.md). The command
performs no semantic work and does not depend on A2A `CancelTask` delivery. It
is idempotent for `abort_id`, and retries return the cached report when
available (FAIL-CTL-6).

**CTL-R120.** For a multi-Agent Stage, Control Plane establishes the write
fence and the authoritative terminal phase for every allocation before
performing any outbound Runtime call, then fans finalize or abort out
concurrently. Every allocation receives an independent request timeout bounded
by the same durable Stage deadline, so one unreachable Runtime cannot consume
another Runtime's opportunity to stop. One failure does not cancel sibling
calls, and reports and errors are folded back in deterministic logical-Agent
order.

**CTL-R121.** Control Plane drains aborting allocations through the
authoritative private control protocol. At the abort deadline, any allocation
that has not confirmed shutdown is marked lost and fenced and its reports are
recorded as incomplete (FAIL-CTL-6); the Scheduler then commits the terminal
state named by the StageTermination ([scheduler](scheduler.md)).

### Release

**CTL-R122.** Normally the allocation remains reserved through
`draining`/stopped state until the StageExecution becomes terminal, then
two-phase release begins; the Workflow Scheduler releases allocations only
after recording the terminal Stage outcome.

**CTL-R123.** The one exception is Queue Pause deferring an atomic
next/retry/escalation admission ([scheduler](scheduler.md)): drain and release
may then finish while the StageExecution retains its durable `finalizing`
candidate or `aborting` termination, immutable operation ID and deadline. This
does not authorize another Planner invocation or early result or output
acceptance.

**CTL-R124.** The private Runtime release request idempotently
confirms Toolset teardown and removes the SandboxProfile workspace and secrets,
but leaves the old allocation identity `fenced`. After its successful response,
Control Plane removes the allocation's route, grant and lease. A subsequent
heartbeat `release` action lets Runtime discard that ID and its report.
Control Plane offers the slot again only after a heartbeat omits that ID
and echoes the release acknowledgement or a later issued acknowledgement
(CTL-R172, LIFE-CTL-2). Other allocations may still be active.

**CTL-R125.** A lost private release response leaves both sides
retry-safe, while a cleanup failure keeps that allocation slot fenced without
rewriting the terminal Stage outcome. Healthy neighboring slots remain eligible
unless the process itself is fenced; a failed release retains the allocation
grant (FAIL-CTL-7).

**CTL-R126.** The outbound Runtime release calls of one batch are
concurrent and use independent bounded request contexts. Registry authority is
removed only for a member whose private Runtime cleanup was acknowledged;
failed members remain fenced and independently retryable (FAIL-CTL-7). The same fence-first
fan-out rule applies to cleanup after partial batch preparation. The deadlines
of release batches and failed-prepare cleanup, and the recovery of incomplete
terminal releases, are specified in [scheduler](scheduler.md).

### Protocol ownership and live Worker state

**CTL-R127.** The private control protocol owns registration,
heartbeat, reservation, AllocationSpec and RuntimeSettings delivery, readiness,
lease, idempotent Worker finalization and abort, execution/runtime report
transport, release and cleanup.

**CTL-R128.** While a Worker is live, the private control protocol
also owns the read-only allocation-correlated
`RuntimeLifecycle.ReadState` RPC. That operation
returns only bounded Contractor-owned State to Control Plane; it is neither an
A2A operation nor a public or generic state API. Its schema and lifecycle are
specified in [worker](worker.md).

**CTL-R129.** The Runtime exposes live Worker State only through
that read-only endpoint; no private request can write an arbitrary ADK State
key or replace pinned allocation configuration.

**CTL-R130.** The Go Control Plane provides a bounded Runtime client
operation behind a narrow framework-neutral `WorkerStateReader`; Planner
packages do not construct HTTP requests or receive physical Runtime endpoint
data.

**CTL-R131.** Allocation proxy settings never intercept registration,
heartbeat, control, A2A or Artifact API traffic.

### Allocation resource diagnostics

**CTL-R132.** Private registration may carry the optional
`supportedPerformanceMetricsVersions: [1]`; omission or an empty list means
unsupported. A Runtime advertises version 1 only when it contains the Runtime
collector.

**CTL-R133.** When collection is enabled and the chosen Runtime supports
version 1, Control Plane adds this optional top-level field to its
Server-generated `AllocationSpec`:
`"performanceMetrics": {"version": 1, "intervalSeconds": 15}`
([LIM-CTL-8](../platform/limits.md)). The
interval is the allocation sampling cadence of the collection schedule in
[OPS-R86](../operations/operations.md). Omission disables sampling.

**CTL-R134.** Control Plane persists its decision (`requested`,
`disabled` or `unsupported`) alongside the allocation, so that final-report
attribution and restart recovery do not infer it from current process flags;
duplicate prepare uses the same decision. The decision is operational
metadata, not model-visible context or secret-bearing adapter configuration.

**CTL-R135.** Collection policy pinned on a previously prepared allocation
survives a Server restart as specified in
[OPS-R83](../operations/operations.md).

**CTL-R136.** The Server trusts allocation identity and policy from its
own envelope and validates the optional resource block of a final report
separately. A malformed or unrequested resource block cannot poison an
otherwise valid report: the Server omits the block, retains a safe diagnostic
and continues normal finalization (FAIL-CTL-10). Resource data remains within
the existing 1 MiB final-report limit
([LIM-OBS-7](../platform/limits.md),
[OBS-R40](../platform/observability.md)), and no raw samples are returned.

**CTL-R137.** Duplicate finalization or abort returns the same cached
report, and persistence never double-counts it.

**CTL-R138.** A registration that omits
`supportedPerformanceMetricsVersions` is valid, and the Server sends no
`performanceMetrics` request for its allocations. A prepare payload without
`performanceMetrics` runs with collection off. A Server build that does not
define the registration field rejects it as unknown (CTL-R7), so Servers are
upgraded before Runtimes that advertise it and a rollback is coordinated. There
is no transparent bidirectional compatibility and no fallback that hides a
protocol error.

**CTL-R154.** A model-backed allocation carries its pinned main ModelPolicy.
A `tool@1` allocation carries no model policy. When independently selected,
the Worker AllocationSpec includes the complete `summarizerModelPolicy`. It
requires a summary-enabled model Worker and a compatible one-shot policy.
Runtime verifies its digest and uses it only in a private copy of the Worker
build context; it must not mutate the digest-bearing AgentTemplate. Neither
Runtime nor Control Plane consults current Project or server defaults. Effective
summary policy participates in credential authorization and Gateway recovery
route tracking, alongside the main policy. For `compact@1` the sibling
`compactorModelPolicy` field carries the pinned model selection separately
from the behavior and instructions in `contextManagement` (WFL-R94,
WRK-R184). Resolution follows the same rule: the selected credential must authorize
its model, and its Gateway route is tracked for recovery. It is mutually
exclusive with `summarizerModelPolicy`.

**CTL-R174.** A Streamline or Router Stage reserves one additional built-in
`planner-executor@1` AgentTemplate using `planner@1`. It consumes one ordinary
allocation slot and shares the existing batch admission, preparation, process
lease, finalization and release protocol. It is excluded from the Stage's
logical Worker set and immutable Workflow snapshot. All allocations must fit
before admission; Planner and Worker may be placed on different processes.
Planner uses the Stage's pinned Planner Gateway, credential and policy, without
Worker RuntimeConfig patches or Agent-label layers. Default/Run-label Planner
telemetry remains Server-owned. Planner allocations forbid Worker tools,
Skills, workspace, engagement, proxy and adapter material.

## Interfaces

For a Planner Stage, Scheduler uses two Go interfaces in
[`internal/scheduler/types.go`](../../../internal/scheduler/types.go).
`Allocator` reserves all required slots and tracks grants, fences and loss.
`WorkerController` prepares and settles batches under the deadlines of
[SCH-R63 to SCH-R65](scheduler.md). Server operations bypass both interfaces (SOP-R3).

1. `ReserveAllContext` matches Worker requirements and, for Streamline or
   Router, the built-in Planner executor to compatible slots (CTL-R174).
   A process may host several members of the same batch.
2. `PrepareAll` constructs one executor per reservation and returns its
   handle. Scheduler separates the optional `RuntimeExecutor` from the
   logical `Workers` in the [Planner invocation](../../../internal/planner/types.go).
3. The Planner coordinates the fixed Worker set. Its Server adapter addresses
   each prepared executor through the process endpoint and allocation tenant.
4. Scheduler durably enters `finalizing` with the candidate or `aborting`
   with a StageTermination. `FinalizeAll` or `AbortAll` gathers reports
   under the stored deadline.
5. After terminalization, `ReleaseAll` initiates per-allocation cleanup.
   The heartbeat exchange confirms reuse of each slot (CTL-R124 to CTL-R126).
   The Queue Pause exception is specified in CTL-R123.

The native services are defined in
[`runtime.proto`](../../../api/v1alpha1/runtime.proto) (CTL-R175).
Private wire schemas under [`api/v1alpha1`](../../../api/v1alpha1/) include
[`agent-registration.schema.json`](../../../api/v1alpha1/agent-registration.schema.json),
[`agent-registration-response.schema.json`](../../../api/v1alpha1/agent-registration-response.schema.json),
[`agent-heartbeat.schema.json`](../../../api/v1alpha1/agent-heartbeat.schema.json),
[`allocation.schema.json`](../../../api/v1alpha1/allocation.schema.json),
[`runtime-report.schema.json`](../../../api/v1alpha1/runtime-report.schema.json),
[`agent-state.schema.json`](../../../api/v1alpha1/agent-state.schema.json) and
[`performance.schema.json`](../../../api/v1alpha1/performance.schema.json);
fixtures live under
[`api/testdata/v1alpha1`](../../../api/testdata/v1alpha1/) (CTL-R8).

The private live-state route is
`RuntimeLifecycle.ReadState` (CTL-R128).

## Limits, failures and errors

- [LIM-CTL-1](../platform/limits.md): heartbeat interval 10 seconds
  (CTL-R39).
- [LIM-CTL-2](../platform/limits.md): confirmed control lease 60 seconds
  (CTL-R39, CTL-R48).
- [LIM-CTL-3](../platform/limits.md): at most 64 RuntimeAdapter refs per
  registration (CTL-R33).
- [LIM-CTL-4](../platform/limits.md): 1..8 allocation slots per Runtime Agent
  process (CTL-R112).
- [LIM-CTL-5](../platform/limits.md): 16 UTF-8 bytes, the minimum secret
  length matched anywhere inside an Agent Card value and scanned for in every
  object key (CTL-R110).
- [LIM-CTL-6](../platform/limits.md): one A2A Task at a time per Worker
  (CTL-R113).
- [LIM-CTL-7](../platform/limits.md): one allocation and one handle per
  declared Stage Agent name (CTL-R105).
- [LIM-CTL-8](../platform/limits.md): 15-second allocation resource sampling
  interval requested in `AllocationSpec` (CTL-R133).
- [LIM-CTL-9](../platform/limits.md): Runtime capability and identity bounds
  of one registration (CTL-R148).
- [LIM-CTL-10](../platform/limits.md): a hold window of five Scheduler poll
  intervals, 5 seconds by default (CTL-R155).
- [LIM-CTL-13](../platform/limits.md) to
  [LIM-CTL-17](../platform/limits.md): idle, lifetime and count bounds of
  reusable private connections (CTL-R165).
- [FAIL-CTL-1](../platform/failure-model.md): Runtime Agent registration and
  re-registration (CTL-R12, CTL-R34,
  CTL-R50).
- [FAIL-CTL-2](../platform/failure-model.md): the heartbeat round trip
  (CTL-R44).
- [FAIL-CTL-3](../platform/failure-model.md): Stage preparation
  (CTL-R84, CTL-R94, CTL-R95, CTL-R147, CTL-R155).
- [FAIL-CTL-4](../platform/failure-model.md): the allocation-pinning
  transaction (CTL-R90, CTL-R162).
- [FAIL-CTL-5](../platform/failure-model.md): Worker finalization
  (CTL-R118, CTL-R54).
- [FAIL-CTL-6](../platform/failure-model.md): Worker abort
  (CTL-R119, CTL-R121, CTL-R54).
- [FAIL-CTL-7](../platform/failure-model.md): allocation release
  (CTL-R125, CTL-R126, CTL-R48).
- [FAIL-CTL-8](../platform/failure-model.md): control lease expiry and observed
  allocation loss (CTL-R47, CTL-R56, CTL-R61).
- [FAIL-CTL-9](../platform/failure-model.md): Server restart and Registry loss
  (CTL-R64).
- [FAIL-CTL-10](../platform/failure-model.md): validation of the resource block
  of a final report (CTL-R136).
- [FAIL-CTL-11](../platform/failure-model.md): a private request on a reusable
  connection (CTL-R166).
- [LIFE-CTL-1](../platform/lifecycle.md) Runtime Agent Registry entry,
  [LIFE-CTL-2](../platform/lifecycle.md) authoritative allocation,
  [LIFE-CTL-3](../platform/lifecycle.md) durable allocation record,
  [LIFE-CTL-4](../platform/lifecycle.md) Runtime Agent principal,
  [LIFE-CTL-5](../platform/lifecycle.md) reusable private connections.
- This document defines no error codes. Insufficient compatible capacity is a
  temporary placement result, and the code of a preparation StageTermination
  identifies the infrastructure error ([scheduler](scheduler.md)).

## Security

The deployment CA, mutual TLS on the private control protocol, the reserved
Control Plane URI SAN prefix and the Runtime Agent's checks on its Control
Plane peer are specified in [security](../platform/security.md), including the
equal trust of all Runtime Agents and the node trust boundary.

Within that boundary this document adds: the certificate-derived principal and
its binding of every request, report and RuntimeSettings to the issuing process
(CTL-R17, CTL-R18, CTL-R22, CTL-R24, CTL-R144);
SPKI verification of registered endpoints (CTL-R19,
CTL-R20), repeated on every new reusable connection, which is never shared
across principals and is re-verified within a bounded lifetime (CTL-R163,
CTL-R165); no executable input from Workflow, template, Planner or API
(CTL-R5); no secrets in a `WorkerHandle` and the Agent Card secret scan
(CTL-R109, CTL-R110); proxy settings that never carry
control traffic (CTL-R131). The principal and capabilities never grant a
different authorization role (CTL-R23, CTL-R38, CTL-R145).

## Observability

- `software_version` is observation metadata (CTL-R14); registration
  `last_seen` serves observation and routing diagnostics (CTL-R42);
  probe failures stay startup diagnostics (CTL-R31); an adapter
  mismatch is visible in Operations (CTL-R29).
- [Operations](../operations/operations.md) defines the full registry snapshot,
  its generation and revision, and the continuation cursors for the two live
  lists. It also defines `lastAcceptedHeartbeat`, `confirmedLeaseUntil` and the
  separate observed and authoritative allocation fields. Retired registry
  entries leave the current-state view (CTL-R66).

**CTL-R167.** Private HTTP observation publication requires the allocation's
explicit pinned collection policy and ordinary allocation write gate. Identity,
Project, Run and deployment derive from the allocation. Fencing joins an
admitted publication and rejects later ones. Because finalization fences writes
before calling Runtime finalize, the best-effort checkpoint runs at Worker
invocation completion. Missing collector data or a final Runtime report adds no
sitemap-specific Run state. [SMT-R13](../artifacts/project-sitemap.md) and
[SMT-R18](../artifacts/project-sitemap.md) through [SMT-R21](../artifacts/project-sitemap.md)
own the domain policy, private ingress and lifecycle.

## Invariants

1. Physical placement belongs to Control Plane, not the Workflow Scheduler or
   Planner (CTL-R3).
2. One declared Stage Agent name maps to one allocation and handle
   (CTL-R105).
3. Each Runtime has 1..8 independent allocation slots. Preparing and cleanup
   consume capacity, and reuse waits for authoritative release confirmation
   (CTL-R112, CTL-R142).
4. Runtime Agent owns transport and allocation checks. Each prepared
   executor owns the A2A Tasks addressed to its allocation
   ([runtime-agent](runtime-agent.md)).
5. Allocation identity is not A2A Task identity; one allocation may serve a
   sequence of Tasks (CTL-R104).
6. Planner completion first moves its StageExecution to durable `finalizing`;
   Scheduler-owned cancellation or interruption instead moves it to durable
   `aborting`. The two transitions are mutually exclusive
   ([scheduler](scheduler.md)).
7. Worker finalization and abort cannot perform model or tool calls or artifact
   mutations, wait indefinitely for A2A Task cancellation, or exceed their
   durable control deadline ([runtime-agent](runtime-agent.md),
   CTL-R116, CTL-R141, CTL-R119).
8. The Workflow Scheduler releases allocations only after recording the
   terminal Stage outcome (CTL-R122, with the exception of
   CTL-R123).
9. Stale, draining or released allocation identities cannot address the
   current or a replacement Worker instance (CTL-R103).
10. A Runtime Agent recognizes a Control Plane peer by the reserved URI SAN
    prefix in a certificate signed by the deployment CA
    ([security](../platform/security.md)); Control Plane applies no per-agent
    authorization policy beyond allocation ownership consistency
    (CTL-R17, CTL-R145).
11. A Runtime Agent process restart creates a new process `instance_id`, may
    retain its certificate-derived principal and durable labels, and never
    resumes or adopts the previous process instance's allocation
    (CTL-R21).
12. The confirmed control lease advances only through a new monotonic
    request/ack/echo round trip; receiving heartbeat requests alone does not
    keep an allocation live or a slot eligible for placement
    (CTL-R43).
13. Local lease expiry drains and destroys the Worker, then leaves the Runtime
    Agent fenced with the old allocation identity until explicit release is
    acknowledged; it never silently becomes idle
    ([runtime-agent](runtime-agent.md), CTL-R48).
14. An observed and authoritative allocation mismatch triggers reconciliation
    and cannot itself release, adopt or replace an allocation
    (CTL-R46).
15. Live registrations, heartbeat sequence state and slot availability are
    in-memory Control Plane state; PostgreSQL does not serve as a heartbeat
    registry (CTL-R62).
16. An `allocation_id` is globally unique and never reused; no allocation
    generation exists (CTL-R102).
17. Capacity for one Stage is reserved all-or-nothing; the Planner never
    receives a partial WorkerHandle map (CTL-R86,
    CTL-R146).
18. A Runtime Agent advertises only runtime, Toolset/tool, SandboxProfile and
    RuntimeAdapter capabilities proven before first registration; that
    normalized snapshot is immutable for its process-scoped `instance_id` and
    is never changed by heartbeat (CTL-R31,
    CTL-R34).
19. Capability-aware placement requires set containment for each binding and a
    complete injective matching for the whole Stage; extra advertised tools are
    never exposed implicitly (CTL-R73, CTL-R83,
    CTL-R74).
20. The Runtime Agent's process environment is immutable after registration;
    changing dependencies, executable resolution or enabled factories requires
    a process restart, a new `instance_id` and new startup probes
    (CTL-R35).
21. A label or configuration change affects only a future allocation; the
    Runtime Agent never interprets the label name or mutates an active
    RuntimeSettings snapshot (CTL-R28, CTL-R139).
22. Allocation proxy settings never intercept registration, heartbeat,
    control, A2A or Artifact API traffic (CTL-R131).
23. Agent Skill packages are allocation data pinned by WorkflowRun, not
    Runtime environment capabilities or A2A Agent Card operations; the Runtime
    never resolves an owner UserScope current skill binding
    (CTL-R100).
24. The Runtime exposes live Worker State only through the read-only
    allocation-correlated Control Plane endpoint; no private request can write
    an arbitrary ADK State key or replace pinned allocation configuration
    (CTL-R129).
25. Worker allocations carry the Stage session mode. The Runtime Planner
    uses `isolated`. Reservation replay with another mode conflicts
    (CTL-R101, CTL-R92).
26. Allocation, A2A Task/context, Contractor invocation and ADK session IDs are
    distinct; only the Runtime may create or observe the ADK session identity
    (CTL-R104).
27. Placement reuses a binding, credential or resolution observation only
    within one placement attempt and never in the pinning transaction
    (CTL-R162, CTL-R88).

## Examples

### Injective matching

Agent A can perform source analysis and LikeC4 validation; agent B can perform
only source analysis. A Stage needing one source-only Worker and one LikeC4
validator is placeable as source-only -> B and validator -> A
(CTL-R83).

### Operation-level tool capabilities

Examples of operation-level tool capabilities (`likec4@1` without
`validate_likec4`, and the two capability levels of `code-analysis@1`) are in
[toolsets](../tools/toolsets.md) and
[CAN-R147](../tools/code-analysis.md). The placement point this document owns:
a binding is placeable on a Runtime Agent only when the agent's advertised tool
set contains every selected tool of each exact Toolset ref (CTL-R73).

### Run-selected adapter without an Agent label

A Run pins the `debug` Runtime label, whose configuration sets
`worker.telemetry` through the `otlp-http@1` adapter, and a candidate Runtime
Agent has no Agent labels. The candidate is eligible when its frozen capabilities
include `otlp-http@1`; it does not need a `debug` Agent label. If it lacks the
adapter, Control Plane tries another candidate or reports temporary
insufficient compatible capacity. If the candidate instead carries an Agent
label whose config supplies `worker.telemetry`, that higher layer replaces the
Run's telemetry block ([runtime-config](../configuration/runtime-config.md),
CTL-R75).

## Non-goals

- A registration generation, Server epoch, rotated fleet token or
  cross-process Worker continuation protocol; the stable principal is not an
  incarnation or Worker-continuation identity.
- Dynamic re-probing, capability withdrawal and in-place re-registration.
- Capability-profile expressions for combination-specific incompatibilities.
- Multiple active Control Plane replicas, shared fleet coordination and durable
  liveness state ([persistence](../platform/persistence.md)).
- Kubernetes CRDs or controllers, autoscaling and multi-host placement
  optimization.
- Concurrent Tasks inside one Worker allocation (CTL-R113).
- Dynamic Planner expansion of the Worker pool: see [planners](planners.md).

**CTL-R169.** Ordinary prepare constructs allocation-owned controlled HTTP
without target I/O from the exact engagement projection. HTTP work begins only
through its explicit caller. Each call is clipped to its request timeout and
confirmed allocation lease. The ordinary Scheduler and Audit lifecycle own
Stage/Audit cancellation and deadlines. The allocation lock registers ownership
without surrounding target I/O. Abort, finalize, lease expiry and release cancel
and join HTTP work before clearing clients and secrets. No target request needs
a Server permit; no separate stop RPC, persisted stop proof or target deadline
column exists. A new allocation has fresh limits and private session state.

**CTL-R170.** Allocation grants may include immutable concrete Project artifact
read targets under ART-R135. Composition derives one sitemap/map target from the
pinned sitemap policy and selected list/read operations; generic grant
execution knows no sitemap namespace or tool identity. Every returned grant,
reservation and callback clones its nested targets/operation lists. Read and
cached-read admission use the existing allocation gate and fence/loss/release
lifecycle; no second lock, lease or persistent grant registry is introduced.
Project identity resolves from the durable Run at use time. Domain mutations and
snapshot creation independently retain their write authority checks.


**CTL-R171.** Before preparation or registration, Runtime fetches
`ControlPlane.Bootstrap` through the private gRPC channel with
Control Plane role verification. A verified Runtime certificate may read it
without registering a principal; the endpoint has no database side effects.
It accepts an empty typed request and returns a secret-free
`SharedConfig` (`apiVersion`, `version`, `limits`, `digest`). Version 1 carries
`limits.artifactPayloadMaxBytes` from `contracts.MaxArtifactPayloadBytes`,
`limits.publicPageMaxItems` from `pagelimit.MaxRows`, and
`limits.artifactListMaxItems` from `contracts.MaxArtifactListItems`.
Public list pages and private Artifact list pages are independent policies.
Worker policy comes from the owning `contracts` completion constants:
`workerResultMaxBytes`, `workerCompletionMaxBytes`,
`workerFailureMessageMaxBytes`, `workerResultMaxArtifacts`,
`workerObservationMaxTools`, and `workerWorkspaceMaxFilesRead`.
The `reporting` State constants supply `workerStateMaxBytes`,
`workerStateWorkspaceMaxPaths`, and `workerStateWorkspacePathsMaxBytes`.
These settings retain their independent result, envelope and workspace meanings;
Planner requests and Stage results are not aliases of these policies.
`httpRequestBodyMaxBytes`, `httpResponseBodyMaxBytes` and
`httpHeaderBlockMaxBytes` come from the normalized HTTP evidence constants in
`contracts`; Server domain validation and Runtime transport/capture share them.
Provider envelopes, private transport headers and allocation-local HTTP limits
remain independent.
`gitImportUrlMaxBytes` supplies the original Git input byte ceiling;
canonical stored provenance retains its separately derived expansion bound.
`runMetadataMaxLabels`, `runMetadataKeyMaxBytes`, `runMetadataValueMaxBytes`
and derived `auditMaxLabels` come from `runlabels`. Runtime validation and
telemetry, UI label editors/filters and the Git import client consume the
relevant received settings. Runtime placement labels remain independent.
Generation binds public/private schemas and shared boundary fixtures, and emits
sequential Git provenance or metadata CHECK migrations when their policy changes;
historical SQL is never rewritten, and decreases revalidate existing rows.
The digest is `sha256:` of canonical JSON containing only `limits` and
`version`; integers must be positive and exactly representable JSON integers.
Unknown fields, unsupported versions and digest mismatches are permanent
startup errors. The owning Server constants are the only editable numeric definitions: run
`make shared-config-generate` after changing it, and commit generated schema,
test and sequential SQL CHECK changes; `make lint` checks drift. Historical
migrations remain immutable. A decrease must first remove oversized payloads
through normal authorized lifecycle operations, or its SQL migration fails.
Allocation-specific RuntimeSettings retain their existing owner and delivery.
The authenticated public projection for browser startup is API-R113.

This boundary uses a startup snapshot instead of hand-maintained Runtime
constants or another operator config file. It is deliberately limited to
shared policy with an actual Runtime or UI consumer; Server-only policy stays local.
Reopen startup-only delivery if policy needs to change during an active Runtime
process; version/digest do not implement live reload or registration fencing.

**CTL-R172.** A Runtime has one heartbeat sequence and one confirmed process
lease for all of its allocations. Registration includes required
`allocationSlots` and `allocations`; heartbeats include required `allocations`.
Each observation names a unique resource ID and `allocated`, `draining` or
`fenced` state. Arrays contain at most the declared capacity (LIM-CTL-4).
Process `idle` requires no observations; `allocated` and `draining` require
at least one; process `fenced` may retain observations while cleanup runs.
Internal preparing reservations consume local capacity before becoming wire
observations. Unknown observations never adopt or replace Server authority.

Heartbeat replies carry required `allocationActions`, at most twice the
capacity ceiling, with unique allocation IDs and `drain` or `release` actions.
The process action is `continue` or `reregister`; `reregister` has no allocation
actions. Actions are ordered per allocation, may run concurrently across
allocations, and are joined at shutdown. A released grant keeps its capacity
barrier until the Runtime reports that exact ID absent while echoing an
issued acknowledgement carrying its release action (or a later issued ack).
An older or unissued echo cannot clear the barrier. A process-wide lease loss
fences every grant and produces one ordinary loss edge per allocation; a
mismatch of one allocation leaves neighbors' grants intact.

**CTL-R173.** Operations replaces singular allocation fields with
`allocationSlots`, `availableSlots`, `busySlots`, `reservedSlots`,
`drainingSlots`, `fencedSlots`, `observedAllocations`,
`authoritativeAllocationIds` and `pendingReleaseAllocationIds`. The five
slot counts partition declared capacity. `state` is an aggregate process
projection, not a statement that every slot has that state. Principal
availability is `available` while compatible free slots remain even if other
allocations run. Until the first confirmed heartbeat round trip, slots are fenced
for placement even when the process observes idle. A live incarnation takes
precedence over a retiring one on the principal card. Runtime process metrics keep their `runtime_process` scope;
overlapping allocation intervals cannot be summed as independent process use.


### Native control and lifecycle binding

**CTL-R175.** Bootstrap, Registration, Heartbeat and allocation Prepare,
Finalize, Abort, Release and ReadState
use named unary protobuf RPCs; A2A uses its official gRPC service. Their former
HTTP/JSON-RPC routes are absent and are not transport fallbacks. Registered
control/A2A addresses remain HTTPS origins; the A2A Agent Card advertises a
`host:port` gRPC authority and allocation `tenant`. Origins use the bounded
Runtime endpoint grammar, require HTTPS and have no path except an optional
root slash; queries, fragments and user information are rejected before
registration or connection. Allocation domain services use CTL-R176; Artifact payload and finding proposal submission use CTL-R177. Public HTTP, Gateway and target HTTP are not
part of this private transport boundary.

Protobuf envelopes carry typed identity, authority, lifecycle and presence.
AgentTemplate, ModelPolicy, RuntimeSettings, config provenance, Agent Card and
Worker/Runtime report and AgentStateSnapshot subdocuments retain their named JSON document types and
existing validators. This preserves canonical config digests, exact numeric
report content and isolated telemetry salvage (CTL-R136, OBS-R36); it does not
permit an arbitrary method/path/JSON envelope. Secret Prepare bytes are cleared
after the call; their diagnostic representation remains redacted.

A control/lifecycle message and its domain projection are bounded by
LIM-CTL-20. A protobuf projection is validated through the common private domain validator
without reparsing its generated JSON for duplicate keys. The protobuf decoder
has already rejected unknown wire fields and strictly decoded embedded JSON
Documents; raw JSON still uses the duplicate-key scanner. Exact field/version
checks and strict JSON-mode typed validation remain shared, including timestamp
semantics. Registration, allocation leases, lifecycle and Stage deadlines,
engagement authorization and final reports require a nonzero instant.
The wire spelling uses years 0001–9999, a calendar date, uppercase `T`,
`HH:MM:SS`, optionally a dot and 1–9 fractional digits, and `Z` or
`±HH:MM` (00–23 hours, 00–59 minutes). Check the spelling before conversion
so numeric epoch strings and implicit seconds cannot pass. An offset does
not make the zero instant valid. Runtime stores microseconds. The separate
UTC requirement for Artifact payload metadata still applies.
Projection encoding and validation run in joined threads.
Runtime checks both control request sizes before connecting. The transport
returns validated Bootstrap, Register and Heartbeat models directly to the
client after checking any heartbeat acknowledgement against its request.
Domain projections count compact UTF-8 JSON bytes without ASCII,
HTML or JavaScript-only escaping; this accounting is not a canonical digest
encoding and does not alter document identities. The independent protobuf byte
ceiling still applies to the complete message (except the State response
envelope, LIM-CTL-27). A2A envelopes are bounded by LIM-CTL-21 and metadata by
LIM-CTL-22. Python grpcio sets both its soft
metadata threshold and absolute hard limit to that ceiling; probabilistic
soft rejection alone does not enforce it. Both receivers
bound aggregate admission with LIM-CTL-23 before application decoding. Server
PlannerOperation calls have a separate sublimit inside that ceiling: callbacks
may wait for a Worker that needs Artifact or Allocation RPCs to finish. Reserving
Worker progress positions prevents those callbacks from consuming their own
dependencies; surplus receives the existing typed retryable capacity error.
The independent ControlPlane reserve remains available. ControlPlane message
reads and writes also have independent Server-owned LIM-CTL-32 stream deadlines,
including when the caller omits a deadline. The read deadline is cleared before
domain execution, and the response receives a fresh write budget; socket I/O
budgets do not become database or registration timeouts. Caller
deadlines include admission, connection, TLS and response; domain finalization,
lease and Stage deadlines remain separate. Invalid input is `InvalidArgument`,
missing TLS identity `Unauthenticated`, state conflicts `FailedPrecondition`,
retryable storage transaction conflicts `Aborted`, exhausted admission
`ResourceExhausted`, unavailable infrastructure `Unavailable`, cancellation
`Cancelled` and timeout `DeadlineExceeded`. Existing error codes and explicit
retryability are carried in details; malformed details fail closed. No error
status proves that a mutation did not commit: existing lifecycle identities
and receipts remain authoritative.

ReadState carries a required allocation ID and optional positive `uint64`
`ifRevision`; its result carries a required positive revision and exactly one
snapshot or not-modified marker. The revision must equal the snapshot's
validated State revision; not-modified must equal the requested revision.
The existing Planner cache derives its ETag locally from that revision. The
State document keeps LIM-WRK-17 independently of the protobuf envelope.
Heartbeat sequences, acknowledgements and echoed acknowledgements remain exact
`uint64` values; channel connectivity and HTTP/2 PING never renew their lease.
Malformed control replies (including an OK status with an undecodable
protobuf payload and oversized untyped receive failures) are permanent.
After admission, an undecodable lifecycle or State request returns typed
`InvalidArgument` / `invalid_request` before domain dispatch. Server and Runtime admission exhaustion carries typed
`control_rpc_capacity` with `retryable=true`; an untyped `ResourceExhausted`
is a permanent `invalid_response`, since it can be a local receive-limit
failure. Runtime pre-decode admission owns each SDK RPC task through completion
and rejects surplus before deserialization, replacing the SDK's untyped capacity
rejection. Existing caller backoff and deadline bounds apply.


**CTL-R176.** Runtime allocation-domain calls use the named `Allocation`
protobuf service: PlannerOperation, GatewayRecovery, SubmitAuditEvidence,
SubmitAuditJudgments, MutateSitemap, SnapshotSitemap, CollectSitemap,
ReadReviewSummary, ReadAssistantView, ListFindings, ReadFinding, SelectFindings, ListArtifacts,
ReadArtifactMetadata and CheckArtifactAccess. Their former HTTP routes are
absent. The actual verified TLS Runtime principal, exactly one bounded Runtime
instance metadata value and one allocation metadata value are checked before
protobuf decoding; every operation then rechecks its existing grant/fence at
its domain authority boundary. A request cannot choose a Run or Project ID.
Missing and foreign grants share `allocation_not_found` / `NotFound`; Planner
and recovery preserve their existing `allocation_unavailable` /
`FailedPrecondition` classification. Neither distinguishes another process's
grant from a nonexistent one. Denied rights within an owned grant retain
`PermissionDenied` and the owning domain code.

ReadReviewSummary accepts an empty request. Its typed response carries
only [selected aggregate counts](../tools/toolsets.md#tls-r52), a scope
category and a UTC snapshot time. Unknown fields are invalid.

ReadAssistantView accepts one selected [business tool](../tools/toolsets.md#tls-r53)
and its typed period or directory filters, including the record page and
snapshot token for continuations. Reject unknown fields and invalid
combinations. The live allocation determines owner, Project and read authority.
Return one typed UTC snapshot with scope, note, partial flag, metrics, column
names and matching rows. Apply LIM-CTL-29 and the same allocation checks as
ReadReviewSummary. Neither operation grants new mutation authority.

Planner arguments/results and stored finding claim documents retain their named
JSON document types and existing validators. Lists, identities, pagination,
preconditions, Audit materials and generation values are typed protobuf fields.
Nullable finding assessment fields distinguish explicit null from omission.
Judgment response alternatives are an accepted receipt or typed current
generations after a stale base; the latter never authorizes an implicit retry.

The existing Planner sequence, Audit submission identities, sitemap mutation
keys, finding selection key and Artifact revision preconditions remain the
only reconciliation mechanisms. The binding adds no receipt or execution
engine. Native retries/hedging are disabled. Process control has its own
channel and four reserved positions within the shared 32-call Server admission.
Long domain operations cannot consume those positions. Allocation-domain admission, TLS establishment,
encoding, request and response all consume the caller's original deadline.
Closing the owner cancels and joins calls, retires channels and joins TLS
forwarders before deleting their private socket directories.

LIM-CTL-28/29 bound the allocation channel owner and message envelopes.
The Runtime reserves Worker progress under CTL-R165 independently of Server
admission. Four pending callbacks can otherwise block all their dependent
Workers. Sharing the existing pool avoids extra connections at the cost of
queuing a fourth Planner even on a Planner-only process. Revisit the sublimit
if callbacks cease waiting for Workers or measured concurrency requires it.
Audit submission still acquires one of the four Artifact transfer permits
before decoding its up-to-8-MiB document, and releases it before sending the
small receipt. Socket read/write and storage budgets remain separate. Typed
ErrorDetail retains stable code, explicit retryability and request ID.
`storage_transaction_conflict` is retryable `Aborted`; transfer capacity is
retryable `ResourceExhausted`. Domain validation formerly represented by HTTP
422 remains permanent `InvalidArgument`, retaining its domain code. Wrapped
cancellation and deadline causes retain `Cancelled` / `cancelled` and
`DeadlineExceeded` / `deadline_exceeded` respectively; no raw cause is sent. An existing Artifact
history retry delay is carried in standard RetryInfo, bounded to 300 seconds
by the receiver. Malformed status details are permanent protocol failures. For an unconfirmed
mutation receipt, the existing domain owner may still reconcile the same
frozen mutation identity within its original attempt/deadline bound; it never
issues a new semantic mutation or repeats target traffic to repair a receipt.
An untyped stream-loss status (`Internal`, `Unknown`, `DataLoss` or remote
`Cancelled`) proves no domain rejection or non-commit. The allocation transport
reports that ambiguity to the existing receipt/sequence owner. A unary OK reply with an undecodable protobuf
payload is a permanent `invalid_response`. This does not prove a mutation
did not commit. Valid typed errors preserve their explicit retryability; the transport never replays a call.

Boundary decision (2026-11-27): preserve domain ownership and receipts while
replacing adaptation only. A generic HTTP-over-gRPC tunnel and internal A2A
removal were rejected. Reopen the named document choices only when their domain
schemas cease to be dynamic; changing transport alone is insufficient reason.


**CTL-R177.** Allocation bulk traffic uses the named `Artifact.Read`,
`Artifact.ReadPrefixBatch`, `Artifact.Write` and `Artifact.SubmitFinding` gRPC methods. All use the
same actual TLS principal, process and allocation metadata checks as CTL-R176,
before protobuf decoding. They share the existing four Artifact transfer
permits, acquired before buffering a request or reading a stored payload, and
the Server non-control admission bound. The private payload HTTP routes are
absent. Public Artifact HTTP and operational health probes retain their own
bindings.

LIM-CTL-30 bounds chunks, headers and frames. A read sends exactly one typed
metadata header, then chunks containing exactly `min(256 KiB, remaining)`
bytes, and ends at its declared size. A prefix batch starts with one
`batch_count` frame (including for zero) followed by exactly that many
such reads and clean EOF. The count cannot exceed the requested limit.
Runtime validates payload metadata once in the transport for each read,
batch item or write receipt. The client matches it to the request and actual
payload, checks batch order and records a matching write receipt without
another suspension. List and metadata RPCs use the validated protobuf
projection path in CTL-R175.
A single transfer deadline uses the aggregate payload size. A write starts with exactly one typed
header, then the same chunk sequence, and must reach clean EOF before payload
preparation or publication. A zero-byte payload has one header and no chunks.
Missing/repeated headers, unknown fields, empty/short/extra chunks, invalid
ordering and premature clean EOF are permanent `InvalidArgument` /
`invalid_request`; interruption or cancellation never exposes a partial revision.
The write header has a versionless ArtifactRef, media type, declared size and
exactly one precondition: `create_only=true` or a nonblank expected revision.
The response carries the exact committed ref, media type, size and canonical
UTC binding/revision timestamps. Public entity-tag syntax is not used here.

Finding submission has a typed header with invocation/submission identity,
optional item/incidental selection, exact evidence refs and declared lengths
of its named JSON proposal, optional derived anchors and optional captured HTTP
exchange. Chunks identify their document and arrive in that order; a document
is present exactly when its declared length is present. Capture invocation
identity is present exactly with its capture. The complete logical JSON
submission (compact typed header projection plus document bytes and member
separators) remains at most 64 MiB, and the proposal remains at most 8 MiB.
The decoder rejects JSON duplicate/unknown members and NUL escapes through the
existing domain decoders. One aggregate buffer owns document slices; no list
of protobuf frames or second complete transport copy is retained. Existing
finding receipt lookup precedes the new-write fence and optional source reads;
only the existing intake owner publishes findings/evidence.

Runtime bulk calls use a separate process-owned four-channel owner with at
most 32 calls including waiters (LIM-CTL-31). No bulk call queues on a control
or allocation-domain channel. Admission, encoding, TLS, all chunks and final
receipt consume one original caller deadline; no per-chunk renewal or automatic
transport replay exists. Writes use awaited SDK writes and reads consume one
frame at a time, applying backpressure. Cancellation cancels and joins the RPC
before releasing its leased channel or deleting its TLS socket directory.

The Server initially bounds header socket I/O, then starts one whole-stream
socket budget from the declared total size (the existing minimum-throughput
formula), not one budget per chunk. Once incoming EOF is confirmed, socket
deadlines are cleared before the separate storage budget begins. A download
gets one response socket budget after storage returns. Upload/finding permits
are released before writing their small final receipt; downloads retain their
permit until their payload send joins. Domain/storage code continues to accept
one bounded payload buffer of at most 64 MiB under these permits. A lost final
reply reconciles the original CAS or finding identity, never an append or a
new semantic submission. No upload session, durable queue or new receipt store
is introduced.

Boundary decision (2026-11-28): replace framing while preserving the existing
storage, validation, publication and retention owners. Constant-memory storage
is a separate outcome requiring a separately requested storage design. Reopen
this boundary only for that outcome or measured limits of the eight-slot shape.

The Go HTTP/2 adapter additionally gates request-body reads by application
`RecvMsg` completion: grpc-go's eager HTTP request reader may retain at most
one bounded message plus a five-byte header beyond application receive.
Non-client-streaming RPCs permit the second bounded message needed for the SDK
cardinality check. HTTP/2 windows alone do not bound that eager queue. Cancellation closes receive credit and joins admitted unary
or streaming application handlers before the listener releases admission or
its HTTP/2 writer. This also applies to Control Plane unary RPCs.

When an upload frame write or half-close fails locally, Runtime joins the native
call before classification so an available final typed peer status takes
precedence. A reset may lose trailers entirely; that remains an explicit
ambiguous transport failure, reconciled through the existing Artifact binding
or finding receipt. Runtime never replays a frame or invents a domain rejection
from an SDK diagnostic string.

**CTL-R178.** The private allocation RPC `CheckResultArtifacts` is a read-only
operation on the current Run and Stage grant for a WRK-R206 Worker. Scheduler
freezes the result slots, private source bindings and any mapped output constraints
in the grant. For a checked call handoff use the rewritten private binding
and Stage media constraints. Never substitute the join or parent output. Server checks the Runtime principal, incarnation, current
allocation, write fence and Stage identity. It verifies at most 128 unique slot
and exact-reference pairs against the granted namespace and binding, reads only
their exact metadata, and checks the grant again before returning a decision.
A concurrent binding update leaves the selected revision authoritative.
The request domain limit is 1 MiB, the response limit is 4 KiB, and one read
has at most five seconds within the invocation deadline. The allowed replies
are `eligible`, `missing_required` and `wrong_media`. Authorization and
transport failures use the existing classified allocation RPC errors. This
operation creates no binding, receipt, Stage decision or output publication.

### Action declarations

**CTL-R181.** An isolated [TLS-R50](../tools/toolsets.md) allocation carries
the compiled `actionMenu` document with `allowStop` and an `actions` map.
Each value includes a description, a closed map of open string fields and
`maxArgumentBytes` remaining after the fixed arguments. Do not expose that
per-Run limit or the hidden values as tool arguments.
Apply LIM-WFL-16 and LIM-WFL-17 and require the matching tool selection
on both peers, including the permitted read-only selections in TLS-R50.
Clone the menu with its reservation and compare it on replay.
Only the pinned template and Stage determine authority. Omit configuration
selectors, hidden parameters and input mappings from this document.

**CTL-R182.** The private allocation policy `askHuman` pins the source
StageExecution and choices. Omit `checkpoint` for the first producer.
Require one exact `checkpoint.artifact` in the same Run on each fresh
receiver. Use mode `resume_and_ask` only at the intermediate author of a
two-question Workflow and `resume` at the final author. Pin the immediate
producer for each read. Include mode and artifact in reservation identity,
clones and preparation replay. Reject foreign, versionless, stale and
unsupported targets. Derive the assigned name as `conversation-` plus the
lowercase SHA-256 hex of Run ID, one NUL byte and source execution ID.

Reuse admitted allocation Artifact streams, mTLS, existing transfer limits,
deadlines and CTL-R177 framing. Require `purpose=checkpoint`, create-only
and no revision on Write. Read after Task admission requires
`operation=checkpoint`, implicit Run scope and the exact assigned revision.
Use `application/vnd.contractor.worker-checkpoint+json`. Attach the accepted
answer and request ID only to the authenticated read. Never include these,
payloads, storage locators or keys in allocation configuration. Recheck
the current grant and durable running assignment before storage access.

For a locally resumed author keep the original grant and exact uploaded
revision. Validate the admitted local holder, source allocation, active
claim, remaining time and committed answer on the private read. Send only
`answer`, `requestId` and any authenticated `parts` descriptors within 4 KiB.
The second upload on one physical Stage uses the prior request ID as
the source for artifact names and the envelope. Require it to equal
`coveredReply` for that same holder. A replacement after this second
question receives that exact generation in `resume` mode. No new grant
inherits local state or authority.

For a compacted author the private JSON envelope has a required `compact`
object with the WRK-R212 fields. Validate the numeric progress, increasing
marker offsets and group boundaries, unique marker IDs, SDK continuation
turns, pinned policy and remaining call windows. Require omission for the
ordinary context strategy. Archive, summary and response use the same
encrypted revision and lifetime. No additional Artifact read is needed.

For the repeated form the single assigned root is a flat manifest. Each
ordered descriptor pins an exact `artifact`, source execution ID, positive
event count, UTF-8 byte size and lowercase SHA-256 digest of one compact JSON
array of events in wire order. Derive part names like the root with prefix
`events-`. On a second upload accept an optional `prefix` only if all fields
equal the sole prior descriptor of the same consumer. Check the first reply's
identity, choice, operation and call against the accepted decision before
replacing the root. Reject version, identity, ordering, count, size or digest
mismatches. Never follow a part as a manifest. The Server resolves only
the held parts and returns the reconstructed snapshot plus ordered `parts`
descriptors in the same private read. The receiver verifies these against
the events before inference. No part grants an independent read.

**CTL-R183.** A conversation fork uses the existing private checkpoint
stream under CTL-R182 without an owner question. `checkpoint.mode` is
`capture` with the producer's versionless create-only binding, `fork`
with the exact accepted revision for a branch, or `join` with that
revision only for the resumed author. All three are mutually exclusive
with `askHuman`. A fresh join receives only ordinary Stage inputs.
Give each position a distinct allocation grant. Verify the Run, current
reader position, linked execution, exact reference and live deadline on
read. Check the original model policy, Gateway and credential across
the entire pinned graph. Reject incompatible destinations.

The encrypted envelope uses `fork: true`, an empty question and zero
operation selector. The Server emits only ordered text excerpts from
successful reads of exact source pins, plus branch position and count.
Refuse other data before transfer. A branch may publish only in its
own namespace. It cannot list the Run or read sibling artifacts.
Keep the WRK-R213 source invocation and original history private to the
returning author. Use the same allocation stream limits as CTL-R182.
