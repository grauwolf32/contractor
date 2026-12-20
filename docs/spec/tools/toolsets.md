# Toolsets

Requirement prefix: `TLS` · [Specification index](../README.md)

## Purpose and scope

This document owns the contract that every Worker Toolset shares: what a
Toolset is, exact selection of model-visible tools and the model authority
boundary, the independence of tool selection and authorization, internal use
of the private Artifact client by domain Toolsets, the Server's
Toolset descriptor registry and each Runtime Agent's ToolsetFactory registry,
the operation-level positive Toolset capability and its complete-contract rule,
validation and construction of only the selected tools, the infrastructure
channels an exported tool declares, and the wording of model-visible tool
descriptions.

It leaves to other documents:

- The AgentTemplate `spec.toolsets` field, its normalization and digest, and
  the native Agent Skill exception to Toolset selection:
  [AgentTemplates](../configuration/agent-templates.md).
- The built-in current-Run Artifact Toolset `run-artifacts@1`, the kinds of
  model-visible artifact tools, Namespace reservations and the allocation
  write fence: [Artifact store](../artifacts/artifact-store.md).
- Startup capability probes, the build of the capability snapshot and the
  bounded subprocess launcher: [Runtime Agent](../execution/runtime-agent.md).
- Capability advertisement at registration and placement against advertised
  tools: [Control Plane](../execution/control-plane.md).
- Runtime labels, proxy targets and Runtime adapters:
  [Runtime configuration](../configuration/runtime-config.md).
- Tool-call telemetry, redaction of tool arguments and errors, and
  known credential replacement for exported content: [Observability](../platform/observability.md)
  and [Security](../platform/security.md).
- Tool-error codes and the bounds of individual tools: the
  [errors registry](../platform/errors.md), the [limits registry](../platform/limits.md)
  and each Toolset's own document; the recording of every tool call and its
  outcome, including `tool_call_failed` and `tool_call_cancelled`:
  [Observability](../platform/observability.md).
- Pinning tool declarations in evaluations:
  [Evaluation format](../evals/format.md).
- Individual Toolsets: [Memory](memory.md), [Skills](skills.md),
  [Workspace](workspace.md), [Code analysis](code-analysis.md),
  [HTTP and Caido](http-caido.md), [Browser exploration](browser.md), [Scanners](scanners.md) and
  [Code execution](code-execution.md).
- Registries: [limits](../platform/limits.md), [errors](../platform/errors.md),
  [failure model](../platform/failure-model.md) and
  [lifecycle](../platform/lifecycle.md).

## Concepts

Terms are defined once in the [glossary](../glossary.md).

| Term | Meaning here |
| --- | --- |
| Toolset | A versioned group of model-visible tools implemented by the selected Worker runtime. |
| Toolset ref | The exact versioned identifier of registered Toolset code, for example `likec4@1`. |
| Exported tool | A tool that one exact Toolset version exports and that an AgentTemplate may select. |
| Toolset selection (`ToolsetSelection`) | An AgentTemplate's choice of one exact Toolset ref plus an explicit allowlist of its exported tools. |
| Toolset descriptor registry | The Server's lightweight registry of Toolset descriptors used for authoring-time validation. |
| ToolsetFactory registry | A Runtime Agent's own registry of installed and enabled Toolset factories. |
| Toolset capability | An exact Toolset ref plus the subset of its exported tools whose prerequisites passed in one Runtime Agent's process environment. |
| Infrastructure channel | A class of allocation-owned handle supplied by Runtime that an exported tool declares it consumes: `runtime-http-client`, `runtime-subprocess-launcher` or `caido-graphql-client` or `interactsh-client`. |
| Local/artifact-only tool | An exported tool that declares no infrastructure channel. |
| Internal helper | Code used by a selected tool that is not itself a model-visible tool. |
| Model authority boundary | AgentTemplate tool selection, which alone decides which tools the model can see and call. |
| Tool description | The English, model-facing description of one selected callable. |

## Model

### Registries, capabilities and construction

A Toolset ref names registered code at an exact version. The Server and every
Runtime Agent keep separate registries. The Server's Toolset descriptor
registry serves authoring-time validation of AgentTemplates. Each Runtime
Agent's ToolsetFactory registry holds the factories that Runtime Agent has
installed and enabled; its startup probes derive the Runtime Agent's immutable,
positive capability snapshot from that registry. The snapshot holds one Toolset
capability per advertised ref, and every AllocationSpec is validated against
it before the factories construct the selected tools.

```mermaid
flowchart TB
  subgraph Server
    DR["Toolset descriptor registry"]
    CAT["AgentTemplateCatalog: authoring-time validation"]
  end
  subgraph RA["Runtime Agent"]
    FR["ToolsetFactory registry (installed and enabled)"]
    PR["Startup probes"]
    CS["Immutable capability snapshot: exact ref + tools whose prerequisites passed"]
    VAL["AllocationSpec validated against the snapshot"]
    F["Each factory constructs only the selected tools"]
  end
  AT["AgentTemplate: exact Toolset ref + explicit tool allowlist"] --> CAT
  DR --> CAT
  FR --> PR --> CS
  CS -->|advertised| CP["Control Plane placement"]
  CS --> VAL
  AS["AllocationSpec"] --> VAL --> F
  F --> MV["Model-visible tools bound to the allocation's Namespace, Artifact client, sandbox and safe RuntimeSettings"]
```

Each exported-tool descriptor is registered under the exact Toolset version and
carries the infrastructure channels that tool consumes:

| Channel | Allocation-owned handle supplied by Runtime |
| --- | --- |
| `runtime-http-client` | The Runtime-owned HTTP client |
| `runtime-subprocess-launcher` | The Runtime-owned bounded subprocess launcher |
| `caido-graphql-client` | The Caido GraphQL client of the allocation |
| `interactsh-client` | The allocation-owned Interactsh callback client |

Registered descriptors and their Runtime counterparts are also where
SandboxProfile/tool compatibility lives; that compatibility is specified in
[Code execution](code-execution.md). Workspace access that a Toolset declares,
such as the required read access of `openapi@1` for provenance checks, is
specified in [Workspace](workspace.md).

### Authority boundary

Selecting tools, routing infrastructure and holding secrets are separate
concerns, and none of them is chosen by the model:

```mermaid
flowchart LR
  AT["AgentTemplate"] -->|"selects exact model-visible tools"| T["Selected tools"]
  L["Runtime labels"] -->|"select infrastructure routing and credentials"| AS["AllocationSpec: resolved secret-bearing settings, private"]
  AS --> AD["Runtime adapter"]
  AD -->|"allocation-scoped clients, erased on release"| T
  M["Model"] -->|"calls selected tools only; never chooses endpoint, proxy credential or Caido bearer token"| T
```

## Requirements

### Selection and the model authority boundary

**TLS-R1.** An AgentTemplate chooses both the exact Toolset and an explicit
allowlist of the model-visible tools within it. The shape, normalization and
digest of that selection are specified in
[AgentTemplates](../configuration/agent-templates.md).

**TLS-R2.** Toolset refs identify registered code. A Workflow or AgentTemplate
cannot name a Python module, callable, executable or shell command.

**TLS-R3.** Internal helpers used by a selected tool are not themselves
model-visible tools and do not need to appear in the allowlist.

**TLS-R4.** AgentTemplate selection is the model authority boundary. Merely
attaching a `caido` or `debug` Run label configures infrastructure but adds no
tools.

**TLS-R5.** A Caido mutation is permitted only when its exact tool name is
selected ([HTTP and Caido](http-caido.md)).

**TLS-R6.** No Skill can add a tool that the AgentTemplate omitted
([Skills](skills.md)).

Beyond tool selection, the architectural boundary is the same for every Worker
Toolset:

- **TLS-R7.** Runtime labels select infrastructure routing and credentials
  ([Runtime configuration](../configuration/runtime-config.md)).
- **TLS-R8.** The AllocationSpec carries the resolved secret-bearing settings
  privately.
- **TLS-R9.** A Runtime adapter creates allocation-scoped clients and erases
  them on release ([LIFE-RTA-6](../execution/runtime-agent.md)).
- **TLS-R10.** The model never chooses an infrastructure endpoint, proxy
  credential or Caido bearer token.

### Selection and authorization

**TLS-R11.** Tool selection controls model-visible interface construction, not
authorization. For example, selecting `write_artifact` cannot broaden the
allocation's Server-side grant, bypass the `outputs` Namespace reservation or
cross the write fence established when the StageExecution enters `finalizing`
or `aborting` ([ART-R35](../artifacts/artifact-store.md),
[ART-R86](../artifacts/artifact-store.md)).

**TLS-R12.** Conversely, a grant does not make a tool model-visible unless the
AgentTemplate selects it.

**TLS-R37.** A domain Toolset implementation may use the allocation-bound
private Artifact client internally, within its own registered contract, without
exposing the generic `run-artifacts@1` operations
([ART-R33](../artifacts/artifact-store.md)).

The built-in `sitemap@1` operations are owned by the
[Project sitemap contract](../artifacts/project-sitemap.md#smt-r13). They require
pinned allocation policy and exact selection, independently of general Artifact
operations or the separate observation writer. Import is a positive capability
only with an installed format dispatcher (TLS-R17).

The built-in current-Run Artifact Toolset `run-artifacts@1` and its exported
operations, the two kinds of model-visible artifact tools an AgentTemplate may
select, and the rule that no generic Artifact tool is injected implicitly are
specified in [Artifact store](../artifacts/artifact-store.md)
([ART-R31](../artifacts/artifact-store.md),
[ART-R32](../artifacts/artifact-store.md)).

### Descriptor and factory registries

**TLS-R13.** The Server has a lightweight Toolset descriptor registry for
authoring-time validation.

**TLS-R14.** Each Runtime Agent has its own installed and enabled
ToolsetFactory registry and derives a positive capability snapshot from that
registry through its startup probes
([Runtime Agent](../execution/runtime-agent.md)).

**TLS-R15.** Installed code alone is not a capability: a Runtime Agent
advertises a Toolset ref only when at least one exported tool (LIM-TLS-1) can
honor its complete contract in that process environment.

**TLS-R38.** For every built-in Toolset, the Server descriptor and the Runtime
ToolsetFactory declare the same exported tools, the same infrastructure
channels per tool (TLS-R22), the same workspace need, the same workspace
observation tools and the same set of allowed SandboxProfiles. The workspace
observation tools are the exported tools whose successful calls the Runtime
records as workspace observations in Worker State; only a Toolset with a
workspace need has any. The Server reads them to decide whether a Worker's
Planner gets workspace projections ([PLN-R53](../execution/planners.md)), and
Runtime allocation preparation fails, as for any defective factory, when a
created tool reports observations without being declared or is declared
without reporting them. The shared fixture
[`api/testdata/toolset-descriptors.json`](../../../api/testdata/toolset-descriptors.json)
records them, together with the classifications only the Server reads
(active-check tools including profile-dependent active checks, finding-proposal
tools and required Workflow inputs), and
both implementations are tested against it, so a tool or Toolset present on one
side only fails. A Toolset with a workspace need is invalid for a Stage
without `context.workspace` ([WSP-R10](workspace.md)).

### Toolset capabilities


**TLS-R54.** The exact `mcp@1` descriptor has `allocationDiscovery: true`
and no static exported tools. Its selected functions use the allocation-owned
`runtime-http-client` infrastructure channel. This channel does not grant
engagement target authority or install the target HTTP adapter. A generic MCP
selection is uncontrolled network work for engagement admission; remote
read-only hints and descriptions cannot authorize its effects. The descriptor
exception is not a generic plugin mechanism. Every other Toolset retains
static selection and exact capability matching. Reopen this exception only
with an explicitly approved additional discovery contract.

The shared descriptor fixture records the discovery flag on both sides. A
contract fixture factory represents MCP until its complete production Worker
path is installed; descriptor presence alone must never advertise capability.
Remote inventory membership and declaration validation belong to allocation
preparation, before model execution.

**TLS-R16.** A Toolset capability contains the exact ref and the subset of its
exported tools whose prerequisites passed. It deliberately has the same
granularity as `ToolsetSelection`. Placement against advertised tools is
specified in [Control Plane](../execution/control-plane.md).

**TLS-R17.** A positive Toolset capability means more than "the function can be
called". If an operation requires an external validator to fulfil its declared
behavior, returning `validator unavailable` is not that operation's successful
startup capability (FAIL-TLS-1).

**TLS-R18.** The factory omits such a tool while retaining the independent
tools that passed their own prerequisites (FAIL-TLS-1).

The Toolset probe that computes the advertised subset, including its local
executable, library, version and workspace-storage prerequisites, is specified
in [Runtime Agent](../execution/runtime-agent.md). A Toolset whose operations
have different prerequisites, such as the shallow and graph operations of
`code-analysis@1`, uses this same operation-level capability model rather than
a separate capability type ([Code analysis](code-analysis.md)).

### Validation and construction

**TLS-R19.** AgentTemplateCatalog rejects unknown Toolset refs, unknown static selected
tool names and cross-Toolset collisions in final model-visible tool names,
independently of the currently connected Runtime fleet.

**TLS-R20.** A Runtime Agent validates every AllocationSpec against its
immutable startup capability snapshot.

**TLS-R21.** After that validation, the Runtime Agent asks each factory to
construct only the selected tools, with the allocation's Namespace, Artifact
client, sandbox and safe RuntimeSettings. Unselected tools are neither
constructed nor exposed.

The selected tools of a Toolset that edits one document, `openapi@1` or
`likec4@1`, share one document session: their calls serialize on it, their
document work runs off the event loop and is joined on cancellation, and
closing any of them closes that session
([RTA-R115](../execution/runtime-agent.md)).

For a restricted Stage ([WFL-R101](../configuration/workflows.md)), use
the explicit `context.documents` alias. Otherwise the Stage selects
preparation by declaring `existing_openapi` in `context.artifacts`. Scheduler
projects `preparedDocument` with the requested `toolset` and an optional
exact `seed` from StageContext. Outside the restricted profile only an
`adk@1` Worker with a workspace and `upsert_openapi_path` or
`upsert_openapi_paths` from `openapi@1` receives this projection.
An omitted seed means the optional input was explicitly absent. Missing snapshot entries, missing
required inputs and non-exact seeds are errors. Omit the projection for
other Workers, including candidate validators. An omitted projection has no
initialization effect. The projection is part of allocation replay identity.

Runtime prepares the fixed `openapi` or `architecture` binding in the Worker
namespace. Resume the current document first. Only a definite not-found on
that read permits copying the exact seed or creating a blank document when
the seed is absent. Start LikeC4 with empty `text/vnd.likec4` content.
Start OpenAPI with OpenAPI 3.0.3 YAML with title
`API`, version `1.0.0`, empty description, paths and component sections.
Keep the seed independent. Use ordinary document decoding, limits and
conditional writes ([ART-R147](../artifacts/artifact-store.md)). Fail preparation
on invalid or missing pinned data. Preserve Artifact errors' retryability and
reconcile uncertain writes before accepting the binding. Never substitute a
blank document for an unreadable one.

The first model response may edit the prepared document. In a prepared
session `load_openapi` or `load_likec4` only refreshes that same binding after a conflict.
Use `set_openapi_info` to refine metadata. The model cannot initialize or
reset a document. Explicit-load sessions continue to support seed selection.

### Infrastructure channels

**TLS-R22.** Each exported-tool descriptor declares a fixed subset of the
infrastructure channels the tool consumes: `runtime-http-client` and/or
`runtime-subprocess-launcher` and/or `caido-graphql-client` or `interactsh-client`.

**TLS-R23.** The channel declaration is registered code metadata under the
exact Toolset version, not an AgentTemplate option.

**TLS-R24.** Runtime validates each tool's channel declaration against the
factory registration.

**TLS-R25.** A selected tool that declares a channel uses only the
allocation-owned handle supplied by Runtime. A tool that declares no channel
remains local/artifact-only.

**TLS-R26.** When a selected proxy target applies, a tool that declares the
Runtime-owned HTTP client or the bounded subprocess launcher must use the
injected handle; it cannot create a second ambient HTTP client or invoke a
network subprocess outside that launcher. A local/artifact-only tool may declare
neither channel and is unaffected. The proxy targets are specified in
[Runtime configuration](../configuration/runtime-config.md).

**TLS-R27.** Generic HTTP may use its optional proxy channel or a bounded direct
client; Caido's channel is mandatory. The HTTP and Caido tool boundary is
specified in [HTTP and Caido](http-caido.md).

**TLS-R28.** Proxy targets are injection contracts, not transparent network
interception.

Rationale: with channels declared per exported tool and enforced through
injected handles, the UI and provenance can say exactly which selected tool
channels were proxied without claiming that arbitrary process traffic was
intercepted.

The child-only proxy environment of the bounded subprocess launcher, the
unchanged reporting of the child's own outcome by the calling tool and the
`proxy_subprocess_failed` adapter failure are specified in
[Runtime Agent](../execution/runtime-agent.md).

### Model-visible tool descriptions

**TLS-R29.** Tool descriptions are part of the model-facing API. Each selected
callable has one English description (LIM-TLS-2).

**TLS-R30.** A description contains a short action summary, the relevant
preconditions and side effects, `Args:` for every model-supplied argument, and
`Returns:` for the actual response fields and incomplete-result indicators.

**TLS-R31.** A description documents defaults, units, allowed values, path
scope, revision preconditions and pagination where they affect use.

**TLS-R32.** A description omits the injected `tool_context`, and omits `Args:`
when there are no model-supplied arguments.

**TLS-R33.** Descriptions must match the selected implementation; they cannot
promise tools, permissions or behavior from another version.

**TLS-R34.** Callable Runtime tools keep the description text in `description`
and expose it as `__doc__` to ADK `FunctionTool`. In the pinned ADK 2.16.1
integration the complete docstring becomes the function description; `Args:` is
not extracted into per-parameter descriptions.

**TLS-R35.** Native Skill tools use explicit declarations with the same wording
rules ([Skills](skills.md)).

Gateway conversion normalizes schema keywords only at schema nodes.
Preserve authored property names, definition names and literal data (including
examples and defaults) even when a name matches an SDK schema keyword.
This also applies to the shared structured response encoder.

**TLS-R36.** Changing descriptions changes model-visible guidance; evaluation
comparisons pin the actual declarations, including docstrings
([Evaluation format](../evals/format.md)).

**TLS-R39.** The selected declaration defines the accepted model-supplied
argument names. Fixed argument records, including nested records and the
root argument object, forbid additional properties. Explicit open maps retain
their declared keys and value contracts. Runtime checks raw arguments before
SDK conversion or context injection can discard fields. An undeclared field,
including a supplied `tool_context`, returns a bounded `tool_input_invalid`
diagnostic identifying the containing argument path without supplied values,
before the callable performs any effect. Domain validation and infrastructure
exceptions keep their existing owning error contracts. Native Skill tools and
Planner tools enforce their existing closed declarations at their entry points.

## Interfaces

**TLS-R41.** Individual tools may explicitly accept an object/array natively or
as one strict serialized JSON document. The tool owns the declaration, field,
byte ceiling, optional/null behavior and subsequent domain validation. Common
Runtime helpers decode one layer only and apply the same bounded UTF-8, finite
number, container-depth and value-node checks to both representations
(LIM-TLS-3/4). Duplicate keys, trailing content, wrong roots and invalid Unicode
fail before effects. Nested strings and scalar types are unchanged. Parsing and
large traversal use joined threads outside session/accounting locks. This is a
declared model-input representation; canonical records, public/wire readers,
unselected tools and the raw unknown-field guard remain strict.

**TLS-R42.** Opted-in tools construct argument diagnostics at their own validation
sites using their existing error code/envelope. Safe details identify the declared
`field`, `expected_type` and fixed JSON `actual_type` where applicable, with a
Runtime-authored repair message. Paths contain declared property names and bounded
indices; an open-map location may use a fixed Runtime-authored placeholder
instead of its supplied member name. Paths never contain supplied map keys,
values or parser/provider text (LIM-TLS-5).
One invalid attempt consumes one ordinary call and fails before effects; correction
requires another model call. A successful representation decode may add
`normalization.fields` (field/from_type/to_type only) and an explicit `omitted`
count under LIM-TLS-6. Normalization is success, not a retry or failure. HTTP
telemetry remains metadata-only; exception/infrastructure/cancellation and
possibly-sent semantics retain their owners. Instrumentation transports diagnostics
without interpreting argument semantics or adding synthetic calls.
The Audit proposal assembler explains recognized material-handle, workflow,
hypothesis and system-input binding rejections with fixed field placeholders.
The two artifact read functions identify the required fields in their
declarations and diagnostics (ART-R148). Direct the model to `read_input`
for assigned keys and `read_artifact` for current addresses. Unknown input keys
and conflicting fields cannot cause a different read.
Audit result tools identify invalid verdicts by their declared field, expected
string type and allowed values; booleans are never converted to conclusions.
Finding check suggestions identify the invalid objective or method by bounded
index and explain the existing text or identifier rule without supplied values.

- The model-facing API of a Toolset is the set of declarations of its selected
  tools, including their descriptions (TLS-R29 to TLS-R36).
- The AgentTemplate `spec.toolsets` wire shape is specified in
  [AgentTemplates](../configuration/agent-templates.md); the capability
  snapshot that a Runtime Agent advertises is specified in
  [Control Plane](../execution/control-plane.md).

## Limits, failures and errors

Limits owned by this document, recorded in the
[limits registry](../platform/limits.md):

- LIM-TLS-1 — at least 1 exported tool that honors its complete contract, for
  an advertised Toolset ref (TLS-R15).
- LIM-TLS-2 — exactly 1 English description for a selected callable
  (TLS-R29).

Failure outcomes ([failure model](../platform/failure-model.md)):

- FAIL-TLS-1 — Toolset startup probe of an exported tool's prerequisites,
  including an external validator. A tool whose prerequisites fail, including
  an operation that could only return `validator unavailable`, is omitted from
  the capability while independent tools that passed stay advertised; a ref
  with no passing tool is not advertised (TLS-R15, TLS-R17, TLS-R18). Probe
  timeouts, cancellation and unexpected exceptions are specified in
  [Runtime Agent](../execution/runtime-agent.md) (FAIL-RTA-1).

Lifecycle ([lifecycle registry](../platform/lifecycle.md)): this document owns
no lifecycle entries. The allocation-scoped clients that a Runtime adapter
creates and erases on release (TLS-R9) are
[LIFE-RTA-6](../execution/runtime-agent.md); the HTTP clients and Caido
sessions of the HTTP and Caido tools are
[LIFE-HTP-4](http-caido.md).

This document owns no error codes. Codes recorded at the Toolset boundary are
owned elsewhere: `tool_call_cancelled` and `tool_call_failed` by
[Observability](../platform/observability.md), and `proxy_subprocess_failed` by
[Runtime Agent](../execution/runtime-agent.md).

## Security

Security-relevant requirements of this document:

- selection versus authorization: TLS-R11, TLS-R12, TLS-R37;
- the model authority boundary: TLS-R4 to TLS-R6;
- secret-bearing settings, clients and credentials: TLS-R8 to TLS-R10;
- registered code and construction of only the selected tools: TLS-R2,
  TLS-R21;
- infrastructure channels and proxy targets: TLS-R22 to TLS-R28.

Redaction of tool arguments and errors and the removal of deployment secrets
are specified in [Security](../platform/security.md) and
[Observability](../platform/observability.md).

## Observability

Tool-call telemetry is specified in
[Observability](../platform/observability.md): the recording of every started
tool call and the cancellation code `tool_call_cancelled`; the redaction and
bounding of tool arguments and errors, including the stricter projections for
MemoryTools and Agent Skill tools; the default non-retention of full tool
results; and bounded exporter content with exact known credential replacement. Provenance of proxied tool
channels follows from TLS-R28.

## Invariants

- Unselected tools are neither constructed nor exposed (TLS-R21). Owning
  tests:
  `test_prepare_is_single_slot_idempotent_and_constructs_only_selected_tools`
  in [runtime/tests/test_allocation.py](../../../runtime/tests/test_allocation.py)
  and `test_shared_unselected_tool_channels_are_not_injected` in
  [runtime/tests/test_adapter_host.py](../../../runtime/tests/test_adapter_host.py).
- No two selected Toolsets contribute the same final model-visible tool name
  (TLS-R19). Owning test: `TestToolsetVisibleNameCollision` in
  [internal/config/config_test.go](../../../internal/config/config_test.go).
- An exported tool's infrastructure channels are fixed metadata of the exact
  Toolset version, and the Server descriptor and Runtime factory of each
  built-in Toolset agree on its tools, channels, workspace need and
  SandboxProfile (TLS-R22, TLS-R23, TLS-R38). Owning tests:
  `TestSharedToolsetDescriptorParity` in
  [internal/config/resolved/descriptors_test.go](../../../internal/config/resolved/descriptors_test.go) and
  `test_shared_toolset_descriptor_parity` in
  [runtime/tests/test_capabilities.py](../../../runtime/tests/test_capabilities.py).

## Examples

### Operation-level capability

An environment without the LikeC4 executable may advertise the editing
operations of `likec4@1` but omit `validate_likec4` when only that operation
depends on the executable. A template that selects `validate_likec4` cannot be
placed there, while a template selecting only the advertised editing operations
can ([Control Plane](../execution/control-plane.md)).

**TLS-R40.** A selected callable may declare a private repeat rule: equivalence
key, allowed consecutive successful/in-flight calls and safe repair text.
Tools own resource interpretation and rule text; a separate Worker ADK plugin
owns bounded series admission. No rule means no suppression. Another call
(including a raw-validation rejection) breaks a series. Function-call IDs and
SDK turn changes do not. Domain receipts and transport retries remain owned
by their existing components; this is not mutation idempotency or result replay.


**TLS-R43.** The claim-owning `evidence`, `finding` and `fact` tools accept the
same explicit `sources` array, native or serialized once under TLS-R41. Each
element is an operation selection (TLS-R44) or a typed selection using
`kind=artifact` with `namespace` and `name`; `kind=http` with an integer local
`request_id`; or `kind=code` with `file`, inclusive `start_line`/`end_line` and
optional `workspace` (false by default). Objects are closed and strict: nested
revisions, scope IDs, unknown keys and coercion of scalar elements are rejected.
Each selection is bounded to 256 selectors and the common container limits;
consumer quotas may be tighter. Before any prepared artifact is published,
HTTP envelopes, observation snapshots and code proofs share an aggregate 8 MiB preparation allowance
(LIM-TLS-9). Referenced artifact payloads keep their owning consumer quotas.
Unavailable HTTP selectors are safe source-argument errors, distinct from an
adapter/schema failure. Code ranges contain 1–400 lines. The code adapter
captures an exact region in the prepared original source tree, or verifies an available workspace
mapping and retains its proof and original source. HTTP adapters select actual
captures without target replay. Named artifact selectors resolve only through the
existing private selected-version owner, including its visibility, scope and
ambiguity rules; listings grant no content selection. Preparation may create
ordinary Run artifacts before a later owner rejection; only the owning Server
receipt establishes a durable claim association. Shared bytes do not establish
independent corroboration, semantic verification or authority for another scope.

Workspace code selection proofs use `contractor.code-source-evidence.v1` and
`selectionDigest`. For any selected code range the Worker verifies the source
again and names the proof `source-proof-` plus lowercase SHA-256 hex of its
complete canonical bytes. This binds the original exact revision, coordinates
and mapping independently of the publishing call or array position. A
create-only write can reuse an existing revision only on an exact match of
bytes and media type, with a 1 MiB proof limit. The trace Finding call receipt uses
`contractor.trace-finding-evidence.v1` and `requestDigest`. These identities
represent source selection and call reconciliation respectively.

**TLS-R44.** The Worker ADK instrumentation plugin assigns a positive integer
`operationId` to each admitted tool call in admission order, starting at one
per allocation. Provider call IDs, argument values, metrics and completion
order cannot choose or change it. The model and interrupted history receive
the same number on the returned object, including a returned error. A non-object
value goes under `result`. An unadmitted call has no number. A number alone
grants no access and implies neither success nor persistence.

A source such as `{"operationId":7}` selects a completed observation from a
previous model response in the same logical invocation. Only the producer can
attach a private descriptor and approved projection to its successful output. Keys in the public
payload cannot create a descriptor. These selections are supported.

- `read_file` selects the complete lines on a nonempty page. A page beginning
  or ending inside a line is ineligible. Optional `"lines":[2,4]` narrows the
  range using inclusive absolute file coordinates. Runtime verifies the
  workspace source mapping and whole-file digest against the read before
  preparing its ordinary code proof.
- Both `read_artifact` and `read_input` record the selected
  `read_artifact` operation with the exact revision actually read, even after
  another read of the same name. A metadata-only response cannot be selected.
  Citation never grants a write base or rolls one back. Allocation and invocation
  metrics count the single selected operation. Spans identify the model function.
- `http_request` selects its original retained exchange, subject to capture
  ownership and availability. Selection never sends another request.
- `ls`, `glob` and `list_artifacts` select the returned page as an observation.
  The page grants no read authority or write base for any listed entry.

The object is closed. Only `read_file` accepts `lines`. Unknown, expired,
ineligible, changed and sibling selections fail as tool input errors. Runtime
checks duplicates across both syntaxes after resolution and applies TLS-R43
before publication. Claim owners receive exact materials and the selected records under TLS-R48. Each owner
retains its own attribution, quota, receipt and durability rules.

The private lookup holds bounded descriptions and frozen projections
(LIM-TLS-10), survives compaction and SDK continuation, and clears at invocation
exit. Numbers are never reused within an allocation. An explicit Run artifact
carries material to another Worker. The cache has no cross-Worker recovery role.

**TLS-R48.** A selectable result includes a producer-approved projection of
the effective arguments and result. The Worker freezes it outside the
accounting lock as RFC 8785 JSON. The `contractor.operation.v1` record contains
`tool`, versioned `toolset`, `arguments`, `result`, the logical `invocationId`,
`allocationId`, `operationId`, UTC `startedAt` and monotonic `durationUs`.
Record construction excludes opaque cursors, hidden model state, binary
attachments, credentials and free-form call transcripts. An unsupported,
oversized or private projection is ineligible. Only a successful producer
can opt in. Claim receipts cannot themselves become observations.

Exact reads retain original materials under TLS-R43. Their call projections
describe the selected revision and returned window, workspace digest and
coordinates or original capture number and response metadata. They do not
copy unselected lines, credentials, request addresses, headers or message
bodies. Listings without primary materials use a stable
`contractor.observation.v1` snapshot containing the tool, version, effective
arguments and returned page, with continuation represented by presence.
The snapshot excludes timing and execution identities so equal observations
can share an informational key under FND-R236.

Only explicit operation selections publish a record under the Worker namespace.
The name is `operation-` plus lowercase SHA-256 hex of the allocation ID,
logical invocation ID and `sha256:` content digest separated by NUL bytes.
The media type is `application/vnd.contractor.operation+json`. A create-only
write and exact-byte reconciliation share one immutable revision across
concurrent claims. On ambiguous completion replay identical bytes once and
read bounded current bytes if still unresolved. Different bytes or media
cannot substitute for the original. Cancellation joins outstanding work.
A later rejected claim can leave a prepared Run artifact. Only owner acceptance
establishes retention beyond that Run (AWC-R133, FND-R241). Explicit typed
selectors carry no implicit call provenance.

## Source documentation

**TLS-R47.** An explicit selection of `check_openapi_coverage` or
`check_likec4_views` adds a readiness condition to ordinary Worker completion
([WRK-R209](../execution/worker.md)). Each check binds only the canonical
current document in the Worker namespace. Loading or updating the document
invalidates its check. A changed selected revision cannot use a prior pass.
Checks read the hydrated workspace and current document without executing
application code or contacting the service. They never write the document.
Ordinary validation tools retain their existing contract.

**TLS-R45.** `upsert_openapi_paths` accepts a bounded array of distinct
`path`, `path_item`, `evidence_files` entries. Each entry may set the boolean
`replace_evidence` for a complete correction (WSP-R129). The entire batch uses the same
source verification, merge semantics, structure checks, single conditional
Artifact write and reconciliation as a single operation. Reject the entire
batch on an invalid entry. Reconciliation checks supported Python application
decorators and Go method registrations against the current document. Report
literal response keys that must be present in both properties and required.
For a configured mount, require the literal suffix, method and declaring file
without inferring the base. Report unresolved constructs separately. The
inventory describes a static subset. Unsupported languages and dynamic
registrations require explicit review and cannot establish exhaustive coverage.

A truncated inventory, empty contract, missing documented declarations or
fields, structural error, unavailable validator, incomplete process output or
an unresolved error prevent readiness. Both OpenAPI tools and independent
project Workflow validation consider only Vacuum severity 0 (errors). Validate
the entire bounded report before filtering. Levels 1–3 do not appear in tool
feedback, contribute to truncation, or block completion. Return details for
at most 100 errors. Invalid reports fail validation.

Source coverage separately reports `registeredSlashPairs` for severity-zero
`no-ambiguous-paths` messages naming two exact paths differing by one final
slash, the same method twice, and one of the two paths as the issue location.
Both literal registrations must be present in one declaring file, cited on
both paths with responses. Relative mounts, unknown messages, unsupported
pairs and every other severity-zero issue still block. Keep the two distinct
registrations in the document and report their ambiguity. Ordinary validation
and independent scoring lack this source context and retain the error.

In a prepared builder, copying a different seed cannot overwrite the output.
Explicit-load sessions selecting `check_openapi_coverage` also prohibit copying
over an already selected target. Reloading the same binding and revision-checked
edits remain available.
Avoid executing Vacuum for a batch with known missing operations.

**TLS-R46.** After successful ordinary LikeC4 validation, compile that exact
document locally using the same supervised command path and temporary project.
Reject failed, malformed or oversized output, absent views, empty views,
multi-element models with disconnected single-node or edgeless views, and
recognized replies repeating the direction of an earlier request with no
reverse request. Use the compiled source and target. Labels are a heuristic,
so the Worker must still review semantics. See
[LIM-TLS-11](../platform/limits.md) for all document check bounds.

**TLS-R49.** The opt-in prepared document tools `finish_openapi_pass` and
`finish_likec4_pass` apply the current-revision completion check of WRK-R209
to one incremental batch. The caller supplies a nonblank `reviewed` scope and
a possibly empty `remaining` scope, each at most 512 characters. Reserve
`progress` in the Worker namespace alongside the document under WFL-R101.
Expose the text bounds in the function parameter schema. Ask for a short
phrase naming the group and check in `reviewed`. Keep `remaining` specific to
the selected document. A change log is unnecessary. For group mode expose
both array bounds and the closed resolution object with the outcome enum.
Runtime still validates submitted arguments independently of model support.
Under the session lock invalidate previous readiness and check the text
and group update before reading the baseline, running validation or compiling
a diagram. Report bad fields using `tool_input_invalid`, including actual
and maximum lengths for oversized pass text. Use declared field names and
array positions for group errors. Never echo submitted values. An invalid
call cannot write progress, close a group or trigger automatic truncation.
A corrected call checks the document again.
Under the document session lock, validate the revision, observe the exact
current document even when unchanged (WRK-R54), reject a moved revision and
publish one bounded JSON progress record through ordinary conditional Artifact
writes. Reuse normal reconciliation. A failed validation, write, stale check
or subsequent edit cannot authorize completion. The baseline is the exact
prepared input even on reallocation. Keep its identity in the saved record
and out of the model projection.

When resuming a prepared incremental document, read the current progress
metadata once. Only a definite absence allows a create. Restore an existing
revision as the conditional write base before the first model response.
A changed binding causes a conflict. Never reuse readiness from a previous
invocation. If both incremental and full checks are selected, each must
succeed on the current document. Saving a partial batch cannot satisfy the
full coverage check.

A successful batch sets `ready` for that batch. The record carries exact
baseline and document references, reviewed and remaining scope, metrics,
reasons and the WFL-R104 string decision. Return `continue` for an absent
baseline, structural change, known coverage blocker or remaining work.
Otherwise return `stop`. The two independent direct checks of TLS-R47 retain
their original meaning.

- OpenAPI requires a nonempty contract and complete local validation under
  TLS-R45. Unlike final coverage, a valid intermediate batch may retain
  gaps. Missing declarations or fields, truncation and unresolved constructs
  prevent convergence. Compare resolved method/path identities and reject
  removals. Compare the parsed contract ignoring mapping order and top-level
  info, tags and externalDocs. Changes within paths and components count
  even at constant operation count.
- LikeC4 applies TLS-R46 and compares the compiled element identities and
  kinds, directed relation endpoints and kinds, views, displayed nodes and
  directed edges with multiplicity. Ignore layout and display labels. Reject
  loss of prior structural entries. A supplied baseline must compile.

The optional scope variants bind the report to the exact source Artifact,
scope mode and document. Check the exact progress revision, media type
`application/json`, 32 KiB limit, unique keys, schema, continuation decision
and source and document pins before using it. Failure cannot authorize a
new batch. Reuse normal read error classification and conditional write
reconciliation. Expose only `previousPass.reviewed` and `remaining` on
`get_openapi_info` or `read_likec4`, plus `openGroups` for `groups`.
Reading this projection is required before finishing an inherited pass.

In group mode the finish tool also takes `opened` and `resolved` arrays
of up to 32 entries each. Keep up to 32 distinct trimmed names of 1–96
characters. Every resolution names one inherited group, an `outcome`
of `checked` or `excluded`, and a trimmed 1–160 character `reason`.
Reject unknown or duplicate resolutions, reopening a resolved group in
the same update, invalid records and overflow. Keep omitted groups open.
Nonempty groups block a stop even on an unchanged document. Report overflow
as unfinished work in `remaining` when reducing the batch. Neither mode
treats a comment as an empty string. Preserve resolutions in progress
for review. A failed write cannot replace a checked record. These are
claims about the selected scope. Check correctness independently.

The tools compute local document semantics. The Worker judges outstanding
source scope. The authored Workflow owns the iteration count and exits.
Revisit the stop condition if checked quiet passes miss material additions
on independent manual review.

### Selecting a single action

**TLS-R50.** `action-selection@1` exports `select_action` as its sole
capability. An isolated ADK Agent may combine this selector with explicitly
declared read-only tools from `run-artifacts@1` (`list_artifacts`,
`read_artifact`) and `memory-tools@1` (`list_memories`, `list_memory_tags`,
`read_memory`, `search_memory`). Each reader keeps its ordinary authority
and visibility. The `read_artifact` grant supplies both ART-R148 functions.
Reject other toolsets, writes, Skills and additional
completion owners. Allow independent reads in parallel. Reject every
call in a response mixing an action with any other call before execution. One prepared terminal writer exposes
a separate `call_<alias>` function per [CTL-R181](../execution/control-plane.md)
action in lexical order. This avoids a nested union and gives the model
only the open fields for a specific choice. Aliases start with an ASCII
letter or digit, contain only letters, digits, underscores or hyphens and
fit 59 bytes. Reserve `stop`. Field names use the same grammar plus dots
and fit 64 bytes. Expose `call_stop()` only for an explicit stop exit.

Validate the original closed argument object before writing. Reject unknown,
missing, null, non-string, out-of-range or oversized values, with correction
within the original budget. Use the ordinary conditional text publication
to save one JSON result in the current namespace. The exact fields are
`schema` equal to `contractor.call-decision.v1`, `producer` equal to the current
StageExecution ID, and `kind` equal to `execute` with `action` and `arguments`,
or `stop` without either member. Never dispatch from the tool. Apply
[WRK-R210](../execution/worker.md) across the entire group of functions,
including duplicate calls in one response.

**TLS-R51.** Runtime supplies the ADK long-running `ask_human(question)`
only at an author position with a remaining wait under
[WFL-R114](../configuration/workflows.md).
Document the pinned choices in its declaration. Limit template tools to
`run-artifacts@1` (`list_artifacts`, `read_artifact`, `write_artifact`) and
`text-artifacts@1.write_text_artifact`. A question may accompany completed
reads. Reject a checkpoint after a write or with multiple open questions
or an unsettled sibling. The answer is a single tool response with
`choice` and the original `operationId`. Only an author with a remaining
question can ask again after that response, on the same Worker or the
designated intermediate receiver.
For `compact@1` the Runtime-owned `read_context_history` is available on both
sides of the wait under [WRK-R212](../execution/worker.md).

### Read-only review summaries

**TLS-R52.** The `review-summaries@1` Toolset exposes three independently
selected functions without arguments. Server derives the owner and optional
Project from the ordinary Run bound to the exact live allocation. A Project
Run sees only that active Project. A standalone Run sees the owner's active
Projects. A missing or inactive selected Project denies access. Exclude managed
evaluation Projects, evaluation Runs and checks, deleting checks and records
without a non-evaluation source. Recheck the read policy, selected tools,
fences, process identity and durable allocation before serving any counts.
No selection grants access to individual records or writes.

- `get_hypotheses_summary` reports current hypotheses, total revisions
  including originals, checks with hypotheses and the subset of hypotheses
  in completed, failed or cancelled checks. These are check states only.
- `get_findings_summary` counts canonical records once by current review state
  and effective severity, including unknown. Apply
  [FND-R235](../findings/findings.md). Unassessed informational records are a
  separate bucket from needs review. The analyst-rated count overlaps states.
- `get_facts_summary` reports the same review buckets for the informational
  subset. It contributes no extra records to the findings total.

On first use, request all granted sections through
[CTL-R176](../execution/control-plane.md) in one read-only repeatable snapshot.
Return only the requested section, its scope and UTC observation time to the
model. This keeps simultaneous counts consistent and avoids passing lists
through chat. Reuse the snapshot only within that allocation. Apply a ten-second
storage deadline and the existing caller deadline. A rejected, malformed or
unavailable snapshot yields `review_summary_unavailable` for the turn.
Cancellation propagates. Discard the snapshot on release. Reconsider this
boundary if a future consumer needs dated historical comparisons.

**TLS-R53.** The `project-assistant@1` Toolset exposes independently
selected read tools to the Assistant. The Worker supplies a tool and its
filters to [CTL-R176](../execution/control-plane.md). Server checks the
selected grant and derives the owner and active Project from the live
allocation as in TLS-R52. Each call uses one read-only repeatable snapshot,
including every component of a report. Propagate cancellation and apply the
earlier of the caller deadline and ten seconds to storage. Domain stores
own the figures and their coverage. The eight business views below expose no individual review
records. No tool reads evidence, file contents or secrets, or changes state.

- `find_projects` searches active ordinary Projects by literal name substring
  and lists names and update times. A Project chat sees only that Project.
- `get_checks` gives completed check counts and cost coverage alongside
  recent statuses and deadlines across dates.
- `get_runs` gives finished outcomes, failure costs, causes and elapsed times.
- `get_review_activity` gives current queue counts and period decision totals.
- `find_materials` requires a Project chat. Filter visible current bindings by
  literal name substring, category and exact revision before limiting. Return
  only ordinary material names, categories and revisions.
- `prepare_report` combines check counts, review and spend for a draft.
  Saving remains a separate confirmed action under [UI-R264](../ui/ui.md).
- `compare_activity` compares Run counts and known spend by Project or, in a
  Project chat, Workflow. Include price gaps.
- `get_eval_leaderboard` requires an owner chat without a Project. Compare
  variant pass counts and known spend within the latest compatible series
  or the series selected by an exact experiment ID. Report unresolved pairs
  and priced pairs. Only this view includes evaluations.

Period tools accept seven or thirty UTC days including today and compare
through the same UTC time in the previous period. Directory filters accept
up to 128 printable characters each. Each response carries a UTC timestamp,
scope, note, up to 12 metrics and up to six rows of six columns. Limit text
fields to 240 characters. Mark limited rows or shortened cells as partial.
Invalid tool input yields `tool_input_invalid`. Denied, unavailable or
malformed reads yield `assistant_view_unavailable` without automatic replay.
Do not infer missing values.

The following record views use the same live read authority and ordinary
visibility rules as TLS-R52. In a Project chat every row belongs to that
Project. Otherwise include all the owner's visible Projects. Never let a
model pass an owner or Project selector.

- `compare_review_projects` counts current hypotheses, findings, informational
  facts and already marked duplicates for each Project, including empty ones.
- `list_review_findings` and `list_review_facts` give names, titles, review
  states and effective severities. Facts are the informational subset.
- `list_review_hypotheses` gives current statements with check and revision.
  Use only the first 200 characters of statements and titles, including a
  truncation marker. Count shortened entries. Omit grounds and evidence.

Read pages sequentially from one, 128 rows plus lookahead, six cells per
row, at most 256 characters per cell including identifiers. Server accepts
pages 1 through 64. Runtime's 16-call limit also bounds pages per turn.
Subsequent pages must carry the first page's snapshot token. Reject changed
visibility or revisions. Token equality detects drift and grants no authority.
Use stable row numbers for model references. Preserve routing IDs separately.

`suggest_duplicates` accepts the model's original, duplicates and plain-text
reason for each suggested group. Use only numbered entries actually returned
by list_review_findings in this invocation. Reject reuse within or across
groups and already marked duplicates. Allow up to 64 groups, 2–64 rows per
group, 128 rows per call and 1–240 characters per reason. An empty proposal
is valid. Record the loaded count and partial coverage. The model decides
similarity without prefiltering by Server candidates. This is independent of
analyst review in FND-R256 through FND-R259. Revisit only for a separately
authorized decision workflow.

When this Toolset is selected, Runtime owns the terminal reply envelope.
Capture up to 16 calls across TLS-R52 and TLS-R53 in invocation order.
Refuse excess calls before storage. Encode the model's answer as a string
beside the recorded calls and an omission flag. Each call contains the tool
name, duration in milliseconds, applicable period and the validated view on
success. A missing view means unavailable. Keep arguments and raw errors
out of the cards. Shorten recorded directory previews first, flag partial
coverage and preserve the original loaded count. Drop trailing cards with an explicit omission flag to
fit the Worker result limit. If the answer alone cannot fit its envelope,
fail with `worker_result_invalid`. Reset the trace on every invocation and
release. This reuses Run retention and prevents the model from authoring
tool history. Revisit the terminal envelope if chat requires live updates
or independent retention.

### Selected MCP functions

**TLS-R55.** The production `mcp@1` factory borrows the prepared allocation
owner from [RTA-R131](../execution/runtime-agent.md). It creates one ordinary
ADK BaseTool per exact selected name, using the frozen description and input
schema. It does not initialize, discover or own another connection. Its local
startup probe imports the installed tool implementation without remote I/O.
Reject declarations containing private Runtime settings or retained MCP HTTP
state before exposing them. Only the ordinary main Worker receives these tools.

**TLS-R56.** Keep raw MCP arguments intact through the common BaseTool boundary;
the allocation owner validates them before dispatch. Native functions retain
their ContractorFunctionTool boundary. Both use the existing logical invocation
identity, callbacks, history, metrics and admission ceilings. Apply the earliest
Worker invocation, Runtime request and MCP RPC deadline. A lost transport keeps
the frozen declarations available for the model turn receiving its failure;
it never authorizes a replacement session or rediscovery.

**TLS-R57.** Convert admitted MCP replies off the event loop. Preserve text
blocks, optional object `structuredContent` and `isError` separately inside
`{ok, result}`. A business error adds a nonretryable `mcp_business_error` error
without discarding its safe data. Validate declared output schemas on successful
results. Reject unsupported blocks, invalid numbers, private content and
oversized results explicitly. Apply LIM-MCP-9 to both the raw reply and visible
envelope. External data alone grants no native effects, observations or evidence.

The session owner pairs each reply with its bounded private HTTP-value snapshot
before settling the caller. Scan results against allocation credentials and
that snapshot, including rotated cookies, even if shutdown clears the owner
before conversion. This extends [WRK-R60](../execution/worker.md); endpoints
remain subject to its ordinary result policy. Closing a wrapper clears its
declarations, private values and owner reference. Confirmed allocation cleanup
also clears the shared resource handle so retained ADK instances cannot acquire
another allocation's session. Revisit this boundary only when a concrete caller
requires another content type or a different schema subset.

### Deterministic Probe execution and evidence

**TLS-R58.** The Server descriptor and Runtime registry advertise
`http-probes@1` with only `execute_probe_plan` and its `runtime-http-client`
infrastructure channel. It is an active-check capability, selected by an explicit
`tool@1` execution binding whose required primary report and ledger outputs are
ordinary Artifacts. Its model counters and token usage are zero; no model policy,
token grant or Worker instruction can add model interpretation to that Executor.
The Probe contract and auth/dedup rules are HTP-R166; its selected exchange
publication authority is ART-R144. Descriptor parity fixtures cover the same
identity and callable in Go and Python.

`security-findings-probe@1` is a distinct finding-proposal facade. It shares the
ordinary Finding publisher and read-only Project Finding tools remain in
`security-findings@1`; selecting the Probe facade does not grant direct HTTP,
source, sitemap mutation or generic model-authored Finding sources. FND-R260
owns its exact report/evidence validation.
