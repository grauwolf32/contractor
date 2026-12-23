# Artifact store

Requirement prefix: `ART` · [Specification index](../README.md)

## Purpose and scope

This document owns the ArtifactStore: its structural scopes, artifact
addressing, Namespaces and reserved names, binding revisions and
compare-and-swap (CAS) writes, the Artifact authority of Workers and their
tools, the public and private Artifact API contract, Workflow input forks,
Workflow output binding and freezing, and explicit publication of Run outputs.
The artifact plane owns data access, authenticated scope and Namespace grants.

It leaves to other documents:

- Workflow input and output slot declarations, slot media-type matching, Stage
  binding fields and `workflowOutputs` validation:
  [Workflows](../configuration/workflows.md).
- StageExecution lifecycle, StageContext snapshots and retries, the preparation
  abort path and finalization records: [Scheduler](../execution/scheduler.md).
- WorkflowRun lifecycle, Run creation, repeat drafts and manual continuation
  eligibility: [Runs](../execution/runs.md).
- Projection of observed refs into Worker results and the Worker model
  boundary: [Worker](../execution/worker.md).
- Runtime Agent principals and mTLS identity:
  [Control Plane](../execution/control-plane.md) and
  [Security](../platform/security.md).
- The Project resource, Project Run creation and Project output publication:
  [Projects](projects.md).
- Scope purge and garbage collection:
  [Retention and deletion](retention-and-deletion.md).
- Payload backends: [Blob storage](blob-storage.md).
- Git repositories as artifact inputs: [Git import](git-import.md).
- The common Toolset selection contract: [Toolsets](../tools/toolsets.md);
  purpose-specific artifact-backed tools: [Memory](../tools/memory.md),
  [Skills](../tools/skills.md), [Workspace](../tools/workspace.md),
  [HTTP and Caido](../tools/http-caido.md), [Scanners](../tools/scanners.md).
- Audit-managed artifacts: [Audits](../audits/audits.md) and
  [Review and reports](../audits/review-and-reports.md).
- Transaction conventions: [Persistence](../platform/persistence.md).

## Concepts

Terms are defined once in the [glossary](../glossary.md).

| Term | Meaning here |
| --- | --- |
| ArtifactStore | The one physical artifact store of Contractor. |
| Scope | The structural context of a store operation: `UserScope`, `ProjectScope`, `AuditScope` or `RunScope`. |
| RunArtifactSpace | The RunScope of one WorkflowRun, seen as the shared data plane of its Stages. |
| ArtifactRef | The public artifact address `(namespace, name, revision?)`. |
| Binding | The logical, mutable `(scope, namespace, name)` entry that points at one current immutable version. |
| Revision | An opaque token that selects one exact retained binding revision. |
| Namespace | The first component of artifact addressing and the fixed scope of domain tools. |
| Stage Agent Namespace | The Namespace resolved for one Stage Agent from its Stage binding. |
| Fork | A new independent binding with a lineage edge to an exact source version. |
| Publication | A controlled fork of an exact version into UserScope or ProjectScope. Automatic output publication is create-only. Explicit document adoption checks the reviewed Project revision (ART-R99). |
| Write fence | The Server-side rejection of an allocation's Artifact writes once its StageExecution enters `finalizing` or `aborting`. |
| Allocation grant | The Server-side record that authorizes one Runtime Agent process to use the private Artifact API for one allocation. |
| Frozen binding | A binding that can no longer advance: for example a Run `outputs` binding once the Run is terminal (manual continuation of an eligible failed Run unfreezes it without changing its revision, ART-R97), or a private AuditScope document, which is created frozen ([Review and reports](../audits/review-and-reports.md)). |

## Model

### Scopes

| Scope | What it holds |
| --- | --- |
| `UserScope(user_id)` | The user's durable artifact library. |
| `ProjectScope(project_id)` | The owner's long-lived reusable workspace for one [Project](projects.md). |
| `AuditScope(audit_id)` | Frozen selected inputs, accepted Run outputs, retained evidence, reports and exports for the owning Audit (ART-R136–138). |
| `RunScope(run_id)` | The `RunArtifactSpace` of one Workflow Run: durable Stage outputs and the data plane for concurrent Worker collaboration. |

`RunArtifactSpace` is a scoped view of `ArtifactStore`, not another storage
component.

### References and bindings

The public `ArtifactRef` is `(namespace, name, revision?)`. The fully
qualified internal binding key is:

```text
(scope_kind, scope_id, namespace, name)
```

Adding `revision` to that key identifies one exact retained binding revision
and its immutable internal version. ArtifactStore keeps immutable content
versions and one current binding for each fully qualified internal key.

### Namespaces

A Namespace is:

- part of artifact addressing;
- the fixed scope of specialized domain tools;
- unique only within its UserScope, ProjectScope, AuditScope or RunScope;
- not a security boundary against explicitly granted current-Run tools.

Reserved Namespaces and name prefixes:

| Name | Kind | Scope | Holds | Rules |
| --- | --- | --- | --- | --- |
| `inputs` | Namespace | RunScope | Mutable working copies of declared Workflow inputs | ART-R14, ART-R37, ART-R76 |
| `outputs` | Namespace | RunScope | Declared Workflow results, managed by Workflow Scheduler | ART-R14, ART-R90 |
| `skills` | Namespace | RunScope | Exact read-only Agent Skill packages ([Skills](../tools/skills.md)) | ART-R14, ART-R39, ART-R108, ART-R109 |
| `finding-proposals` | Namespace | RunScope | Finding proposals that Server finding intake writes ([Findings](../findings/findings.md)) | ART-R114 |
| `http-exchanges` | Namespace, model-readable | RunScope | Frozen explicitly selected exchanges; trusted allocation publication and Finding intake ([HTP-R150](../tools/http-caido.md)) | ART-R114 |
| `audit-context` | Namespace, model-readable | RunScope | Frozen exact pages and dependencies materialized by the owning Audit | ART-R114 |
| `memory.` | Name prefix | Non-reserved RunScope Namespaces | Memory notes ([Memory](../tools/memory.md)) | ART-R19 to ART-R22 |
| `tool-invocation.` | Name prefix | RunScope | Runtime-owned receipts of model-free tool Workers ([Scanners](../tools/scanners.md)) | ART-R23 |
| `http.body.` | Name prefix | The allocation's logical Namespace | HTTP response bodies ([HTTP and Caido](../tools/http-caido.md)) | ART-R24 |
| `audit-standards` | Namespace | UserScope | Curated Audit standard packages ([Audits](../audits/audits.md)) | ART-R25 |
| `audit-*` | Namespace prefix | ProjectScope | Reserved against every write. Private documents belong to AuditScope ([Review and reports](../audits/review-and-reports.md)) | ART-R26 |

### Version states

```text
uploading -> committed
uploading -> aborted
committed -> expired by its scope's retention policy
```

```mermaid
stateDiagram-v2
    [*] --> uploading
    uploading --> committed
    uploading --> aborted
    committed --> expired: scope retention policy
```

### Storage components

```text
ArtifactStore
  -> ArtifactRegistry
       scopes, immutable versions, logical bindings, CAS, grants, lineage
  -> ArtifactBlobStore
       immutable payload bytes
```

### Scope forks

An ordinary input fork binds an exact source version in a Run and preserves the source.

```text
UserScope(user_id) or ProjectScope(project_id): <source namespace>/<source name>
  -> RunScope(run_id): inputs/<workflow input name>
```

```mermaid
flowchart LR
    subgraph SRC["UserScope or ProjectScope"]
        S["source namespace/name, exact version"]
        K["owner UserScope skills/*"]
    end
    subgraph RUN["RunScope(run_id)"]
        I["inputs/input-slot"]
        W["intermediate Namespaces"]
        SK["skills"]
        O["outputs/output-slot"]
    end
    U["UserScope versionless ref"]
    P["ProjectScope outputs"]
    T["Mutable Project document"]
    A["AuditScope"]
    A -->|"admitted exact material"| I
    S -->|"input fork at Run creation, before the Run is schedulable"| I
    K -->|"Skill fork, Scheduler, same initialization"| SK
    I -->|"exact StageResult revision, output_bind"| O
    W -->|"exact StageResult revision, output_bind"| O
    O -->|"explicit publication, CAS"| U
    O -->|"ordinary Project Run success, create only"| P
    O -->|"explicit document adoption, CAS"| T
    O -->|"accepted Audit output"| A
```

## Requirements

### Store and scopes

**ART-R1.** Contractor has one physical `ArtifactStore`, not separate
User, Project, Audit and Run artifact services; UserScope, ProjectScope,
AuditScope and RunScope are scoped views of it.

**ART-R2.** Every store operation is evaluated in one
authenticated or trusted internal scope.

**ART-R3.** The public API derives the UserScope `user_id` from
authentication rather than accepting an arbitrary scope from the request.
UserScope supports upload, read, list and revision-checked binding updates.

**ART-R4.** The ProjectScope public API derives the owner and
the Project scope from authentication and the Project resource. ProjectScope
allows arbitrary artifacts, and exact selected versions may be forked into
Runs ([Projects](projects.md)).

**ART-R5.** Planner and all allocated Runtime Agents acting as
Workers, across every Stage of one Workflow Run, share that Run's RunScope:
all Stage participants in one Run use the same RunArtifactSpace.

**ART-R6.** A Worker never reads another Worker's sandbox.

### References and names

**ART-R7.** An `ArtifactRef` is `(namespace, name, revision?)`.
Scope comes from the authenticated API, Run/Stage or allocation context; it is
structural context and must not be encoded into any ref field or duplicated in
the ref.

**ART-R8.** An `ArtifactRef` has two explicit modes. A versionless
ref (no `revision`) addresses the current logical binding. A ref with a
non-null `revision` addresses one exact historical binding revision and the
immutable version selected through it.

**ART-R9.** The Server resolves `(scope, namespace, name, revision)`
to one immutable internal version. Blob locations, digests and immutable
storage-version IDs remain internal, except that the authenticated private
allocation metadata DTO exposes an opaque version identity as `contentCacheKey`
under ART-R116. It never exposes a blob digest or location, grants no access,
and is absent from public/shared read/write DTOs, tools, telemetry and exports.

**ART-R10.** A revision is an opaque selection token, not an
authorization credential.

Rationale: one ref model is kept while a Worker cannot select another Run or
UserScope in a tool call.

**ART-R11.** Both `namespace` and `name` are case-sensitive ASCII
identifiers of 1 through 128 characters (LIM-ART-1): the first character is a
letter or digit, followed only by letters, digits, `_`, `-` or `.`
(`[A-Za-z0-9][A-Za-z0-9_.-]{0,127}`). Spaces, non-ASCII characters and control
characters are rejected.

**ART-R12.** Workflow validation, wire DTOs, ArtifactStore and
the public and private APIs enforce the same grammar. Names are never trimmed
or normalized.

Rationale: Workflow inputs can depend on the exact spelling of a name.

**ART-R13.** For display and authoring, `namespace/name` denotes one
`ArtifactRef`; `/` does not create a filesystem or an additional hierarchy.
For example:

```text
inputs/source                 ArtifactRef(namespace="inputs", name="source")
oas/review-report             ArtifactRef(namespace="oas", name="review-report")
outputs/openapi               ArtifactRef(namespace="outputs", name="openapi")
```

### Namespaces and reserved names

**ART-R14.** RunScope reserves three model/data Namespaces:

- `inputs` contains mutable working copies of declared Workflow inputs;
- `outputs` contains declared Workflow results and is managed by Workflow
  Scheduler;
- `skills` contains exact read-only Agent Skill packages pinned and forked by
  Workflow Scheduler ([Skills](../tools/skills.md)).

**ART-R15.** All other RunScope Namespaces hold intermediate
artifacts. They normally use the Stage Agent Namespace selected by the Stage
binding.

**ART-R16.** `inputs`, `outputs` and `skills` cannot be
selected as Stage Agent Namespaces. The names in them are Workflow slot names
or trusted runtime-resource names, not arbitrary Worker-selected paths: only
trusted Server operations create a binding in them, and a Worker can at most
advance an existing `inputs` binding (ART-R37).

**ART-R114.** The purpose-reserved RunScope Namespaces are `inputs`,
`outputs`, `skills`, `finding-proposals`, `audit-context`, `http-exchanges` and
`checkpoints`. A trusted
purpose-specific flow owns each one: none can be a Stage Agent Namespace or a
MemoryTools Namespace, and no Stage result slot or Worker result binds into
one. The Server and the Runtime apply one list and one reserved Memory binding
rule (ART-R19 to ART-R22), pinned by
[`memory-reservation-cases.json`](../../../api/testdata/v1alpha1/memory-reservation-cases.json),
so a binding one side reserves is reserved by the other.

The `finding-proposals` Namespace also holds selected HTTP exchange evidence.
Finding intake creates its frozen binding together with the proposal and receipt;
generic writes cannot supply or change the Server-issued finding association
([FND-R49](../findings/findings.md), [FND-R160](../findings/findings.md)).

The `audit-context` Namespace contains only frozen context produced by the
Audit-owned initializer. Its exact local pages and dependencies are readable
through ordinary Run Artifact tools, with explicit source/retained/consumer
provenance. They are not additional Workflow input mappings. After the complete
closure is ready, its consumer descriptor is forked from this Namespace into
the one declared `inputs/<slot>` binding. This preserves ART-R37 and ART-R80:
generic Run creation does not traverse JSON references or invent input slots.

**ART-R19.** The `memory.` artifact-name prefix is reserved at the
model-visible Toolset layer in every non-reserved RunScope Namespace.
`run-artifacts@1` and every other model-visible artifact-backed Toolset,
including bounded text, source-analysis, OpenAPI and LikeC4 tools, reject a
source or target that resolves to such a binding and filter such bindings from
lists and from any accumulated exact-ref projection, even when the same
AgentTemplate selects MemoryTools. Selecting a domain tool must not become an
alternate route around MemoryTools. An explicitly configured model-free
`memory-snapshot@1` operation exports logical note content under MEM-R100 through
MEM-R103; its ordinary output contains no hidden Memory ref or revision.

**ART-R20.** No StageContext declaration or StageResult can
expose a RunScope binding whose name begins `memory.` in a non-reserved
Namespace.

**ART-R21.** The lower-level allocation-bound private Artifact
API stays domain-neutral: the trusted MemoryTools implementation uses
`memory.` bindings through it without another endpoint, grant kind or Artifact
authorization mode, and their bytes and immutable revisions remain ordinary
ArtifactStore behaviour. Authenticated Run owners and operator diagnostics may
inspect the underlying Artifact metadata and revisions. The note mapping,
bounds, hidden CAS and response-loss reconciliation are owned by
[Memory](../tools/memory.md).

Rationale: this keeps revisions out of model context without adding another
network service or Artifact authorization mode.

**ART-R22.** An ordinary artifact named `memory.*` in a purpose-reserved
Namespace (ART-R114) is governed by that Namespace's own contract and is not a
Memory note.

**ART-R23.** The `tool-invocation.` name prefix in RunScope is
reserved for the Runtime-owned receipts of model-free tool Workers
([Scanners](../tools/scanners.md)); bindings with that prefix cannot be
declared as Stage result or Workflow output targets.

**ART-R24.** HTTP response-body bindings use the reserved
`http.body.` name prefix ([HTTP and Caido](../tools/http-caido.md)): generic
model-visible Artifact tools neither list nor read or write them. This is a
Toolset authority boundary, not a new Artifact API or storage class; the
private paged listing applies the same rule in storage (ART-R47).

**ART-R25.** The UserScope Namespace `audit-standards` is
reserved for curated Audit standard packages. Generic Artifact APIs cannot
write it or read or list raw package bytes; only the trusted catalog seed path
can create a binding. The reservation is this exact Namespace, not a prefix: a
Namespace that only begins with it, such as `audit-standards-notes`, is an
ordinary UserScope Namespace that the owner can write, read and list. The
public UserScope list hides the reserved Namespace in storage before keyset
pagination, together with any caller `excludeNamespace` (ART-R71). The catalog
rules are owned by [Audits](../audits/audits.md).

**ART-R26.** The Server reserves the `audit-*` Project namespace prefix.
ProjectScope creation, replacement and forks into the prefix are forbidden,
including frozen writes by trusted callers. PostgreSQL rejects the binding.
Generic Project list, read, metadata, version, lineage and mutation routes
exclude the reserved prefix. Owner uploads use non-reserved namespaces.
Private Audit documents, staging, acceptance and recovery belong to
[Review and reports](../audits/review-and-reports.md).

**ART-R115.** The generic Project list uses the partial listing index
outside the reserved prefix. A page reads no private Audit documents
regardless of the number held by each Audit.
Without an explicit namespace filter, it also hides migration archives under
`historical-*`, before the page limit through a
matching partial index. Selecting an archive namespace explicitly lists it;
ordinary owner-authorized exact reads remain available. This presentation
filter grants no mutation or deletion authority. Existing Run technical details
continue to list that Run's artifacts through the ordinary Run endpoint.

Rationale: a key range on the primary key cannot replace the prefix filter.
In a linguistic database collation such as `en_US` punctuation is ignored at
the first comparison level, so `audit-` names interleave with names such as
`audit0`; a `LIKE` predicate matches characters whatever the collation.

### Stage Agent Namespaces

**ART-R27.** Workflow Scheduler resolves each Stage Agent's
Namespace from its Stage binding ([Workflows](../configuration/workflows.md))
before allocation: an explicit `namespace` wins; otherwise the logical Agent
name is used. The result travels in AllocationSpec and is fixed when Worker
tools are constructed. A binding can also pin `memoryNamespace` for the
MemoryTools wrapper alone ([MEM-R8](../tools/memory.md)).

**ART-R28.** Namespace is not a model-selected argument of domain
tools.

**ART-R29.** Specialized namespace-bound toolsets must resolve to
unique ordinary Namespaces within one Stage. Explicit Memory bindings may
share the same notebook (MEM-R12). A later or different Stage may assign the
same Namespace to another Agent and continue that data scope.

**ART-R30.** There is no Namespace-wide writer lock: different artifact
names are independent, while conflicting writes by authorized participants to
the same logical binding use compare-and-swap. Whether multiple Stages of one
Run execute concurrently is a [Scheduler](../execution/scheduler.md) decision
and is not required by this contract.

### Tool authority

**ART-R31.** An AgentTemplate may explicitly select two kinds of
model-visible artifact tools:

1. the exact domain tools selected from AgentTemplate Toolsets and fixed to its
   resolved Namespace, for example selected members of
   `openapi_tools(namespace)` or the purpose-specific `memory-tools@1` wrapper
   ([Memory](../tools/memory.md));
2. selected members of the built-in current-Run Artifact Toolset
   `run-artifacts@1`, which exports exactly `list_artifacts`, `read_artifact`,
   `write_artifact` and `write_directory_artifact`.

`write_artifact(namespace, name, source_path, media_type)` publishes the bytes
of one existing file. For a sandbox path `/workspace/out/Main.lean`, pass
`source_path="out/Main.lean"`. Model-authored text uses `write_text_artifact`.

`write_directory_artifact(name, source_path)` saves one directory's contents
as one `application/zip` artifact under the Worker's assigned Namespace.
[WSP-R187](../tools/workspace.md#WSP-R187) defines the source and packaging.
The model supplies only a name and a directory path and receives only `name`,
`revision`, `mediaType` and `size`. Runtime keeps the full observed exact ref
for result assembly. The model never chooses a storage scope.

For example, select `write_directory_artifact` explicitly for Worker `builder`
and call `write_directory_artifact(name="bundle", source_path="out")`.
A Stage can declare `bundle` from `{namespace: builder, name: bundle}` with
`mediaTypes: [application/zip]` and map it with `workflowOutputs: {bundle: bundle}`.
A matching Workflow output `bundle: {required: true, mediaTypes: [application/zip]}`
retains an ordinary Run result. Neither workspace writer publishes to a Project.

Both workspace writers accept only relative paths through the workspace owner.
Reject inline content, encoded bytes, missing workspace, unavailable sources and
undeclared arguments before publication. Apply destination authority and CAS
under ART-R35, ART-R37 and ART-R58. Reconcile lost replies with the captured
bytes and original precondition without rereading the workspace.
Writers describe portable binding names and any supplied media type format.
After the visibility check, invalid destination names, namespaces or media
types return `tool_input_invalid` with a field-specific hint before any source
read, write reservation or publication. Hints contain no supplied values.

**ART-R32.** No generic Artifact tool is injected implicitly: an
AgentTemplate must select `run-artifacts@1` and list each operation it wants
the model to see ([Toolsets](../tools/toolsets.md)). Selecting only
`list_artifacts` and `read_artifact` exposes a model-visible read-only
interface; omitting `run-artifacts@1` exposes none of the generic operations.

**ART-R33.** A domain Toolset implementation may use the
allocation-bound private Artifact client internally, within its own registered
contract, without exposing the generic `run-artifacts@1` operations.

**ART-R34.** There are no separate `read_any_artifact` aliases. The
authority is evident in the explicitly selected generic tool, its explicit ref
and the allocation grant.

**ART-R35.** Tool selection and Artifact authorization are
independent checks. Selecting `write_artifact` only constructs and exposes that
model tool; it never broadens the Server-side allocation grant, bypasses the
`outputs` Namespace reservation or crosses the write fence (ART-R86).
Conversely, a grant never causes an unselected tool to be constructed or
exposed.

**ART-R36.** The generic tools deliberately have broader read
authority inside the current Run, except for the purpose-reserved `skills`
Namespace and the `memory.` and `http.body.` names.

**ART-R37.** The baseline allocation write grant permits `inputs`
and non-reserved Namespaces, so Workers can modify their working input copies
and intermediate artifacts. In `inputs` it permits only a CAS update
(`expected_revision`) of an existing binding: a typed create-only write
(`expected_revision=None`) there is rejected with
`artifact_access_denied` (gRPC `PermissionDenied`, `retryable` false), whether or not the name
exists, and creates nothing. Every `inputs` binding is therefore a declared
Workflow input forked by the trusted Run-creation operation (ART-R76). It
denies writes to `outputs` and `skills`, whose bindings are created only by
trusted Scheduler operations.

Rationale: a Worker-created `inputs/<name>` would appear among the Run's
inputs as if the Run had been started with it, including an optional input
that was absent at creation (ART-R78). Denying every Worker write to `inputs`
would remove the working copies ART-R77 promises, and checking a created name
against the Workflow's input slots would put the Workflow snapshot on the
allocation write path while still letting a Worker supply an absent optional
input. Reopen this only if a Workflow needs an input-like binding during the
Run that neither an ordinary Stage Namespace with a context mapping nor a new
trusted Server operation can provide.

**ART-R107.** Workers may read declared outputs produced by earlier accepted
Stages.

**ART-R38.** Baseline generic Worker grants never cross a Run. Generic model
tools see Project/Audit artifacts only through exact versions forked into RunScope
`inputs`. A trusted domain adapter may additionally read a concrete Project binding
under an explicit allocation read target (ART-R135); this grants no listing, write
or arbitrary Project authority
([Review and reports](../audits/review-and-reports.md)).

**ART-R39.** RunScope `skills` bindings are exact forks from the
Run owner's UserScope created only by Scheduler. The trusted Runtime loader may
read exact package refs through its allocation-bound private client, and
allocations read `skills` only through this trusted Skill loading. Package
validation, the owner-UserScope fork and ADK access are owned by
[Skills](../tools/skills.md).

**ART-R108.** The private allocation Artifact API rejects every write to
`skills`.

**ART-R109.** `run-artifacts@1` filters the `skills` Namespace from
model-visible list, read and write operations.

**ART-R110.** Authenticated Run-owner inspection of the exact metadata, lineage
and bytes of `skills` bindings through public Artifact routes remains ordinary
public Artifact behaviour and is not model authority.

### Private Artifact API

**ART-R40.** The Server's private Artifact API authenticates
the Runtime Agent through mTLS, binds each request to its active allocation and
that allocation's RunScope or explicit Project read target (ART-R135), enforces
the selected scope boundary, reserved-Namespace policy, grants, byte limits and
write preconditions, and streams bytes.

**ART-R41.** An allocated Runtime Agent uses the private
Artifact API with its existing mTLS identity and active allocation ID; it
receives no Artifact Registry, database, S3 or other blob-backend credential.

**ART-R42.** The allocation grant records the
certificate-derived Runtime Agent principal and its process `instance_id`
beside `allocation_id`, and each request must match all three. Another
otherwise valid CA-signed Runtime Agent certificate cannot borrow an allocation
ID. The principal has no broader scope or role: the check only proves that the
caller is the process to which Control Plane issued the grant
([Control Plane](../execution/control-plane.md)).

**ART-R43.** Every private Artifact RPC requires one bounded
`x-contractor-allocation-id` and `x-contractor-runtime-instance-id` metadata
value. The Server matches both against the actual verified mTLS principal and
allocation grant before decoding a request (CTL-R176, CTL-R177).

**ART-R44.** The allocation ID is the only
caller-selected scope authority of the private API: neither URL nor body accepts
a Run, User or Project scope ID. The optional relation `scope=project` is resolved
by the Server through the current allocation's durable Run, under ART-R135.
Neither the public nor the private interface lets
its caller supply an arbitrary scope ID.

**ART-R45.** The private `Artifact.Write` stream has one initial typed
header with a portable, versionless ArtifactRef, media type and declared size.
Exactly one precondition is required: `create_only=true` or a nonblank opaque
`expected_revision`. Missing/false create, empty expected revision and invalid
names/media type are `InvalidArgument` / `invalid_request` before payload
buffering or storage. Verified allocation authority precedes header decoding;
the write fence is checked again at the existing publication boundary.
CTL-R177 owns stream ordering, size, EOF and cancellation semantics.

**ART-R46.** Private reads and writes return the resolved exact ArtifactRef in
typed metadata. A successful write returns its committed revision once, without
an HTTP entity tag. Public reads/writes keep their public ETag contract.

**ART-R47.** The allocation `ListArtifacts` RPC
always requires an integer `limit` in `1..256` (LIM-ART-3) and has two forms;
there is no unbounded listing.

- The paged form takes an optional `namespace` and an optional opaque
  `cursor` (LIM-ART-5). It returns at most `limit` versionless refs of the
  model-visible bindings in namespace and name order, and a `nextCursor` when
  more follow. Storage excludes the model-hidden bindings before the limit:
  the `skills` Namespace, and names starting with
  `memory.` or `http.body.` outside `inputs` and `outputs` (ART-R19,
  ART-R24, ART-R109). A page is therefore never shortened by filtering: every
  page but the last holds exactly `limit` refs. The response size is bounded by
  `limit`, independent of how many bindings the Run holds.
- Trusted adapters may instead supply all three of `namespace`, `namePrefix`
  and `limit`, without a `cursor`. This form requires non-empty portable ASCII
  namespace and prefix components, applies a literal case-sensitive name
  prefix in storage, and returns at most `limit` versionless refs ordered by
  name, without the model-visibility exclusion and without `nextCursor`.
  Underscores are literal, not SQL wildcards.
- `Artifact.ReadPrefixBatch` accepts this same trusted, cursor-free prefix
  query for the current Run. It returns those bindings with their exact
  current metadata and payloads, ordered by strictly increasing binding name.
  The store enforces the aggregate Artifact payload byte limit before payload
  retrieval. One transfer permit covers the entire request through transmission.
  The receiver checks the declared count, selection, ordering, exact revisions,
  per-item and aggregate budgets, frame sequence and successful EOF before
  publishing the batch. An interrupted or malformed batch has no partial result.
  There is no Project selector or domain-specific interpretation of payloads.

Missing or unpaired fields, unknown fields and invalid values are rejected
with `invalid_request`.

**ART-R48.** The cursor names the last binding of the previous page and is
bound to the `namespace` filter: a cursor positioned in another Namespace is
rejected for a filtered listing. It carries no authority, because the
allocation still selects the RunScope. Every binding that exists for the whole
traversal is returned exactly once; one created or deleted meanwhile may or
may not appear (FAIL-ART-7). The `namePrefix` form is a bounded query, not an
assertion that the result is complete: quota-aware callers request one extra
row to detect overflow. Run system Namespaces remain hidden in both forms, and
neither adds a scope selector.

Rationale: the Runtime rejects list responses over 1 MiB, and a Run with
thousands of HTTP response bodies would otherwise fail every model listing
even though the model may see none of them.

Accepted cost: a page is one primary-key range scan from the cursor, and the
hidden bindings it passes over are filtered rather than skipped by index, so
the rows one page reads are bounded by the Run's (or the filtered Namespace's)
bindings after the cursor, not by `limit`; the Run revision limit (LIM-ART-6,
ART-R118) bounds those bindings. A test pages 15,000 hidden and 7,000 visible
bindings through the Server and the Runtime. If listing latency is measured
to grow with Run size, skip hidden name ranges in the index.

**ART-R116.** The allocation `ReadArtifactMetadata` RPC,
with the same optional `revision` and the same allocation, Namespace and
grant checks as the raw read, returns the separate private
`ArtifactMetadataResult`: required `apiVersion`, exact `artifact`, `mediaType`,
`size` and `contentCacheKey`, without reading or sending the payload. The key
is an opaque case-sensitive ASCII token (LIM-ART-12), stable for the resolved
immutable version and identical across its frozen fork bindings. Independent
versions may use different keys even for equal bytes. Both readers reject
missing, unknown and invalid domain members strictly; named JSON documents
also reject duplicate keys. Native fields follow protobuf wire semantics.
There is no legacy response shape. Metadata alone is not a content observation. A verified cache
hit records the consuming allocation's exact binding ref, like a payload read.
The key grants no authority and only the eligible Runtime archive callers may
reuse bytes under [RTA-R119](../execution/runtime-agent.md).

**ART-R120.** The private allocation Artifact interface consists only of
its named gRPC methods: list, metadata and authority-only operations in
CTL-R176, payload read/write and finding submission in CTL-R177. Replaced private
HTTP routes are absent; no HTTP `HEAD` or alternate HTTP binding reads storage.
Unknown RPC methods are `Unimplemented`. Public routes retain API-R111.

**ART-R117.** The common reader `read_artifact` returns bounded UTF-8 text or
an admitted native image. It first resolves a ref through the metadata read
(ART-R116), unless its exact revision is already cached. Unless native image
delivery below is admitted, a binary format is refused before any payload is
downloaded: the top-level types `image` (except
`image/svg+xml`), `audio`, `video`, `font` and `model`, and the `application`
archive and document subtypes `zip`, `x-zip-compressed`, any `+zip` suffix,
`gzip`, `x-gzip`, `x-tar`, `x-7z-compressed`, `x-bzip2`, `x-xz`, `zstd`,
`java-archive`, `pdf` and `wasm`. Any other media type, including
`application/octet-stream`, is downloaded once per exact revision and refused
when it is not valid UTF-8. The allocation keeps one downloaded revision of
at most LIM-ART-4, so paging it, or reading a versionless ref whose current
revision it holds, downloads nothing again. Alongside the revision it keeps
what it derived from the payload once, off the event loop: whether the
payload is valid UTF-8 and a line index that
counts the line starts before every 4,096-byte block. The index size follows from the
payload size alone, so the cache never retains more than LIM-ART-7 whatever
the lines or characters, and it never retains decoded text: a page finds its
first line by scanning at most one block and decodes only its own window of
at most 128 KiB. Concurrent first reads of one revision share one derivation.
A cancelled derivation is joined before the cache can be cleared or replaced,
and its result is discarded. Replacing the cached revision or closing a
reader discards the derived state with the payload. A read served from the
cache records its exact revision for invocation provenance like a download.

Rationale: keeping decoded text would retain up to four times the payload
(Python stores a mostly ASCII text that contains one astral character in four
bytes per character), and one eight-byte offset per line up to eight times
the payload of a text made of line breaks. Line breaks are the bytes `\r` and `\n`, which
never occur inside a multi-byte UTF-8 character, so byte offsets give the
same line numbers as the decoded text. Both readers accept a 1-based line `offset` (default 1),
a `limit` (1 through 400 lines, default 200) and optional `line_offset`
(UTF-8 byte position within that line, default 0). Require actual integers.
Return exact metadata, `text`, `startLine`, `endLine`, `totalLines`,
`truncated`, `partialLine`, `nextOffset` and `nextLineOffset`. The two next
positions are null at end. Otherwise resume with `offset=nextOffset` and,
for a split line, `line_offset=nextLineOffset`. The caller may change the limit.
No encoded payload appears in the text response.
`text-artifacts@1` exposes `write_text_artifact` and the fixed report operation
in ART-R149 for text authoring. Its optional interpretation and research tools follow ART-R150 through ART-R154. Every text write replaces the whole artifact.
Before publication, `write_text_artifact` parses `application/json` and `+json`
media types using the existing strict JSON decoder (duplicate keys and
nonstandard constants are rejected). Parsing is off the event loop, within the
existing 1 MiB encoded text bound, and joined on cancellation. Invalid JSON
returns a safe tool-input error before write admission, preserving the last
accepted version; corrected complete bytes use the ordinary CAS/receipt path.
The existing finding-analysis domain validator keeps its stronger rules.
This authoring check does not validate domain schemas or semantic completeness;
raw artifact storage and observation producers still accept arbitrary evidence.
Reopen this if a reader needs
character rather than byte positions inside a line.

Native images are single-frame PNG or JPEG, selected by canonical media type
and verified by the owning Runtime decoder. Image delivery requires confirmed
`supportsImages` ([TPL-R120](../configuration/agent-templates.md)); unconfirmed or
text-only routes and unsupported image formats return exact authorized metadata
with `imageDelivery: unavailable` and a bounded reason, before downloading bytes.
Denied metadata reads never expose a ref or content. SVG retains its ordinary
UTF-8 text path and is not rasterized. Non-default line-window arguments are
invalid for native images. Runtime rejects invalid, truncated, multi-frame or
media-mismatched payloads and enforces LIM-ART-15/LIM-ART-16 before expensive
work. Payload transfer has the image byte bound; one off-loop decode runs at a
time per allocation and cancellation joins it before releasing admission.

An admitted result contains the exact ref, media type, source size, dimensions
and `imageDelivery: inline`, plus an ADK native image part. Encoded bytes never
enter the model-readable text or metadata. The configured Gateway receives a
native image part associated with the tool call; no private remote image URL is
created. Image attachments are transient: history seals and compaction archives
retain metadata and exact refs with `imageDelivery: reread_required`. Re-reading
that exact ref restores the image even after the binding head changes. The exact
Artifact owner retains source bytes and ordinary authorization/retention.

### Versions, reads and writes

**ART-R49.** Artifact content is immutable; only its logical current
binding changes.

**ART-R50.** Only a complete committed payload is readable.

**ART-R51.** A successful RunScope commit is immediately visible to
all authorized participants of the Run. StageResult acceptance is therefore not
a general artifact visibility event; only its optional binding into the
reserved `outputs` Namespace is Scheduler-controlled.

**ART-R52.** `list_artifacts` returns versionless refs one page at a time,
with the `nextCursor` of the paged private listing (ART-R47).

**ART-R53.** Reading a versionless ref resolves the current
committed binding and returns the exact versioned ref that was read. Reading a
versioned ref returns that exact historical revision and never falls forward to
the current or a newer binding.

**ART-R111.** In the ArtifactRegistry, `resolve(binding, None)` resolves the
current binding; supplying a revision resolves only that retained historical
binding revision and never substitutes another version.

**ART-R54.** `ArtifactReadResult` and `ArtifactWriteResult`
always contain a versioned ref plus the binding and revision timestamps.

**ART-R55.** ArtifactStore assigns both timestamps from its
authoritative database clock. `binding_created_at` is fixed when the logical
`(scope, namespace, name)` binding is first created. `revision_created_at`
identifies when the exact returned binding revision was committed and advances
on update. They are metadata, not part of ArtifactRef identity or of the
caller-supplied payload.

**ART-R56.** Private payload read headers and write receipts carry
`bindingCreatedAt` and `revisionCreatedAt` as strict RFC 3339 UTC strings with
nanosecond-capable precision and canonical `Z`. Trusted clients expose these
as result metadata to wrappers without changing ArtifactRef or exposing them
as model arguments. They are not caller-selected payload fields.

Rationale: purpose-specific wrappers such as MemoryTools can project stable
creation and update order without trusting a Runtime Agent clock or adding
another endpoint ([Memory](../tools/memory.md)).

**ART-R57.** The target `ref` passed to `write_artifact` must be
versionless. A versioned write target is invalid, because `ref.revision` and
`expected_revision` would have conflicting meanings.

**ART-R58.** CAS is a separate, explicit write precondition:
`expected_revision=None` is create-only, while updating an existing binding
requires the opaque revision returned by a read or write.

**ART-R59.** A stale expected revision returns `ArtifactConflict`
(FAIL-ART-1). Same-binding conflicts are returned to the caller;
infrastructure never silently overwrites or semantically merges the winner.
A write to a frozen binding instead returns `artifact_frozen` (HTTP 409,
`retryable` false) on the public and private Artifact APIs, whatever its
precondition: a frozen binding never advances, so neither a re-read nor a
retry can make the write succeed.

**ART-R60.** CAS is also the response-loss contract. If a create
or update committed but its response was lost, repeating the already-consumed
`If-None-Match: *` or `If-Match: <old revision>` fails with `ArtifactConflict`
and creates no new version. The caller reconciles through a current or exact
read; the Server does not guess whether a different payload under the same
stale precondition was an intended replay (FAIL-ART-1).

**ART-R61.** Concurrent first writes to the same scope, and
concurrent writes of identical content to different bindings, must both observe
the committed scope or blob after a uniqueness wait rather than return a false
CAS conflict (FAIL-ART-5).

**ART-R118.** One RunScope holds at most 50,000 binding revisions outside the
Scheduler-managed `outputs` Namespace (LIM-ART-6). The Run's bindings,
retained revisions, candidate versions and owned lineage edges all hang off
these revisions, so the limit bounds them too. PostgreSQL counts every
inserted revision against its RunScope under the scope row lock, whichever
write path inserts it, so concurrent writers of one Run cannot exceed the
limit together. A write that would exceed it stores nothing and returns
`artifact_limit_exceeded` (HTTP 409, `retryable` false) on the private
Artifact API; revisions are never given back while the Run exists, so no
retry can succeed (FAIL-ART-1). The Scheduler's `outputs` revisions do not
count, so a Run that used up its limit still binds its declared outputs.
MemoryTools report the exhausted limit as `memory_namespace_full`
([Memory](../tools/memory.md)).

Rationale: Run deletion purges the whole RunScope in one transaction
(DEL-R22); without a bound on the Run, a large enough Run could never be
deleted within the purge budget.

**ART-R121.** Trusted Server callers read or describe exact revisions in
batches of at most 32 references per statement (LIM-ART-8), in request
order. A batched read returns the payloads, which together stay within the
generic payload limit (LIM-ART-4); a description returns each revision's
digest, media type and size without reading its payload, for a caller that
needs only the exact descriptor. A reference without a revision or with an
invalid name is rejected before any read, a revision the scope does not hold
fails the whole batch as not found, and a stored descriptor that fails
validation is an integrity failure. Any other failure, such as a database
error or cancellation, leaves every reference unverified, so the caller must
not treat it as an invalid reference. A description does not verify the
payload bytes; every payload read verifies them against the digest wherever
they are read later.

How long an old revision remains resolvable to its immutable internal version
is owned by [Retention and deletion](retention-and-deletion.md).

### Retained history

**ART-R122.** Every logical binding, identified by scope kind, scope ID,
Namespace and name, has its own bounded retained history in every
UserScope, ProjectScope, AuditScope and RunScope. The policy applies automatically,
without registration and without branches on name, Namespace, media type or
producer. A fork target or a separately named binding has its own budget;
there is no aggregate budget per scope, Project, User, Audit or Run, and a later
write to the same identity never resets the history it retains.

**ART-R123.** One binding retains at most 2,000 revisions and 1 GiB of full
encoded bytes (LIM-ART-9). Its current revision and every protected revision
count. Each retained revision is charged its full encoded size, even when
versions or blobs are shared with other revisions. A Server configuration
may raise both limits up to the hard ceilings of 20,000 revisions and 8 GiB.
A failed CAS, a rejected write and a keyed receipt replay add no charge.
This bound is separate from the lifetime insert limit of a RunScope
(ART-R118): removing history never gives inserted revisions back.

**ART-R124.** A write admits the binding's post-publication state. If that
state would exceed a limit, it removes the oldest unprotected historical
revisions, ordered by immutable creation time and then revision, in the
publication transaction. The new current revision and every revision an
independent exact-reference holder protects are never removed. Once the write
advances the pointer, the former current is historical and may be removed in
that same transaction if no other holder protects it. Until commit, other
readers still see the prior current. Which holders protect a revision, and
which references are only provenance, is owned by
[Retention and deletion](retention-and-deletion.md#automatic-history-retention).
A failed publication rolls back its pointer, holds, accounting and removals;
the separately committed maintenance pass in ART-R127 is the explicit exception.

**ART-R125.** One database transaction examines at most 64 history
candidates and removes at most 64 revisions across every binding it admits,
and loads no payload (LIM-ART-10). The versions and blobs that the removed
revisions leave unreferenced are reclaimed in the same pass, at most 64
candidates and 64 MiB of encoded payload per pass (LIM-ART-11).

**ART-R126.** When the post-publication current and independently protected
revisions alone exceed the limit, the write fails with
`artifact_history_protected` (HTTP 409, `retryable` false). Nothing changes;
only the release of a protecting reference or a higher configured limit lets
the same write succeed, so no caller retries it automatically.

**ART-R127.** When admitting a write needs more removals than one
transaction may make, the write stores nothing and fails with
`artifact_history_maintenance_pending` (HTTP 503, `retryable` true) and a
`Retry-After` of one second. Before it answers, the store commits one bounded
maintenance pass for that binding alone, which removes its oldest
unprotected history and never its current revision; that committed removal
stands although the write failed. A later attempt continues with the oldest
unprotected revision left. At most three attempts fit the original operation
deadline. There is no queue, sweep or background worker.

### Payloads and media types

**ART-R62.** One resolved, versioned ref identifies one payload with
one media type. Contractor has no compound artifact or `parts[]` contract;
multi-file output is an archive or a manifest that names exact versioned refs.

**ART-R63.** `ArtifactPayload.media_type` is normalized and stored
with every immutable artifact version as a canonical lowercase `type/subtype`
without parameters, each part an RFC 6838 restricted name (a letter or digit
followed by letters, digits and `!#$&^_.+-`), at most 255 characters in total
(LIM-ART-2). The API rejects invalid or parameterized values. The artifact
store, Audit packages, schemas, Runtime and UI share
[these cases](../../../api/testdata/v1alpha1/media-type-cases.json).

**ART-R64.** Workflow input, Stage-result and Workflow-output slot
validation uses the stored media type and the strict slot matching rules owned
by [Workflows](../configuration/workflows.md).

**ART-R65.** The generic Artifact payload limit is LIM-ART-4, owned by the
Server and delivered to Runtime at startup (CTL-R171), enforced by the public and private APIs,
clients and persistence. Source archive uploads, including source ZIPs, may use
the full generic limit.

**ART-R66.** Specialized package and tool limits remain
independent of the generic payload limit: raising the transport limit does not
raise Skill or Audit package budgets, model disclosure (model-context) limits
or workspace expansion limits.

**ART-R67.** ArtifactStore and its APIs do not interpret
domain artifact semantics. The generic Artifact API enforces bytes, CAS, owner
isolation and immutable history but does not infer, for example, that an
artifact is a Skill ([Skills](../tools/skills.md)).

**ART-R68.** A source tree, repository archive, OpenAPI document
or other domain input is an ordinary artifact selected for a declared slot.
Generic digest, streaming, retention and size behaviour belongs to
ArtifactStore; safe unpacking or interpretation belongs to the selected Worker
tools and sandbox policy.

### Artifact API clients

**ART-R69.** The same contract backs the User and Project
Artifact APIs, Run clients and trusted Scheduler operations, but scope binding
and grants differ: a public user client is bound to its authenticated
UserScope, a Project client is owner-bound to one ProjectScope, and a Worker
client is bound to the RunScope in its allocation. The Project Artifact routes
and their scope binding are owned by [Projects](projects.md).

**ART-R70.** In the public Artifact API, create uses
`If-None-Match: *` and update uses the strong current revision ETag; the
response contains the new exact `ArtifactRef`. The `If-Match` value is one
plain double-quoted revision in the public `Revision` grammar (API-R70,
LIM-API-19), the same grammar as the `revision` query parameter. A malformed,
escaped or otherwise quoted value is `400 invalid_request` before the store is
read, never a CAS conflict. The Git import routes use the same headers
(GIT-R84).

**ART-R71.** The public UserScope Artifact list accepts an exact
`namespace` filter and an `excludeNamespace` exclusion. The Server evaluates
the exclusion before keyset pagination, so a page cannot become short or
incorrectly claim completion after browser-side filtering. The exact
`namespace` filter and the exclusion are part of the cursor identity. The UI
routes that use them are owned by [UI](../ui/ui.md).

**ART-R72.** Only purpose-specific trusted Server operations may
perform a controlled source-to-RunScope or Run-to-ProjectScope fork,
including selected Run-to-Audit output collection, Audit-to-child-Run inputs,
explicit Audit-to-owning-Project material publication, Workflow input and output forks ([Projects](projects.md)) and Agent
Skill forks ([Skills](../tools/skills.md)). There is no generic client
operation that accepts arbitrary source and target scopes.

**ART-R73.** Workflow Scheduler uses an internal
ArtifactStore capability to verify exact versions, fork UserScope inputs into
RunScope and bind accepted versions into `outputs`. The User Artifact API
exposes a separate, purpose-specific publication operation for an authorized
Run output.

### Workflow input forks

**ART-R74.** At Run creation, the caller supplies bindings only for declared
Workflow input slots ([Workflows](../configuration/workflows.md)), as
`ArtifactRef` values in the source scope selected by the endpoint: a
standalone Run selects from the caller's authenticated UserScope, and a Project
Run selects from its owner-authorized ProjectScope, with the explicit owner
rulepack exception in [PRJ-R29](projects.md) and [WFL-R88](../configuration/workflows.md).

**ART-R75.** A versionless input selects the binding current at
Run creation and is resolved to that exact revision; a versioned input
explicitly selects that retained historical revision directly.

**ART-R76.** Before the Run becomes schedulable, and so before the
first Stage is selected, the trusted Run-creation operation records the exact
source version and scope of every supplied input, validates its media type against the
Workflow input slot, then forks it to
`RunScope(run_id): inputs/<workflow input name>`. For a standalone Run that
operation is Workflow Scheduler; for a Project Run it is the Project endpoint,
after verifying ownership ([Projects](projects.md)). In the same
initialization boundary the optional Nuclei `sourceScope: user` rulepack uses the
authenticated owner UserScope even for a Project Run (SCN-R238), and Scheduler
pins and forks every selected Agent Skill
into `skills` ([Skills](../tools/skills.md)).

**ART-R77.** A fork creates an independent target binding and a
lineage edge to the exact source version. It may initially reuse the same
immutable blob; copying bytes is not required. The first or any later Run write
creates a new immutable version and advances only the Run binding through CAS;
Run mutations never mutate the source binding.

**ART-R78.** The initialization of all required inputs is atomic
from the execution model's point of view: no Stage is selected until every fork
succeeds and its exact source version is recorded. Optional missing inputs
remain absent. A failed initialization leaves no runnable partial
RunArtifactSpace (FAIL-ART-2).

**ART-R79.** Recovery retries the recorded exact source versions;
it never re-resolves a newer current source binding, in UserScope or
ProjectScope, for the same Run (FAIL-ART-2).

**ART-R80.** Run creation forks each declared input as one ordinary
artifact through this mechanism. It does not follow refs inside a payload,
such as the JSON refs of a findings collection ZIP, and has no
collection-specific recursive input handling
([Findings](../findings/findings.md)).

### Stage context artifacts

**ART-R81.** When creating each StageExecution, before
requesting any allocation, Scheduler resolves every present context binding to
its exact current revision, which must resolve to a retained version, and
records that version in the durable StageContext. It records explicit absence
for each missing optional binding. The Planner receives that alias with a
nil ref. A Server operation receives only present inputs ([SCH-R15](../execution/scheduler.md)).
A missing required binding prevents both paths from starting. The abort path and its
`context_artifact_missing` StageTermination are owned by
[Scheduler](../execution/scheduler.md).

**ART-R82.** Writes during a StageExecution may advance
logical bindings but cannot change the exact refs already present in its
StageContext. Snapshot and retry semantics are owned by
[Scheduler](../execution/scheduler.md).

**ART-R83.** `context.artifacts` is data dependency and
provenance, not an authorization allowlist: Worker access remains governed by
the allocation-bound RunScope tools and grants of this document.
[WFL-R101](../configuration/workflows.md) restricts those tools at
construction. Generic Artifact access remains unchanged in other Stages.

### Stage results and the write fence

**ART-R84.** Every ArtifactRef in a candidate StageResult must
already contain the revision selected by Planner.

**ART-R85.** When the StageExecution enters `finalizing`,
Workflow Scheduler verifies that each exact `(RunScope, namespace, name,
revision)` exists and resolves to a retained immutable version, validates its
stored media type against the declared result slot, and locks that internal
version for the same transition. It never re-resolves or substitutes the
current binding, even when that binding has advanced since Planner selected the
result; the selected revision need not still be current.

**ART-R86.** When a StageExecution durably enters `finalizing` or
`aborting`, Scheduler establishes a Server-side write fence for every
associated allocation. From that transition onward the private Artifact API
rejects its writes even if a Worker or A2A Task has not yet stopped
(FAIL-ART-3). Waiting until allocation release is not a conforming
write-revocation boundary; the fence is independent of Worker shutdown and
allocation release.

**ART-R87.** Fence establishment is serialized with the
complete Artifact mutation, not merely with grant lookup: when the fence
operation returns, no earlier authorized write may commit afterward
(FAIL-ART-3).

**ART-R88.** After the transition to `finalizing`, neither
Planner nor Worker may change the semantic result or its referenced artifact
versions. Worker finalization cannot mutate artifacts.

### Workflow outputs

**ART-R89.** Declared Run outputs are Scheduler-managed
bindings in `outputs` to accepted versions, created only through the Stage's
explicit `workflowOutputs` mapping ([Workflows](../configuration/workflows.md)).
There is no implicit output mapping based on artifact Namespace, name, list
position or matching slot names.

**ART-R90.** Scheduler applies the `workflowOutputs` mapping only
for an accepted terminal successful StageResult while the WorkflowRun is still
`running`. In the same database transaction it creates each
`outputs/<workflow output name>` binding, once per Run, at the exact version
already validated for the StageResult, without resolving the source's current
binding again, and validates the destination Workflow output slot. The binding
is a metadata fork inside the same RunScope with lineage edge kind
`output_bind` and does not copy bytes; Scheduler never advances or replaces
it. A mapping that finds the binding already forked by `output_bind` from the
same exact source revision, as a replay of a lost acceptance would, succeeds
without a second revision. A mapping that meets a binding of any other
revision, or whose exact source reference is rejected, such as a revision the
RunScope no longer holds, is a permanent failure: it binds nothing, and the
Run ends through FAIL-SCH-13 with `scheduler_state_invalid`
([SCH-R102](../execution/scheduler.md)) instead of retrying the acceptance. A
failure that leaves the source unverified, such as an unavailable database,
commits nothing and finalization recovery replays the acceptance.

Rationale: no valid Workflow maps one output twice in one Run. Catalog load
rejects a graph in which a Stage maps an output that an earlier successful
Stage on the same path maps ([WFL-R85](../configuration/workflows.md)) and
every `next` cycle ([WFL-R44](../configuration/workflows.md)); `succeeded`
allows only `next` or `succeed` ([WFL-R40](../configuration/workflows.md)), so
a successful Stage never runs again in its Run; a mapping applies only to a
successful StageResult; and manual continuation re-runs only a failed or
interrupted StageExecution ([RUN-R46](../execution/runs.md)), which bound
nothing. Advancing an existing binding under a revision compare-and-set would
serve no reachable case, so the binding stays create-only. A Workflow shape
that can map one output twice in one Run, such as a loop or remapping after
continuation, needs a new decision before it is admitted.

**ART-R91.** If Run cancellation committed first, the StageResult
may still be accepted for audit, but its Workflow-output mapping is not applied
and it cannot create Run output bindings (FAIL-ART-4). Its effect on Workflow
advancement is owned by [Scheduler](../execution/scheduler.md).

**ART-R92.** Accepting the StageResult that causes success,
applying its Workflow-output mapping, freezing all required outputs and
changing the WorkflowRun `running -> succeeded` are one database transaction:
RunStore and ArtifactRegistry participate in the same PostgreSQL transaction
whenever Scheduler accepts a StageResult, applies Workflow output mappings and
possibly makes the WorkflowRun terminal. A storage split must preserve the same
atomic contract rather than exposing a partially mapped terminal Run
(FAIL-ART-6).

**ART-R93.** Once a Run succeeds, all required output bindings
are present and their exact versions are retained in Run provenance (LIFE-ART-2).

**ART-R94.** When a Run instead becomes `failed` or `cancelled`,
any output bindings accepted from earlier Stages are also frozen for audit;
they do not constitute successful Run completion and are not implicitly
published (LIFE-ART-2).

**ART-R95.** Frozen Run outputs are never implicitly
published or overwritten in UserScope; a successful standalone Run does not
implicitly overwrite the user's artifact library.

**ART-R96.** A Run with no Artifact bindings has an empty output
set. Freezing that set is a successful no-op; absence of an Artifact scope row
cannot prevent a terminal WorkflowRun transition.

**ART-R97.** Manual continuation of an eligible failed Run
([Runs](../execution/runs.md)) is the explicit exception to output-binding
freezing. The same transaction creates the new attempt with its immutable
continuation receipt and unfreezes that Run's `outputs` bindings without changing their
current revisions. The binding guard requires that the new attempt's receipt
was created by the current transaction; a retained receipt cannot authorize a
later thaw. Immutable artifact revisions, terminal Stage facts and other
frozen bindings remain protected, and Workers gain no output-write authority.
Cancelled, succeeded and already-published Runs cannot use this exception
(LIFE-ART-2).

### Publication

**ART-R98.** Publishing a Run result to UserScope is an explicit
controlled fork from the exact Run output version to a caller-selected
versionless `ArtifactRef` in UserScope. Creating a new user binding is
create-only; replacing an existing one requires its current opaque revision as
a separate CAS precondition. Publication records lineage and may reuse the
existing blob.

**ART-R155.** During successful Stage acceptance in an ordinary Project
Run, the Scheduler may fork a checked pass under
[PRJ-R111](projects.md#PRJ-R111) from the exact declared Worker revision.
Use `project_output_publish` lineage and reuse the immutable version. Enforce
same-Project membership, active Run state and an unreserved mutable target.
The first unseeded write is create-only. Replacements use the exact revision
under ordinary history admission. The current binding and its incoming
lineage are indexed lookups independent of the number of readers. No
additional payload, receipt table or generic public write is needed.

**ART-R99.** A successful ordinary Project Run additionally performs the
create-only `outputs/<slot>` publication of [PRJ-R52](projects.md) for
eligible materials only. The caller verifies the pinned declaration and
never silently replaces an existing Project binding or changes the semantic
Run outcome. The successful cross-scope lineage edge has kind
`project_output_publish`, distinct from the Run-internal `output_bind` edge.
Explicit [document adoption](../execution/server-operations.md) uses the same
lineage kind and may advance a mutable, ordinary Project target by exact CAS.
This fork requires the eligible frozen exact output of an ordinary successful member
Run. It reuses the immutable version and the same history admission and
retention checks as a payload replacement. No generic replacement API follows.

### Deletion

Deletion of committed artifact versions, including the controlled scope purge,
its gates and who may invoke it, is owned by
[Retention and deletion](retention-and-deletion.md).

### A2A and ADK

**ART-R100.** Normal durable artifact bytes stay in ArtifactStore and
are never sent through A2A; A2A normally carries refs.

**ART-R112.** Agent Skill package bytes follow ART-R100: AllocationSpec
carries exact refs and digests, and Runtime reads the bytes through the private
Artifact API ([Skills](../tools/skills.md)).

**ART-R113.** Workspace source, file and state bytes follow ART-R100: their exact
refs are private construction data, while ordinary Stage task content remains
A2A ([Workspace](../tools/workspace.md)).

**ART-R101.** Private A2A task input carries exact input refs plus
Server-declared versionless result bindings. Under [WSP-R181](../tools/workspace.md)
only the result bindings cross A2A and the input-ref map is empty.
A private A2A input may still
carry a versionless ArtifactRef when it deliberately means "read current"; this
is unrelated to the catalog instruction-resource refs used by Workflow and
AgentTemplate configuration.

Runtime, not the Worker model, matches each declared result binding to the
exact versioned ref observed through completed allocation-bound tool calls in
the same invocation; that projection and the Worker model boundary are owned by
[Worker](../execution/worker.md).

**ART-R102.** ADK `BaseArtifactService` is an adapter, not the
authoritative contract:

```python
class AdkArtifactServiceAdapter(BaseArtifactService):
    store: ContractorArtifactClient
    run_id: RunId
    stage_execution_id: StageExecutionId
    principal: ArtifactPrincipal
```

**ART-R103.** Planner and Worker Runners receive an explicitly
configured adapter connected to the shared RunArtifactSpace; an exported ADK
A2A Worker must not fall back to an in-memory artifact service.

**ART-R104.** One ADK `types.Part` maps to one Contractor payload.

**ART-R105.** ADK `save_artifact` lacks CAS and grant semantics. The
adapter may use it for append-only creation; shared binding updates use the
richer Contractor client with explicit revision preconditions.

### Storage boundary

**ART-R106.** The ArtifactRegistry is PostgreSQL, because binding
CAS, scope forks and Stage-output recording need transactions.

The replaceable ArtifactBlobStore, its payload backends and their independence
from ArtifactRef are owned by [Blob storage](blob-storage.md).

## Interfaces

Public User and Project Artifact routes are defined in
[contractor-public-v1.yaml](../../../api/openapi/contractor-public-v1.yaml).
The conceptual data model shared by every client:

```python
class ArtifactRef(BaseModel):
    namespace: NamespaceId
    name: str
    revision: ArtifactRevision | None = None


class ArtifactPayload(BaseModel):
    media_type: str
    data: bytes  # transport/storage may stream this


class ArtifactReadResult(BaseModel):
    ref: ArtifactRef  # revision is always present
    payload: ArtifactPayload
    binding_created_at: datetime
    revision_created_at: datetime


class ArtifactWriteResult(BaseModel):
    ref: ArtifactRef  # revision is always present
    binding_created_at: datetime
    revision_created_at: datetime
```

The scope-bound operations are conceptually:

```python
async def read_artifact(ref: ArtifactRef) -> ArtifactReadResult: ...

async def read_artifact_metadata(
    ref: ArtifactRef,
) -> ArtifactMetadata: ...  # exact ref, media type and size, no payload

async def write_artifact(
    ref: ArtifactRef,
    payload: ArtifactPayload,
    expected_revision: ArtifactRevision | None,
) -> ArtifactWriteResult: ...

async def list_artifact_page(
    namespace: NamespaceId | None = None,
    *, limit: int, cursor: str | None = None,
) -> ArtifactListResult: ...  # model-visible refs and next_cursor

async def list_artifact_prefix(
    namespace: NamespaceId, name_prefix: str, *, limit: int,
) -> list[ArtifactRef]: ...  # trusted metadata-only prefix enumeration

async def read_artifact_prefix(
    namespace: NamespaceId, name_prefix: str, *, limit: int, max_bytes: int,
) -> list[ArtifactValue]: ...  # max_bytes per item, also bounded in aggregate
```

Private allocation Artifact API (ART-R40 to ART-R48,
ART-R56, ART-R116, ART-R120):

| Element | Value |
| --- | --- |
| Authentication | mTLS Runtime Agent principal plus `X-Contractor-Runtime-Instance-ID` |
| Allocation identity | Required verified allocation metadata |
| List | `Allocation.ListArtifacts` with `limit` and optional `namespace` and `cursor` (model-visible pages), or `limit` with `namespace` and `namePrefix` |
| Batch read | `Artifact.ReadPrefixBatch` with the trusted prefix query, one count and the declared number of raw payloads (CTL-R177) |
| Raw read | `Artifact.Read` with typed ArtifactRef, optional exact revision and explicit Project relation/operation (ART-R135); typed header followed by bounded chunks |
| Metadata read | `Allocation.ReadArtifactMetadata` with typed ArtifactRef and the same Project-target selectors; typed ArtifactMetadataResult (ART-R116) |
| Cached-read authorization | `Allocation.CheckArtifactAccess` with versionless ArtifactRef, Project relation and operation; empty typed success, no content lookup (ART-R135) |
| Other methods | Unknown gRPC method: `Unimplemented`; no private HTTP routes (ART-R120) |
| Create precondition | `ArtifactWriteHeader.create_only=true` |
| Update precondition | `ArtifactWriteHeader.expected_revision` |
| Revision on read and write | Exact ArtifactRef in typed metadata |
| Timestamps | Typed `bindingCreatedAt`, `revisionCreatedAt` values |

The registry protocol behind ArtifactStore; `resolve` follows ART-R111 (the
matching ArtifactBlobStore protocol is in [Blob storage](blob-storage.md)):

```python
class ArtifactRegistry(Protocol):
    async def commit_version(...) -> StoredArtifactVersion: ...
    async def resolve(
        binding: ArtifactBinding,
        revision: ArtifactRevision | None = None,
    ) -> StoredArtifactVersion | None: ...
    async def fork_version(...) -> StoredArtifactVersion: ...
    async def record_stage_outputs(...) -> None: ...
```

CAS create, update and response-loss reconciliation (ART-R45,
ART-R60):

```mermaid
sequenceDiagram
    participant C as Caller
    participant A as Artifact API
    C->>A: Write stream with create_only=true
    A-->>C: Receipt: revision 1, binding created
    C->>A: Write stream with expected_revision 1
    Note over A: revision 2 commits, response is lost
    A--xC: response lost
    C->>A: repeat Write stream with expected_revision 1
    A-->>C: ArtifactConflict, no new version
    C->>A: Read current binding stream
    A-->>C: Metadata: revision 2
```

## Limits, failures and errors

Limits ([registry](../platform/limits.md)):

- LIM-ART-1 — `namespace` and `name`: 1 through 128 characters
  (ART-R11).
- LIM-ART-2 — media type: at most 255 characters (ART-R63).
- LIM-ART-3 — private list `limit`: 1 through 256 refs, both forms
  (ART-R47).
- LIM-ART-4 — generic Artifact payload: 64 MiB (67,108,864 bytes)
  (ART-R65).
- LIM-ART-5 — private list `cursor` and `nextCursor`: 1 through 512 base64url
  characters (ART-R48).
- LIM-ART-6 — binding revisions of one RunScope outside `outputs`: at most
  50,000 (ART-R118).
- LIM-ART-8 — exact references per batched read or description statement:
  32 (ART-R121).
- LIM-ART-9 — retained history of one binding: 2,000 revisions and 1 GiB by
  default, configurable up to 20,000 revisions and 8 GiB (ART-R123).
- LIM-ART-10 — history work per transaction: 64 candidates examined and 64
  revisions removed (ART-R125).
- LIM-ART-11 — physical reclamation per history pass: 64 version or blob
  candidates and 64 MiB of encoded payload (ART-R125).

Errors ([registry](../platform/errors.md)):

- `ArtifactConflict` — a stale or already-consumed CAS precondition; no new
  version is created (ART-R59, ART-R60).
- `artifact_frozen` — a write to a frozen binding; permanent (ART-R59).
- `artifact_limit_exceeded` — a write beyond the Run revision limit; nothing
  is stored; permanent (ART-R118).
- `artifact_history_protected` — protected history cannot fit the binding's
  limit; nothing changes; permanent (ART-R126).
- `artifact_history_maintenance_pending` — admission needs more history
  maintenance than one transaction may do; nothing is stored; retryable with
  `Retry-After` (ART-R127).
- `context_artifact_missing` is owned by [Scheduler](../execution/scheduler.md).

Failure outcomes ([failure model](../platform/failure-model.md)):

- FAIL-ART-1 — CAS write with a stale precondition or a lost response
  (ART-R59, ART-R60).
- FAIL-ART-2 — Workflow input initialization and its recovery
  (ART-R78, ART-R79).
- FAIL-ART-3 — allocation Artifact write after the write fence (ART-R86,
  ART-R87).
- FAIL-ART-4 — Workflow-output mapping onto an existing binding or after Run
  cancellation committed (ART-R90, ART-R91).
- FAIL-ART-5 — concurrent first writes and identical-content writes
  (ART-R61).
- FAIL-ART-6 — StageResult acceptance, output mapping and terminal transition
  (ART-R92).
- FAIL-ART-7 — paged private listing (ART-R47, ART-R48).
- FAIL-ART-8 — history admission and its maintenance pass (ART-R124 to
  ART-R127).

Lifecycle ([registry](../platform/lifecycle.md)):

- LIFE-ART-2 — RunScope `outputs` bindings (ART-R93,
  ART-R94, ART-R97).
- Artifact versions, RunScope and ProjectScope deletion and retention are
  owned by [Retention and deletion](retention-and-deletion.md).

## Security

The security-relevant rules of this document are:

- callers never select a scope: ART-R3, ART-R7,
  ART-R10, ART-R44, ART-R69,
  ART-R72;
- Runtime Agent authentication and allocation binding: ART-R40,
  ART-R41, ART-R42, ART-R43;
  certificate identity itself is owned by [Security](../platform/security.md);
- model tools versus grants: ART-R35, ART-R36,
  ART-R37, ART-R38, ART-R83, ART-R108, ART-R110;
- write revocation at finalization: ART-R86, ART-R87;
- reserved names hidden from model tools and generic routes:
  ART-R19, ART-R24, ART-R25, ART-R26, ART-R39, ART-R109;
- delete authority: [Retention and deletion](retention-and-deletion.md).

## Invariants

These properties follow from the cited requirements, which are authoritative.

1. One ArtifactStore serves every scope; scopes are views, not separate
   storage services (ART-R1).
2. ArtifactRef contains Namespace, name and an optional opaque revision;
   authenticated context supplies scope and callers cannot select another
   scope (ART-R7, ART-R44).
3. All Stage participants in one Run use the same RunArtifactSpace
   (ART-R5).
4. Every required input is forked at an exact revision before the Run is
   schedulable; Run mutations never modify the source binding
   (ART-R76, ART-R77).
5. Baseline generic Worker grants stay within a Run; explicit Project read targets
   follow ART-R135. Workers cannot write `outputs` and cannot
   create a binding in `inputs` (ART-R37, ART-R38).
6. Allocation writes are rejected from the durable transition to `finalizing`
   or `aborting`, independently of Worker shutdown and allocation release
   (ART-R86).
7. A domain tool Namespace is fixed before Worker allocation and cannot be a
   reserved Namespace (ART-R16, ART-R27).
8. Artifact content is immutable; only its logical current binding changes
   (ART-R49).
9. A versionless ref resolves current; a versioned ref resolves exactly and
   never falls forward (ART-R53, ART-R111).
10. Writes require a versionless target and a separate explicit CAS
    precondition; same-binding conflicts are returned to the caller
    (ART-R57, ART-R58, ART-R59).
11. Every candidate StageResult ref is versioned before `finalizing`, and
    Scheduler verifies that exact revision rather than resolving current
    (ART-R84, ART-R85).
12. Declared Run outputs are Scheduler-managed bindings to accepted versions,
    each created at most once per Run (ART-R89, ART-R90).
13. Final required-output binding and freezing and `running -> succeeded` are
    one transaction; a StageResult accepted after Run cancellation creates no
    Workflow output binding (ART-R91, ART-R92).
14. Run-to-user publication is explicit and revision-checked
    (ART-R98).
15. A2A normally carries refs, not artifact bytes (ART-R100).
16. A Runtime Agent receives no Artifact Registry or blob-backend credential
    (ART-R41).
17. Every present StageContext artifact resolves to an exact retained revision
    verified before allocation; missing optional bindings are recorded as
    absent, and a missing required binding prevents Planner creation
    (ART-R81).
18. `memory.` names in non-reserved RunScope Namespaces cannot be exposed by
    any artifact-backed model Toolset, StageContext declaration or StageResult;
    `tool-invocation.` names cannot be declared result or output bindings
    (ART-R19, ART-R20, ART-R23).
19. RunScope `skills` bindings are Scheduler-created exact forks; allocations
    read them only through trusted Skill loading, never write them, and generic
    Artifact tools cannot observe them (ART-R39, ART-R108, ART-R109).
20. Controlled lifecycle purge is scope-complete and collects only versions and
    blobs with no reference outside its deletion set
    ([Retention and deletion](retention-and-deletion.md)).
21. `HEAD` on a private allocation API route enters no route handler and
    reads no listing, metadata or payload (ART-R120); tests
    `TestPrivateHeadNeverReachesARouteHandler` and
    `TestPrivateHeadIsRejectedAfterMTLSAndBeforeTheStore` in
    [`internal/httpapi/privateartifacts/routes_test.go`](../../../internal/httpapi/privateartifacts/routes_test.go).

## Examples

### OpenAPI Workflow

Assume the authenticated user's library contains:

```text
UserScope(user-42)
  projects/payment-service-source
  openapi/payment-service-current
```

The Run request maps those refs to the Workflow's `source` and
`existing_openapi` input slots. Initialization produces independent bindings:

```text
RunScope(run-17)
  inputs/source
  inputs/existing_openapi
```

An `oas_builder` Worker in Namespace `oas` reads `inputs/source`, updates
`inputs/existing_openapi` with CAS and may write `oas/source-map`. A later
reviewer may update the same working OpenAPI binding and write
`oas/review-report`. A validator reads the resulting current version and writes
`validation/report`.

Suppose the final accepted StageResult contains these named result bindings:

```yaml
artifacts:
  openapi:
    namespace: inputs
    name: existing_openapi
    revision: 4
  validation_report:
    namespace: validation
    name: report
    revision: 2
```

Here `openapi` and `validation_report` are Stage-local result names, while the
values are exact, versioned `ArtifactRef`s. For example, the producing Stage can
declare this explicit output mapping:

```yaml
workflowOutputs:
  openapi: openapi
  validation_report: validation_report
```

The mapping keys are Workflow output slots and the values are Stage-local
result names. It causes Scheduler to bind those exact revisions as:

```text
outputs/openapi
outputs/validation_report
```

Neither user source changed during this Run. If requested after success,
`outputs/openapi` can be explicitly published to a new UserScope ref such as
`openapi/payment-service-v2`; it is not copied back to
`openapi/payment-service-current` automatically.

**ART-R141.** Curated standard assertion sources may fork from their owner's
User scope into an Audit input through the existing `audit-input` lineage.
Artifact membership requires the same User, Audit and active Project owner;
foreign User sources are rejected. The ordinary frozen Audit artifact retains
exact bytes and metadata. Hypothesis source snapshots published with a Finding
are Project-owned `finding-materials`, independent of Audit-local purge.

## Non-goals

- ArtifactStore exposes no Worker subscription or event-stream contract.
  Planner coordinates meaningful refs through A2A; Workers may discover current
  state through list and read. Internal registry history and audit events do
  not imply a public change feed.
- Contractor core has no `ProjectSnapshot` or `ProjectSnapshotManifest` domain
  type; Project inputs are ordinary artifacts ([Projects](projects.md)).

**ART-R119.** Retired: feature-specific retained scan inputs and their purge
primitive were removed. Ordinary Audit baseline and Run input forks own scan
inputs. Generic UserScope library queries still exclude reserved namespaces
before the page limit through their partial index (ART-R26).

**ART-R128.** Generic Project writes apply the shared purpose-reserved namespace
policy. Domain publishers own managed namespaces, including Audit outputs and
the [Project sitemap](project-sitemap.md); ArtifactStore must not dispatch on
their namespace names, media types or payload schemas. Their trusted publications
use ordinary immutable revisions, CAS and automatic retained history, without a
kind-specific retention policy or predecessor hold chain. Read, metadata, history,
lineage and exact input-fork mechanics remain ordinary artifact operations;
scope authorization and the existing library visibility policy still apply.

**ART-R129.** A trusted caller-owned transaction may materialize different,
validated context bytes into a new frozen Run binding with `context_projection`
lineage from an exact Project revision. The Run must belong to that Project.
This is a derived context, not an input fork claiming byte identity. The source
must still exist and acquire ordinary indexed lineage protection atomically
with creation; an eviction winner returns the existing exact-not-found outcome.
The immutable target name is the replay key: source identity and payload digest
must match before replay confirms it. The operation uses ordinary write admission,
history, scope fencing and lineage purge, with no new receipt store, pin or lease.

### Storage timestamp diagnostics

**ART-R130.** Every public `ArtifactMetadata`, including current bindings and
retained version pages in User, Project and Run scopes, contains a read-only
`storageTimestamps` object with exactly `scopeCreatedAt`, `blobCreatedAt`,
`versionCreatedAt` and `bindingUpdatedAt`. Values come from existing registry
rows in the same bounded metadata query, never payload data or filesystem I/O.
Each is a present, non-null, nonzero RFC 3339 UTC-Z timestamp preserving database
precision. A missing or corrupt stored date fails the metadata read; readers
never invent a replacement. The object occupies at most 512 encoded UTF-8 bytes
per row (102,400 additional bytes for a 200-row page). Existing keyset ordering,
limit+1 lookahead, owner checks and reserved-binding filters remain authoritative.

**ART-R131.** `scopeCreatedAt` dates creation of the containing registry scope
row. `blobCreatedAt` dates first registration of the shared blob row, not this
upload, file mtime or its current physical generation. `versionCreatedAt` dates
the selected immutable version row. Deduplicated writes may share the blob date;
exact forks retain both source version and blob dates while creating an
independent target scope/binding/revision. Version creation may therefore
precede scope creation. These dates make no authorship claim. Registry creation
dates are immutable, including the scope date independently of its mutable
revision counter.

**ART-R132.** `bindingUpdatedAt` dates the owning logical binding's current last
mutation, including freeze/thaw, and is not a content-modification timestamp.
This remains current binding state when historical metadata is selected; blob
and version dates follow the selected exact revision. `createdAt` keeps its
existing selected-revision meaning. Private binding/revision headers and Memory
timestamps keep ART-R55/ART-R56 and MEM-R24 unchanged. Diagnostic reads mutate
nothing and change no retention, exact hold or age-independent collection rule.
The public UI consumes every diagnostic date behind Technical details; reopen
this projection only if measured page cost or an explicit privacy requirement
prevents owner-authorized metadata exposure, not by guessing or deleting facts.

**ART-R133.** Trusted callers may describe original fork target revisions or
exact source/target identities for a selected lineage kind, namespace and at
most LIM-ART-8 distinct binding names in one scope. Results follow requested
name order. Target descriptions omit names with no matching fork. Source
selection omits absent bindings but an existing binding without exactly one
matching fork is `ErrArtifactIntegrity`; multiple matching forks are also an
integrity failure. Current editable revisions never replace original forks.
These metadata-only lookups bound each indexed lineage selection to detect
ambiguity, are independent of the containing scope's artifact count and use
the supplied transaction without acquiring another pool connection or starting
a nested transaction. RunStore owns the interpretation and authorization of
original Run `inputs` and their `input_fork` sources. These reads create no hold
or file authority.

### Public upload availability

**ART-R134.** Every public `ArtifactMetadata` response, including list and
retained-history pages, supplies `canUploadNewVersion`. It is true only when the
owner endpoint supports upload, the selected revision is current, the binding
is unfrozen and the common generic namespace write policy permits replacement.
Run-scope owner endpoints and deleting Projects always report false. Compute it
from the metadata and scope lifecycle already read, without new storage fields
or per-row queries. Private Runtime metadata does not carry this public-only
projection. This is a snapshot of availability, never a write grant: uploads
still recheck owner, lifecycle, namespace and exact CAS admission. The Artifact
API owns this guarantee; revisit it only if a new generic mutation changes the
meaning of uploading a replacement revision.

### Explicit allocation Project reads

**ART-R135.** The existing allocation grant may contain concrete Project artifact
read targets: namespace, name and permitted operation names. Trusted composition
builds a bounded target list from pinned configuration; the first production
consumer has one binding and at most two selected read operations. There are
no wildcard targets, Project listings or generic Project writes. The raw and
metadata endpoints accept exactly the pair `scope=project` and `operation`, plus
an optional exact `revision`; without that pair they retain current-Run behavior.
Scope aliases, incomplete pairs, duplicate/unknown selectors and invalid names
are rejected. Operations use the shared Name grammar. The Server derives owner
and Project from the allocation's durable Run; clients never choose a scope ID.

The shared read boundary checks Runtime principal/instance/allocation identity,
current read grant, the exact target and operation, fence/loss/release and active
Project through the existing allocation gate. It never dispatches on a domain's
namespace, media type, payload or tool name. Unavailable Project authority is an
access failure, distinct from an absent artifact binding. Existing bytes, ETag,
timestamp headers, metadata and transfer budgets apply unchanged. Such reads do
not become current-Run artifact observations merely because namespace/name match
a Run binding. They create no hold, input fork or retained evidence.

The same binding's `/access` endpoint requires the Project-target pair and no
revision, and returns `204` with no body after the same authority checks. It reads
no artifact metadata, payload or lineage and does not require the binding or an
old revision to exist. Domain paging uses it before serving each local cached
page. Publication and history eviction therefore do not revoke a previously
loaded immutable view; loss of authority does. Ordinary raw/exact reads still
require their selected stored bytes. The check grants no retention and cannot
materialize an evicted revision from a cache.

Artifact access owns this contract. It replaces domain read transports without
introducing another token, lease, table or synchronization protocol. Reconsider
its target form only when a concrete additional consumer needs a bounded access
shape that cannot be expressed as a binding and selected operation.


### Audit material ownership

**ART-R136.** AuditScope is addressed by the trusted owning Audit ID. Its
bindings use the ordinary store, exact metadata/read, history and purge APIs.
The collector retains each accepted producer Run/output once, as a frozen
binding of that output's existing immutable version/blob. Multiple logical
aliases and repeated collection reuse that binding. The same owner holds
private documents, including both report formats and the three Finding
export parts. Exact links describe the original revisions and never resolve
a current head on replay (REV-R146, FND-R200).

**ART-R137.** Selected Audit inputs are exact descriptors admitted by the
owning execution intent. Ordinary Run initialization verifies metadata and
forks every selected input before scheduling. Audit forks prove Project and
child Run membership; a matching Project alone grants no cross-Audit access.
Allocations receive ordinary local input forks and no Audit-scope authority.

The common accepting owner retains selected Project inputs directly in AuditScope
through an ordinary `audit_input` fork. Its source must be exact and its target
frozen. Source selection proves that the Audit belongs to that same active
Project and is draft, active or paused. Cancellation/deletion closes new input
retention; ordinary terminal output collection keeps its separate authority.
The target reuses the existing version/blob, so pruning the original Project
revision cannot alter an accepted task's bytes. No parallel material store or
recursive reference import participates.

**ART-R138.** An owner may explicitly publish one accepted exact Audit material
through `POST /v1/projects/{projectId}/audit-material-publications`. The Audit
must belong to that active owned Project. Supply both the accepted
`materialKey` and exact `source`. The chosen link, original `audit_output`
lineage, collector origin and successfully collected execution must agree
on Audit, Run, output and exact source. Resolve its logical mapping by
execution role in the verified pinned Program. Only a mapped Workflow
output marked `projectMaterial: true` qualifies. Work lists, proposals and
task result envelopes are internal Audit roles. Reject a Program that
maps a Project material into such a role. There is no implicit designation
for evidence, staging, private documents or other links. Unknown, foreign,
mismatched and private selections return the same 404. Creation is create-only. Replacement
requires the exact destination Artifact `If-Match`. Publication reuses the
source immutable version/blob, retains independent Project bytes and records
`audit_publish` lineage. It follows no JSON refs, URLs or implicit dependencies.
Ordinary explicit multi-input Workflows remain supported.

**ART-R139.** Publication and its Project-scoped keyed receipt commit together.
Request identity includes the accepted key, exact source, destination and
precondition. Reconcile a committed request under its Project before reading
mutable source state. The same request returns its original destination and
a changed request is an idempotency conflict. The receipt survives source Audit
purge until Project purge and creates no extra hold. Source and destination
retain independent lifetimes. New `audit_output`, `audit_input`, `audit_publish`
edges retain their exact historical source identity after source purge; this
provenance grants no byte access and never resurrects deleted sources.

**ART-R140.** The owner-authenticated committed Artifact read also resolves
Audit-owned output links by their persisted scope. An unknown scope is invalid;
reads never probe another scope as a fallback. Only the Finding export routes can read private
export links, after validating all three parts (FND-R201). Reading an
accepted link does not authorize publication. Staged unaccepted outputs are
not public or publishable. Artifact material publication accepts the ordinary 1 MiB JSON bound
for request metadata; the existing payload and transaction/history limits apply.

**ART-R142.** Allocation-selected finding collections use ordinary frozen Run
bindings and the existing collection publication receipt. Their exact references
may be supplied through ordinary Workflow inputs, Audit retention and explicit
Project publication. Merely listing or reading Project Finding metadata retains
no Artifact or evidence. The Artifact plane neither interprets Finding semantics
nor follows payload refs to grant foreign access (FND-R224 through FND-R229).

### Workflow material sets

**ART-R143.** The ArtifactStore materializer prepares the flat explicit set of
WFL-R96 in the existing Run-creation transaction, before dispatch. It checks
exact immutable metadata, scope membership, model visibility and member media
types before any selected-member binding is created. The Run owner supplies
trusted authority; refs in JSON supply none. A User Run selects its owner's
UserScope, a Project Run its current ProjectScope, and an Audit Run its current
Audit/Project scopes. A set does not broaden the special UserScope rulepack
exception of WFL-R88. Foreign, hidden, missing, changed,
incompatible or oversized selections reject the entire operation with existing
input/Artifact errors. Transaction conflicts retain their existing retry policy.

Canonical duplicate full descriptors collapse; different revisions and source
identities stay distinct. Across sets and singleton research inputs of one Run,
LIM-ART-14 applies. System-owned context is excluded from research count and keeps
its own document limit. Handles use the full SHA-256 of the canonical source
descriptor; input order cannot create a new identity. Each member is a frozen
ordinary `material-inputs/<handle>` Run binding with existing input fork lineage;
no source payload is repackaged or copied to another blob. The declared
`inputs/<slot>` working copy carries a small local `contractor.material-set.v1`
view with exact Run refs. Its original selection fork remains the repeat source.

For the Project member-list form in PRJ-R23, batch-describe exact Project
metadata and derive all descriptor fields on Server. Apply the same member
checks and charge the canonical set document once per selected slot.
After validation freeze the original document in the same Run under
`material-inputs/selection-<hex SHA-256 of the UTF-8 slot name>`.
Fork that exact revision into the ordinary input before replacing its
working copy with the local view. This same-Run source is permitted only
for that declared set and slot. The member forks preserve the actual
Project sources. A repeat verifies the frozen document, its initial input
fork, the local member correspondence and original Project metadata before
returning the selection. Only a new Run can choose a different set.

For a Project descriptor supplied through `artifacts`, freeze its checked,
normalized list at the same per-slot address for source attribution. Keep
the original Project descriptor fork as the repeat source. In both paths
a reader must pair each origin with its assigned local handle using the
full canonical descriptor hash and verify the exact metadata. This index
carries no member payload, confers no Project authority and is purged with
the Run. It does not participate in the selected material count.

One Artifact-owned checking operation handles declared flat sets and singleton
inputs, exact metadata, original retention lineage and the shared budget.
Callers supply declarations and research exclusions; the Artifact owner does
not interpret Workflow roles, Tasks or continuation. Admission and Run creation
check at their own boundaries. Materialization consumes the checked selection
and returns actual local descriptors with verified source correspondence in a
temporary in-memory result. Context assembly consumes that result directly,
without rereading prepared payloads or reconstructing source identity/budgets.

Technical input/source mapping after restart uses saved original input forks,
exact local bytes and selected member lineage. An ordinary input must still be
the original fork revision. A declared set view may replace only its original
members with corresponding exact native Run bindings; full metadata and fork
correspondence must match. Neither a matching name, equal bytes nor an unrelated
lineage edge establishes that transformation. Domain consumers separately check
that the mapped source belongs to the particular Task and execution.

Existing Run identities/receipts reconcile response loss before preparation.
Initialization, cancel and deletion keep their existing transaction fences.
Lineage/current binding holds retain exact member versions; reading/listing
alone does not. Run purge releases these ordinary bindings and references via
the normal reference-aware cleanup, without a material registry or new lease.

**ART-R144.** The ordinary allocation-bound Artifact PUT admits the reserved
`http-exchanges` namespace only for a trusted allocation selecting either
`audit-results@2.submit_result` or `http-probes@1.execute_probe_plan`. It requires create-only CAS, the selected
exchange media type, a strict independent envelope, the allocation's Run and the
natural binding name from HTP-R150. It creates frozen content with ordinary
Artifact replay/collision and transfer admission. Generic Artifact writes, Stage
Agent namespaces and result targets cannot mint or advance these bindings. The
same owner write fence is rechecked immediately before publication. Reads remain
ordinary exact allocation-authorized Artifact reads. No new endpoint or receipt
store is introduced.

**ART-R145.** The ordinary Project Artifact collection accepts opt-in
`order=material`. Current bindings are ordered by source code, API spec,
engagement, architecture, docs, diffs and Other, then namespace and name.
Git provenance selects source code first; otherwise suggested namespaces
(`sources`, `openapi`, `engagement`, `likec4`, `docs`, `diffs`) take precedence
over purpose-specific media types. Generic JSON, YAML, ZIP and text do not
establish a category. Shared material-kind fixtures pin this classification
to the UI picker and grouping rules.

ArtifactStore maintains an indexed derived rank on ordinary bindings during
upload, advance, fork, replacement and same-transaction Git import. A priority
page seeks this key before hydrating at most `limit+1` metadata rows, without
reading payloads or scanning Audit-managed bindings. Default priority pages
also exclude historical namespaces under ART-R115 before the limit; archived
materials remain available through an explicit namespace filter. The namespace-filtered
path has its own index. The sealed cursor retains rank, namespace and name and
binds order, Project and filters. Listings are current views rather than pinned
snapshots: a later revision can change its binding's category. Removing the
cursor binding does not invalidate continuation. Absent `order=material`, all
existing scope lists retain namespace/name order. No extra store or table is
introduced; ordinary lifecycle and retention remain authoritative.

**ART-R146.** The repeat rule covers only `read_input` for a resolved
exact input and valid effective line window. Two consecutive
successful or in-flight equivalent reads are allowed (LIM-WRK-40); further
identical reads are refused until another call or a committed checkpoint.
Defaults equal their explicit values. Fresh namespace/name current reads and other tools are
unguarded. The tool encourages reusing a page. A read whose
image attachment has left the current context is eligible again through the
image owner's context generation; no image bytes enter history or telemetry.

**ART-R147.** Generic artifact publication, UTF-8 text authoring and the
OpenAPI/LikeC4 load/create/replace entry points have no model-supplied
`expected_revision`. Runtime remembers successful content reads and writes in
private invocation state. A new target uses create-only CAS; an existing target
uses its selected base. A metadata/list result alone supplies no base. An
unknown existing target conflicts and requires an explicit content read/load.
Successful results retain the actual revision. Raw removed arguments are
rejected by the model-tool boundary, including null values. Server/private API
preconditions remain explicit and strict (ART-R58).

OpenAPI and LikeC4 loads and writes validate source and target bindings
against the same portable name grammar as generic writes before selection
or I/O. Invalid model input identifies the field without echoing its value.

Runtime prepares the OpenAPI builder's binding before the first invocation
([TLS-R21](../tools/toolsets.md)). Creating a blank document or copying its
exact seed is create-only. A resumed YAML document retains its bytes and
revision. Each invocation starts with the session's last confirmed output
revision as its private base. No other previous invocation selections carry over.
A stale base still conflicts. Preparation never authorizes a model reset.

Downloading or caching bytes does not select a base. The tool selects after
validating the requested window, image or document. A failed or
cancelled read leaves the previous base intact. A first in-place conversion
of a supported seed format may use the exact revision validated in that load
when no frozen or sibling selection exists. It writes with that precondition
and publishes only the confirmed converted revision. A stale base still
requires an explicit fresh read. This exception is limited to conversion of
the loaded content, since a generic replacement does not derive from it.

At every main-model request Runtime freezes the current bases for all sibling
operations from that response. A sibling cannot use another sibling's newly
written revision to authorize an overwrite. Document mutations retain their
lock and check the frozen base. Only accepted or exactly reconciled writes
advance private bases; reconciliation reads of mismatching bytes grant no new
write authority. Conflicts are never silently refreshed or semantically merged.
A current text page differing from the previously observed revision fences
replacement of that address until a complete current read starting at line one
follows contiguous byte and line windows at one revision. A single whole read
suffices. Pinned reads cannot lift the fence. Each fenced binding costs one
restart position within the same bounded selection set. A frozen response
cannot borrow a sibling's repair. Premature writes return a tool input error.
Committed compaction preserves these bases; invocation end clears them. Model
summaries and historical returned tokens cannot restore them. The bounded map
holds at most 4,096 selections and 4 MiB of encoded reference metadata
(LIM-TLS-7), without payload copies or additional retention holds. Admission
checks a new write before its effect, reserving up to 1 KiB for its returned ref.

**ART-R148.** Selecting `run-artifacts@1/read_artifact` exposes two closed
model functions backed by one reader. Both use ART-R117 windows. Neither
accepts a cursor or revision. Both share ordinary visibility, allocation
authority, observations, cache, correction and image rules.

- `read_input(name, ...)` requires the assigned input key. Resolve it from
  the current invocation's immutable task assignments or an explicitly
  named exact material supplied by HG-R17. Never interpret a missing name as
  a binding, use a newer revision or guess from a filename. Two names may
  bind different versions of one address. Reject ambiguous input names.
  This preserves the assigned bytes across independent and parallel pages
  without sending an opaque token through the model.
- `read_artifact(namespace, name, ...)` requires both fields and selects
  current at each call, including subsequent pages. Check the returned
  `artifact.revision` before combining pages and restart when it changes.
  The output namespace is guidance only. Never infer a read namespace.

Each function includes an example. Reject unknown, mixed or missing selectors
and malformed windows before Artifact I/O. Return bounded correction guidance.
For an unavailable artifact retain `artifact_not_found` without retry against
another address or revision. No extra storage holds are created.
Image reads are whole and have no next positions. A new revision alone
does not establish that the bytes changed.

OpenAPI document creation, loading and mutation validate `info.description`
as text when present before selecting or publishing the document.
`set_openapi_info` accepts only string values for supplied framework and
code language updates. Omitted optional fields are preserved and an empty
description clears the text.

Named task input metadata includes its informational exact ref.
Workspace source projection always uses exact allocation
pins (WSP-R179) and selects no model write base. OpenAPI/LikeC4 seed selection uses
trusted exact input roles first, then the privately selected content version,
then an initial metadata resolution. Ambiguous same-address input versions fail.
Explicitly resuming a document's own editable target reads current and requires
a later response before the new base can authorize a mutation. The model
supplies namespace/name, never a revision or a replacement version token.


**ART-R149.** An AgentTemplate may explicitly select `write_report(text)` from
`text-artifacts@1`. Its sole model argument is the complete UTF-8 Markdown text;
the destination is always `report` in the allocation's fixed Worker Namespace,
and the media type is always `text/markdown`. The ordinary model-tool boundary
rejects destination,media-type,revision and other undeclared arguments. This
operation uses the same text authoring implementation,1 MiB encoded byte bound,
Artifact authority,fencing,Runtime-owned selected bases (ART-R147),bounded exact
publication reconciliation and returned exact refs as `write_text_artifact`.
A call is measured once under `write_report`; the saved exact ref is visible to
ordinary deterministic result finalization. Cancellation introduces no detached
work. Worker recovery (WRK-R198) preserves the same tool authorization and
publication preconditions.

Rationale: required report publication has a known destination and format;
exposing these as model choices permits a successful write under the wrong
binding. General text authoring retains real arbitrary-binding callers. A
configurable destination wrapper adds no value for this report operation;
revisit only when an actual different fixed-report contract requires it.

**ART-R150.** The interpreter in [SOP-R33](../execution/server-operations.md)
selects exactly three tools of `text-artifacts@1`. Its structured arguments
use the ordinary Worker tool schemas. No model-authored JSON string, storage
path, revision, prediction vector or executable expression is required.

- `next_hypothesis()` reads the exact visible invocation binding `registry`
  once and returns the current key, statement, scope, field meanings and
  remaining count including this item. Repeating the call does not advance.
- `record_rule(key, terms, mode)` requires one to four conditions. Each has
  one declared `field`, an `op` of `eq`, `ge`, `gt`, `le` or `lt` and a signed
  32-bit integer `value`. Mode `all` (default) requires every comparison to
  hold. Mode `any` requires at least one.
- `leave_open(key, reason)` requires a nonblank reason of 1–160 Unicode
  characters inclusive. Both the tool description and the correction message
  state this requirement.
  It records `unknown` and an empty list of terms. An open interpretation
  supplies no answer for any input.

Accept only the displayed key. Repeating a recorded identical decision
returns current progress. A conflict or invalid argument cannot advance the
session. Both decisions return the next item or a terminal `done` with
translated and open counts. A draft belongs to this invocation. Discard
unfinished work on replacement or release. No partial artifact can stand
for a completed pass.

After the final decision Runtime publishes `application/json` to the fixed
`rules` name in the assigned Worker namespace through the ordinary selected
write base and bounded exact reconciliation of ART-R147. Only a successful
write completes the pass. The closed document contains schema
`contractor.research.rules.v1`, `registryDigest` of the exact input and
`rules` in registry order. Rows require `key`, `mode`, `terms` and `reason`.
Concrete rules have an empty reason. See [the common example](../../../api/testdata/research-forecast/rules.json).
The interpreter cannot authorize material reads from references in prose.

**ART-R151.** The common interpreter uses `next_hypothesis`,
`record_expectations` and `leave_open`. Reuse ART-R150 invocation isolation,
key ordering, correction, progress, replay and exact final publication.
Read exact visible `registry` and `vocabulary` once per invocation under
[SOP-R35](../execution/server-operations.md). The card adds `goal`, `types`
and `outcomes` to the ART-R150 fields. Do not select test inputs or readings.

`record_expectations(key, cases, applies_if)` takes one to four cases. Each
case gives an outcome name `expect` and a conjunction `when` of zero to four
conditions. The optional scope `applies_if` is another such conjunction.
The empty conjunction is true. Every condition has `field`, `op` and a
SOP-R35 scalar `value` of the declared field type. Use `eq` and `ne` for all
types. Integers also allow `gt`, `ge`, `lt` and `le`. No case has priority.
An undecidable scope or unsupported claim uses `leave_open`.

The closed `rules` document has schema `contractor.research.expectations.v1`,
`registryDigest`, `vocabularyDigest` and `rules` in card order. Each rule has
`key`, `appliesIf`, `cases` and `reason`. Concrete rules have an empty reason.
Open rules have both arrays empty and a nonblank reason of at most 160
characters. [Shared example](../../../api/testdata/research-table/rules.json).

**ART-R152.** The opt-in `text-artifacts@1` research tools use only exact,
model-visible invocation bindings. Follow ART-R147 for review publication.
[SOP-R37](../execution/server-operations.md#SOP-R37) and
[SOP-R42](../execution/server-operations.md#SOP-R42) own validation of the
cycle and its transitions. The tools project that state without acquiring
measurements, authorizing reads from references or changing the registry.

- `read_research_context()` takes no selectors. Require exactly one of the
  following binding sets. All are JSON except the UTF-8 `text/plain` draft.
  Limit state to 64 KiB, each other binding to 32 KiB and at most four reads
  per invocation of the tool. Require exact descriptors and media, reject
  malformed input, duplicate JSON keys and a mismatched decision turn or
  state digest. Check source digest when supplied.
- `state` alone yields goal, turn, candidates, checks and observations to
  the Reviewer. Keep the 16 versions and 24 checks and observations bounds
  of [LIM-SOP-10](../platform/limits.md). Omit the history, planner ranking
  and unqueried materials. On review reads and writes reject duplicate
  check or observation IDs, orphan observations and readings outside their
  exact typed domain.
- For the opt-in `state` and `comparison` bindings, keep that original
  Reviewer view and append `evidenceTable` with SOP-R36 version keys,
  rows and a note on unknown provenance. Use `read_research_context`.
  Verify the comparison's exact state reference and digest, every ordered
  key, measurement flag, origin, reading descriptor and typed cell against
  the assigned state on reads and writes. Reject mismatches or a joined
  view over 64 KiB of compact UTF-8 JSON without truncation. Do not fetch
  a reading by reference or infer independence from the table digest.
  The bundled `research-review@5` and `research-review@6` use the same
  Reviewer, objective and token grant. Of these two, only version 6 supplies comparison.
- For `state` and `typed_comparison` (`research-review@7`), use the same
  Server output, exact validation, size checks and publication criteria as
  version 6. Only the Workflow selects this binding. Keep goal, turn,
  candidates and provenance. Render checks as ordered `rows`. Keep check
  fields except predictions. Attach `readingRef`, `measured`, and, only
  if measured, a `reading` with its original zero-based observation index,
  schema, treeDigest and observed value. Use the scalar kind as the key
  of each observed or predicted value (boolean, integer or string).
  Key `forecasts` by version, with status and either this tagged value or
  the original unknown/outside explanation. Reject a rendered view above
  64 KiB on both reads and writes. No change to sufficiency or citation rules.
- Two separately selected readers accept only this same final state.
  `read_research_answers()` changes only the answer field `observed` to
  `measuredValue`. `read_research_rows()` also joins by exact check ID,
  replacing the observations list with a `measurement` on each check.
  A measured row carries `available: true`, the typed `measuredValue`
  and answer provenance. An unmeasured row has only `available: false`.
  Preserve source groups, scope, revision, row order and forecast cells,
  including unknown and outside. Do not rank, infer independence or judge
  sufficiency. Reject a projection above 64 KiB of compact UTF-8 JSON
  without truncation. All three readers use the same ART-R153 writer.
- `state`, `decision`, `source` supply the same view plus action alias, pinned kind,
  target and supplied public material to the author. Adding `draft` passes
  the proposed explanations to the interpreter. These roles have no
  general artifact reader in the paired Workflows.
- `state`, `decision`, `measurements` supply the observer only turn,
  action alias, pinned kind, target, question, group, outcomes and the selected material.
  Typed tools check `actionKind` and copy the original `action` alias to the result.
  Use an object keyed by at most 24 check IDs. Each available entry
  gives `question`, `group` and `material`. A missing entry or mismatched
  question or group yields null material. Never reveal forecasts or other
  entries through this view. The input owner must keep answers out of
  public material and other answers out of a selected entry.
  [Shared inputs](../../../tools/researchcycle/testdata/research-pair/source.json) and
  [measurements](../../../tools/researchcycle/testdata/research-pair/measurements.json)
  illustrate this separation.

**ART-R153.** `record_research_review(decision, candidate, observations,
reason)` requires the exact `state` alone or with its bound SOP-R36
comparison as in ART-R152. Always pin the original state. The model
judges sufficiency. Runtime validates references and assembles the JSON
`review` in the assigned namespace with schema
`contractor.research.review.v1`, `state` (exact `ref` and SHA-256 `digest`),
`turn` and those four fields. Accept only a nonblank reason of at most
1024 Unicode characters and up to 24 distinct observed check IDs.
For `insufficient` require an empty candidate and allow zero citations.
For `sufficient` require an existing versioned key outside the reserve
without a superseding version, at least one cited match with a concrete
prediction of the same scalar type and no conflicting applicable fact.
Unknown and outside cells cannot support the choice. Soft conflicts stay
visible to the model. An invalid argument yields a correctable tool error
without a write. The ordinary exact write and retention rules apply.
A model assessment is a Run artifact. It confers no authority to adopt
a finding, admit new evidence, or alter the scoped SOP-R43 decision.
A failed or missing review is an execution gap, never an abstention.

**ART-R154.** The opt-in tools on `text-artifacts@1` publish research
actions. Apply ART-R152 to every invocation including writes. Require
the exact binding set for the selected role. Use the existing exact
artifact write, size, cancellation, receipt and retention rules. The
model cannot set a destination, revision, media type, turn or target.
Invalid arguments return a correctable tool error with no publication.
Each output is at most 32 KiB. Server retains final validation under
[SOP-R42](../execution/server-operations.md#SOP-R42).

- `record_research_draft(text)` requires the author inputs and writes
  nonblank UTF-8 text to `draft` as `text/plain`.
- `record_research_candidates(candidates, reason)` requires the interpreter
  inputs including the draft and an explore or refine decision. Write
  `proposals` as JSON. Zero candidates means inconclusive. For one or
  two active additions within the state limits, assign local keys in
  order and bind each refinement to the selected parent. Require a rule,
  assumptions and scope within the SOP-R42 bounds. Require one forecast
  per distinct check ID, with exactly one typed value from that domain,
  a reason for unknown, or a reason for outside. Each such reason is
  nonblank and at most 160 characters. Use the full ordered source menu
  for an empty pool, copying only the ID, question, group and outcomes.
  Assign evidence reliability. Put forecasts on new checks and leave the
  new candidates' existing-check maps empty. Later proposals use only
  the frozen checks in state and populate new candidate columns.
- `record_research_observation(reason, observed?)` requires the observer
  inputs and an observe decision. Write `observation` as JSON. Missing
  or null observed means inconclusive. A concrete answer requires
  matching material and membership in the selected outcome domain with
  the exact scalar type. Preserve false, zero and string values separately.
  On a type or value error name the allowed JSON types and explain how
  to distinguish numbers and booleans from strings. Never coerce an answer.
- The alternative observer uses `read_research_options()` with the same
  ART-R152 observer inputs. Replace the selected outcomes with 2–16 options
  containing `id`, `type` and the exact `value` in original order.
  `record_research_choice(reason, option_id?)` resolves the opaque ID within
  this logical invocation, exact state and target only. Reject unknown or
  stale IDs and missing material before writing. Omission or null means
  inconclusive. Use the same observation envelope and publication rules.
  No menu ID is persisted in the measurement.
- For both JSON results Runtime builds the SOP-R42 action envelope from
  the decision and a nonblank reason of at most 160 characters. The
  callee binds the named output to its Workflow result. Only the caller's
  join uses the internal copy slot. No arbitrary artifact is promoted to
  satisfy a missing output. These guarantees also apply to intermediate
  Stages where final Workflow output feedback is unavailable.

### Open research turns

**ART-R156.** A standalone open inquiry starts from a pinned plain-text goal
and either one UTF-8 material or one required Project set of UTF-8 materials
(plain text, Markdown or JSON treated as text).
No parameter, candidate list, measurement table or task vocabulary is
required. The Workflow uses ordinary [bounded repeat](../configuration/workflows.md)
and exact Artifact bindings. The initial state is the goal. The next state
is the ordered history from the assessment Stage. Names below are semantic
Stage input slots. The Runtime rejects an unpinned reference, unexpected input
set, stale binding, invalid shape or over-limit data. It preserves ordinary
Artifact transport errors and exact write reconciliation. These records
are owned by their Run and follow its retention and deletion rules.

**ART-R157.** The opt-in open tools on text-artifacts@1 assemble all JSON records.
The model supplies only the named judgements. read_inquiry() projects the
input for the assigned role under LIM-ART-17. For nested question and
prediction text, advertise length bounds and keep the nonblank check local
to Runtime. Do not send the substring constraint `\S` to a decoder that
may require the entire value to match. Enforce the same nonblank and length
checks on tool input and stored records.

- Design receives state, sees the goal and earlier turns with provisional
  assessments. ask_question(question, predictions) records an ask decision
  bound to that exact state. Each prediction contains a hypothesis and its
  expected observation. Discovery permits an empty list. Distinct hypothesis
  texts after trimming receive consecutive Run-local H labels in first
  appearance order. The same text reuses a label. Repetition within one
  question is invalid. No semantic equivalence is inferred. After at least
  one turn request_review(reason) may instead produce a stop decision.
- Inspection receives state, decision and material. It checks the decision
  against state and shows only the question and original material.
  record_observation(interpretation, quote?) saves an observation bound to
  the decision revision and material revision. A quote must be a nonblank
  verbatim substring. An omitted quote records a gap. A match checks the
  excerpt, never the truth of an interpretation.
- Assessment receives state, decision and observation. It validates both
  links and the source identity across turns. It sees the questions,
  predictions, excerpts and interpretations through this turn, with previous
  provisional assessments withheld. assess_evidence(reason, gap, citations,
  leader?) appends this turn and its provisional judgement. Omitted leader
  keeps the question open. Earlier judgements remain in history.
- Review receives history and the same original material at either exit.
  The Runtime rechecks all quotes and withholds provisional assessments.
  finish_inquiry(reason, citations, winner?) writes the review. An omitted
  winner means insufficient evidence. Otherwise the conclusion comes from
  that hypothesis text. The result pins the exact history. Each citation
  identifies the turn, original material, decision revision, question,
  predictions, excerpt and interpretation. Exhaustion includes the last
  completed assessment. A stop only requests review.

The `inquiry-materials@1` projection requires the same exact `inputs/materials`
set in all four roles. The Runtime validates the normalized Run view against
the frozen Project catalog of ART-R143, including Run scope, unique full
handles, origin refs, types, sizes and digests. Sum sizes before any member
read. Only inspection and review see `documents` with `handle`, exact
`origin`, `mediaType` and `sizeBytes`. Sort by Project namespace, name and
revision and issue D1 through D31. Only those two roles can use
`read_inquiry(handle, start=0)` to read a UTF-8 passage. The response has
`handle`, zero-based byte `start`, exclusive `end`, `more` and `text`.
Verify each exact Run member against its descriptor before decoding. Reject
invalid UTF-8, unavailable members, mismatched pins, arbitrary refs and
non-boundary offsets. Reuse verified bytes only within the assignment.
The templates expose no other readers, including Project finding tools.

`record_observation(interpretation, handle?, quote?, start?)` binds
`source` to the exact set and `decision` to the question. A quote requires
a handle. Resolve an omitted offset only for a unique occurrence within
that document. Record the verified `passage` with handle, exact Run `member`,
exact Project `origin` and UTF-8 byte interval [start, end). Gaps carry
null quote and passage and accept no handle or range. Every retained turn
also pins the observation as `record`. On history reads check the exact
decision and observation against the original records from that repeat
iteration, check each passage against its member and reapply ART-R158.
Recheck the current observation before appending. The review evidence
includes the same set, record, decision and passage for each cited turn.
Identical text in a second document cannot retarget a saved citation.
The review writer completes under ART-R159 with only `read_inquiry` as
a companion. Other roles use the same publication rules as the single text.

**ART-R158.** For both decisions, citations are distinct one-based turn
numbers with nonempty verified excerpts. A leader or winner requires a
cited turn that recorded a forecast for that exact label before inspection.
A discovery observation may be cited as context but cannot satisfy that
condition alone. Coverage, independence and sufficiency are model judgements.
Repeated excerpts of one material share one source. Project metadata from
[FND-R224](../findings/findings.md) may inform an inquiry but cannot substitute
for a cited turn. These roles confer no Project publication or Audit authority.
Run-local labels are never resolved as Audit hypotheses. An Audit check uses
its own assignment under [AWC-R133](../audits/worker-completion.md).

**ART-R159.** The `inquiry-review@1` toolset exports only `read_inquiry` and
`finish_inquiry` with the same arguments, evidence checks, pinned history,
publication and lost acknowledgement reconciliation as ART-R156 through
ART-R158. Its prepared `finish_inquiry` declares the current Stage's
`review` Artifact in the sole `review` output slot as a terminal write under
[WRK-R210](../execution/worker.md). Only `read_inquiry`,
`list_project_findings` and `read_project_finding` may accompany this writer.
The receipt confirms storage. The saved Artifact carries the decision, reason
and evidence for both sufficient and insufficient outcomes. The original
`text-artifacts@1` writer continues to allow a subsequent model response.

**ART-R160.** The `inquiry-design@1` toolset exports `read_inquiry`,
`propose_questions` and `request_review`. Both typed decision functions
share one prepared owner for the current namespace's `decision` Artifact in
the sole required output slot `decision` under [WRK-R210](../execution/worker.md).
Use the same readers as ART-R159. Keep the menu groups, discovery with empty
predictions, pinned input, validation, publication and acknowledgement
reconciliation of ART-R156 through ART-R158. Review requires an observation.
A single confirmed menu or review request ends the invocation immediately.
Do not perform a text handoff or a structured continuation. Preserve the
ordinary behavior of the tools on `text-artifacts@1`. The selector consumes
only a menu from the exact accepted revision under [SOP-R46](../execution/server-operations.md).

**ART-R161.** The default binding policy is persistent. Only a trusted
transactional writer may request temporary retention at creation in a
private Run namespace. Never select retention from a name, media type,
producer or age. Validate the private boundary for admission. Expose no
policy parameter through the public, Worker or Workflow contracts.

A temporary binding is frozen at its only revision. Store the immutable
policy on that revision alongside its existing exact hold count. Commit
creation with the initial strict exact holder or roll back both. A net
transfer of holders keeps the binding open. The final release closes it
under the same revision lock. Refuse further access, replacement, replay
and acquisition even before collection. Apply the lifetime insert charge
of ART-R118 and [DEL-R70](retention-and-deletion.md). Retain the identity
until Run purge to prevent reuse. Keep ordinary persistent history,
including frozen zero-hold bindings, under ART-R122 through ART-R127.

**ART-R162.** Reserve the Run namespace `checkpoints` for
[CTL-R182](../execution/control-plane.md). Exclude its entries before
pagination even for ordinary owner listings. Hide exact and current
reads, metadata, history, lineage, prefix access, forks, previews and
exports. Ordinary tools, bindings, results and writes cannot name it.
A sibling allocation cannot redeem a reference.

Store the encrypted snapshot as a temporary frozen Run artifact and its private
identity on the Run in one transaction. Reconcile a lost write receipt
against the source, allocation, invocation and keyed digest of the bytes.
Return the same exact pin on a match despite randomized encryption.
Reject any conflict without producing a second revision.

When a second pause is enabled store a temporary encrypted manifest
with the replacement header and an ordered list of one or two event
parts. Each new part uses its own temporary frozen revision authenticated
against Run, source and digest. Reuse an exact held part only within the
same conversation. Reserve space for the new revisions before releasing
the old ones. Recheck the root and parts on replay. Apply
[DEL-R69](retention-and-deletion.md) to the entire set.
