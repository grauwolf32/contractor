# Configuration catalog

Requirement prefix: `CAT` · [Specification index](../README.md)

## Purpose and scope

This document owns the configuration catalog: the configuration kinds and
instruction resources, the operator and managed configuration roots and their
fixed subtrees, the manifest envelope and the `(kind, name, version)` lookup
key, the `<id>@<version>` selector grammar, all-or-nothing loading and
validation, the resolution of selectors and instruction refs into the Run
snapshot, immutability of published versions and the shipped catalog digest lock
for the shipped catalog, managed publication of new versions, and catalog
discovery on the listing endpoints. It also owns
WorkflowCatalog and the in-process AgentTemplateCatalog configuration
boundary.

It leaves to other documents:

- Workflow content: Stages, transitions, Agent bindings, input and output
  slots, Stage `objective` and the placement of `instructions`, and the
  `presentation` metadata: [Workflows](workflows.md).
- AgentTemplate and ModelPolicy content, their canonical
  digests, consumer compatibility and executionConfig layering:
  [AgentTemplates](agent-templates.md).
- LLMGatewayConfig, LLM credentials, RuntimeConfig and runtime labels:
  [Runtime configuration](runtime-config.md).
- The WorkflowRun resource, the Run creation transaction and the Run snapshot
  as a resource: [Runs](../execution/runs.md).
- Agent Skill sources and SkillCatalog: [Skills](../tools/skills.md).
- AuditProfile content, its Audit API read projection and the Audit standard
  catalog: [Audits](../audits/audits.md).
- Deployment of the managed root, including memory-backed volumes:
  [Operations](../operations/operations.md).
- Pagination, idempotency and the error envelope shared by every resource:
  [Public API](../api/public-api.md).
- Planner budgets: [Planners](../execution/planners.md).

## Concepts

Terms are defined once in the [glossary](../glossary.md).

| Term | Meaning here |
| --- | --- |
| Operator root | The operator/bootstrap configuration root, normally read-only. |
| Managed root | The Server-managed configuration root that receives UI publications. |
| Configuration namespace | The single logical namespace formed by the operator root and the managed root together. |
| Configuration set | The complete validated and resolved in-memory configuration that the Server serves. |
| Manifest | One YAML configuration document with the envelope `apiVersion`, `kind`, `metadata` and `spec`. |
| Lookup key | `(kind, metadata.name, metadata.version)`, the identity of a manifest. |
| Selector | The compact `<id>@<version>` authoring and API lookup value. |
| Instruction resource | A UTF-8 text resource below `instructions/`, identified by its normalized logical path rather than by a lookup key. |
| Instruction ref | The normalized configuration-root-relative path of an instruction resource, such as `instructions/openapi/planner.md`. |
| WorkflowCatalog | The Server component that loads and validates Workflows and resolves their selectors and instruction refs. |
| AgentTemplateCatalog | The in-process Server configuration boundary that resolves AgentTemplate selectors to exact refs and bodies. |
| Managed publication | The atomic, create-only addition of a new immutable Workflow, ModelPolicy or LLMGatewayConfig version to the managed root and the configuration set. |
| Draft | A clone of a published configuration whose typed fields are edited in the Operations authoring flow; it is not executable configuration. |
| Catalog source fingerprint | The SHA-256 fingerprint of the immutable catalog source a listing result was built from. |
| Shipped catalog | The operator-root manifests and instruction resources that the repository ships under `configs/`; pinned by its committed digest lock (CAT-R74). |

## Model

### Configuration roots and subtrees

Default root paths (CAT-R1, CAT-R2):

```text
/etc/contractor/configs/       operator/bootstrap root, normally read-only
/var/lib/contractor/configs/   Server-managed root for UI publications
```

Subtree layout of each root (CAT-R4):

```text
configs/
  workflows/          # Workflow YAML manifests
  agent-templates/    # AgentTemplate YAML manifests
  model-policies/     # ModelPolicy YAML manifests
  llm-gateways/       # LLMGatewayConfig YAML manifests; never secret values
  audit-profiles/      # operator-authored resolved multi-Run Audit programs
  instructions/       # UTF-8 instruction resources
  sandbox-environments.json  # optional, operator root only
```

```mermaid
flowchart LR
  OP["Operator root<br/>(operator/bootstrap, normally read-only)"] --> NS
  MG["Managed root<br/>(UI publications)"] --> NS
  NS["One logical configuration namespace<br/>duplicate key or instruction path: whole set invalid"] --> L1
  L1["1. load and validate<br/>ModelPolicies, LLMGatewayConfigs"] --> L2
  L2["2. resolve AgentTemplates"] --> L3
  L3["3. resolve Workflows<br/>(selectors, instruction refs)"] --> V{"every manifest, instruction ref<br/>and cross-document selector valid?"}
  V -- yes --> P["publish the complete configuration set"]
  V -- no --> N["publish nothing"]
```

### Configuration kinds

Each YAML subtree holds exactly one kind. Content, digest and consumer rules
belong to the owning document; this catalog owns only loading, identity and
publication.

| Kind | Subtree | Authored by | Identity carried into a Run | Content owner |
| --- | --- | --- | --- | --- |
| Workflow | `workflows/` | operator or managed publication | exact `(name, version)`; no Workflow digest, the Run snapshot is the execution authority (CAT-R34) | [Workflows](workflows.md) |
| AgentTemplate | `agent-templates/` | operator | `AgentTemplateRef(template_id, version, digest)` ([TPL-R57](agent-templates.md); summarizer included in the digest: [TPL-R52](agent-templates.md)) | [AgentTemplates](agent-templates.md) |
| ModelPolicy | `model-policies/` | operator or managed publication | `ModelPolicyRef` with digest ([TPL-R34](agent-templates.md)) | [AgentTemplates](agent-templates.md) |
| LLMGatewayConfig | `llm-gateways/` | operator or managed publication | digest-bearing ref ([RCF-R26](runtime-config.md)) | [Runtime configuration](runtime-config.md) |
| AuditProfile | `audit-profiles/` | operator; accepted only from the operator root (CAT-R8) | see [Audits](../audits/audits.md) | [Audits](../audits/audits.md) |
| instruction resource | `instructions/` | operator | `ResolvedInstructions` ref and digest (CAT-R41) | this document |

RuntimeConfig versions and label bindings are stored in PostgreSQL and add no
configuration subtree; RuntimeConfig uses the selector grammar of this
document ([RCF-R78](runtime-config.md), [RCF-R79](runtime-config.md)).

### Instruction refs

Authoring and resolved forms of an instruction reference are distinct:

```python
class InstructionsRef(BaseModel):
    ref: str


class ResolvedInstructions(BaseModel):
    ref: str       # normalized configuration-root-relative ref
    digest: str    # "sha256:" + 64 lowercase hexadecimal characters
    text: str
```

### Selector resolution

```mermaid
flowchart LR
  WS["Workflow selector<br/>(Run creation)"] -->|WorkflowCatalog| WD["exact Workflow document<br/>(metadata.name, metadata.version)"]
  PL["planner"] -->|PlannerFactory registry| PR["(planner_id, version)<br/>implementation ref"]
  TP["Agent binding template"] -->|AgentTemplateCatalog| TR["AgentTemplateRef(template_id, version, digest)<br/>+ validated body"]
  IR["instructions.ref"] --> RI["ResolvedInstructions<br/>(ref, digest, text)"]
  WD --> SN["immutable Run snapshot"]
  PR --> SN
  TR --> SN
  RI --> SN
```

### Managed publication

The Operations authoring flow is conceptually:

```text
published configuration
  -> clone as draft
  -> edit typed fields
  -> validate references and consumer compatibility
  -> publish new immutable name@version + digest
```

```mermaid
sequenceDiagram
  participant C as Client
  participant S as Server
  participant F as Managed root
  participant M as In-memory configuration set
  C->>S: publish manifest (Idempotency-Key)
  S->>S: acquire the single configuration-publication lock
  S->>S: normalize and validate the union of operator, managed and candidate manifests
  S->>F: write canonical YAML to a same-directory temporary file, flush
  S->>F: hard-link the stable name (never replaces an entry), remove the temporary name, flush the parent directory
  S->>M: atomically swap the configuration snapshot
  S-->>C: success, only after file and snapshot are both published
```

## Requirements

### Configuration roots

**CAT-R1.** Published YAML is the source of truth for the
configuration kinds loaded from the configuration roots. The Server has two
configured roots, an operator/bootstrap root
and a separate Server-managed publication root, which form one logical
configuration namespace.

**CAT-R2.** The root paths are deployment defaults, not
hard-coded identities. Local development may point both roots at
workspace-specific directories.

**CAT-R3.** The executable settings are
`--operator-config-root` / `CONTRACTOR_OPERATOR_CONFIG_ROOT` and
`--managed-config-root` / `CONTRACTOR_MANAGED_CONFIG_ROOT`. When the managed
root is omitted, local configuration derives a sibling `managed-configs/`
directory from the final operator-root path.

### Subtrees

**CAT-R4.** Both roots use the same six fixed manifest/resource
subtrees: `workflows`, `agent-templates`, `model-policies`, `llm-gateways`,
`audit-profiles` and `instructions`.

**CAT-R5.** The operator root may also hold the non-YAML source
subtrees `configs/skills` and `configs/audit-standards`. `configs/skills` holds
the reviewable built-in Agent Skill sources; their role in SkillCatalog
population and their lifecycle are owned by [Skills](../tools/skills.md)
([SKL-R48](../tools/skills.md), [SKL-R55](../tools/skills.md)).
`configs/audit-standards` holds the curated Audit standard packages, one
`standard.json` per package directory; that catalog is owned by
[Audits](../audits/audits.md) ([AUD-R49](../audits/audits.md)).

**CAT-R91.** The operator root may contain one strict
`sandbox-environments.json` array of 1–128 distinct entries under the
catalog file size limit. Each entry contains only `ref` (an exact selector,
at most 256 bytes) and one or both of `amd64`, `arm64` (distinct Linux OCI
platform manifest digests, `sha256:` and 64 lowercase hex characters).
Each resolved value is locked as `sandbox-environments/<id>@<version>`.
Managed publication can reference installed environments under
[WFL-R116](workflows.md). It cannot publish a mapping. A digest change
requires a fresh identity and a new version of its consuming Workflow.

**CAT-R6.** Toolsets, SandboxProfiles, WorkerRuntime
factories and Planner factories are registered code plus Server-visible
descriptors, not configuration subtrees.

**CAT-R79.** The Server holds one registry of these descriptors, built into
its binary. Loading the configuration set, decoding a persisted Workflow
snapshot (CAT-R78) and Runtime Agent placement check a selection against that
registry, and no caller supplies another. Each PlannerFactory descriptor
states whether its Stage binds exactly one logical Agent or one or more
([LIM-PLN-1](../platform/limits.md), [LIM-PLN-2](../platform/limits.md)),
whether the Planner runs without a model, so that its Stage has no Planner
`executionConfig`, and whether each Stage result comes from a namespace of one
of the Stage's Agents ([WFL-R61](workflows.md)). A persisted snapshot whose
Stage selects a Planner the registry does not contain is invalid on read. The
Server composes exactly one PlannerFactory for each descriptor and does not
start when a descriptor has no factory or a factory has no descriptor. Code
that applies a rule to one Planner names it through the registry's Planner
selectors, never through a string literal. The Server applies the single-Agent
and result-source facts for both draft checks and publication.
`api/testdata/planner-fact-cases.json` holds the resolver to the registry.
Studio checks selector syntax locally under [UI-R259](../ui/ui.md).

### Manifest files

**CAT-R7.** The local loader recursively discovers regular files
ending in `.yaml` below the YAML manifest subtrees `workflows`, `agent-templates`,
`model-policies`, `llm-gateways` and `audit-profiles`, in
either root.

**CAT-R8.** AuditProfile manifests are accepted only from the
operator root. The managed `audit-profiles` subtree remains empty, and no
generic configuration publication kind is added for AuditProfile
([AUD-R25](../audits/audits.md)).

**CAT-R9.** Each file contains exactly one non-empty YAML document; a
multi-document stream is invalid.

**CAT-R10.** A manifest's `kind` must match its subtree.

**CAT-R11.** The loader rejects duplicate YAML mapping keys and
validates the exact schema selected by `apiVersion` and `kind` rather than
retaining unknown fields.

**CAT-R12.** Every YAML manifest has the envelope `apiVersion`,
`kind`, `metadata` and `spec`. `metadata` contains the mandatory `name` and
`version`, which use the selector `id` and `version` grammars respectively
(CAT-R18).

**CAT-R77.** The loader reads each discovered YAML manifest and instruction
resource with at most 4 MiB per file ([LIM-CAT-5](../platform/limits.md)). It
opens the root and every path component below it again without following a
symlink, so a link or a non-regular file swapped in after discovery is refused
rather than followed. A larger file, or a path that no longer reaches a regular
file, invalidates the complete configuration set. The same reads apply at
startup, on the reload before a managed publication and in `config validate`.

### Identity

**CAT-R13.** The configuration lookup key is
`(kind, metadata.name, metadata.version)`; for a Workflow this is its exact
configuration key `(name, version)`. A YAML document's identity comes from its
lookup key, not from its file name: file name and nesting below the kind
subtree are organizational only.

**CAT-R14.** No YAML manifest may depend on a local absolute
path, inode or file name for its identity.

**CAT-R15.** Two files with the same lookup key, in one root or
across both roots, make the complete configuration set invalid. There is no
root precedence, no implicit override and no last-writer-wins overlay.

**CAT-R16.** Instruction resources follow a different identity
rule: the identity of an instruction resource is its normalized logical path
below `instructions/`, such as `instructions/openapi/planner.md`, and that path
is the ref embedded into the resolved parent document. Instruction resources
need not be YAML and are not indexed by `kind/name/version`.

**CAT-R17.** The two roots also form one instruction namespace:
the same normalized path in both roots is invalid rather than an override.

### Selectors

**CAT-R18.** The Workflow selector accepted when creating a
Run, the `planner` field and every Agent binding's `template` field use the same compact authoring syntax and
grammar:

```text
<id>@<version>
```

```text
id      = [a-z][a-z0-9_-]*
version = [A-Za-z0-9][A-Za-z0-9._+-]*
```

**CAT-R19.** A selector contains exactly one `@`, and both parts
are non-empty; whitespace and `/` are consequently invalid.

**CAT-R20.** A configuration id has at most 128 characters
([LIM-CAT-1](../platform/limits.md)) and a version at most 64 characters
([LIM-CAT-2](../platform/limits.md)), as in the public
`ConfigurationName`, `ConfigVersion` and `Selector` schemas. The Server, the
schemas, the Runtime and the UI share the cases in
[`config-identity-cases.json`](../../../api/testdata/v1alpha1/config-identity-cases.json).

Rationale: the version grammar keeps `+` because Audit standard versions,
which AuditProfiles reference through it, allow it.

**CAT-R21.** Version comparison is opaque, case-sensitive
exact equality; Contractor does not interpret semantic-version ordering.

**CAT-R22.** `latest`, version ranges and an omitted version are
invalid.

**CAT-R23.** A selector is an authoring and API lookup
value only, never the complete durable execution identity.

### Loading and validation

**CAT-R24.** Configuration loading and UI publication are
all-or-nothing: the Server publishes no partially resolved in-memory
configuration set if any manifest, instruction ref or cross-document selector
is invalid ([FAIL-CAT-1](../platform/failure-model.md)).

**CAT-R25.** The Server first loads and validates ModelPolicies and
LLMGatewayConfigs, then resolves AgentTemplates,
and finally resolves Workflows. LLMGatewayConfig schema and digest validation
before `executionConfig` resolution is specified in
[RCF-R26](runtime-config.md).

**CAT-R26.** At startup the Server loads the complete union of both roots.

**CAT-R71.** At startup WorkflowCatalog loads, parses and validates the
Workflow definitions into internal DTOs.

**CAT-R72.** There is no hot reload of configuration files.

**CAT-R27.** AgentTemplateCatalog is an in-process Server configuration
boundary in the single-VM baseline. It loads through the shared all-or-nothing
configuration root; it is not a new network service, Kubernetes CRD or runtime
service locator.

**CAT-R70.** Cross-document validation rules owned elsewhere are part of the
same all-or-nothing load, for example: each model consumer rejects a ModelPolicy
missing one of its required finite limits ([TPL-R27](agent-templates.md)); and
configuration validation rejects a code-analysis Worker binding without a Stage
`context.workspace` ([CAN-R17](../tools/code-analysis.md)).

### Selector resolution and the Run snapshot

**CAT-R28.** At Run creation WorkflowCatalog resolves the
supplied Workflow selector to the exact Workflow document whose
`metadata.name` and `metadata.version` match it.

**CAT-R29.** WorkflowCatalog resolves `planner` through the
configured PlannerFactory registry to an exact `(planner_id, version)`
implementation ref.

**CAT-R30.** WorkflowCatalog resolves each `template` through
AgentTemplateCatalog to an exact `AgentTemplateRef(template_id, version,
digest)` and a validated template body.

**CAT-R31.** WorkflowCatalog resolves each inline escalation override against
its Stage and pins the normalized override and effective configuration in the Run
snapshot ([TPL-R86](agent-templates.md)). Standard YAML anchors and aliases may
reuse a block within the same Workflow document; there is no independently
published escalation configuration or cross-file configuration reference.

**CAT-R32.** An unknown or ambiguous selector makes the
Workflow invalid.

**CAT-R33.** Creating a Run stores the complete validated,
dependency-resolved and normalized Workflow snapshot used by that Run: its
resolved Planner
factory refs, the exact digest-bearing AgentTemplate, ModelPolicy,
LLMGatewayConfig dependencies, every resolved
execution configuration, the resolved instruction dependencies
(CAT-R43) and the exact Agent Skill artifact refs and digests
selected under [Skills](../tools/skills.md). Later file or
current-Skill-binding edits cannot change the Run's graph or active execution
contract.

**CAT-R34.** The durable Run snapshot, rather than a separately
computed Workflow digest, is the execution authority for its Run. No Workflow
digest exists; Workflow `presentation` metadata does not add one
([WFL-R13](workflows.md)).

**CAT-R35.** Scheduler never consults configuration files to
reinterpret a Run and never re-resolves the authoring selector strings while
executing it.

**CAT-R76.** A Run's Workflow snapshot is at most 2 MiB
([LIM-CAT-4](../platform/limits.md)), counted in bytes of the Server's JSON
encoding of the resolved Workflow (CAT-R33), never in the text PostgreSQL
returns for the stored `jsonb`, which spaces separators and expands numbers.
WorkflowCatalog rejects a Workflow whose resolved catalog snapshot exceeds
the bound, so the configuration set does not load (CAT-R24). Run Workflow
resolution measures the snapshot after materializing captured execution defaults
and before any credential lookup, so Run creation, eval preflight and the
repeat draft reject an oversized snapshot before a Run exists; `POST /v1/runs`
answers the permanent `400 invalid_request` and stores nothing. Audit-managed
Run creation measures its pinned Workflow again, and the Run store refuses to
insert a larger snapshot. The Scheduler measures a stored snapshot the same way
after decoding it, so every snapshot accepted at creation stays executable; a
stored snapshot over the bound fails its Run as `unsupported_workflow_shape`
([SCH-R102](../execution/scheduler.md)).

Rationale: the bound was once checked only on the Scheduler's read, after
`202`, and against the longer `jsonb` text; one measure at every point keeps
acceptance and execution consistent.

**CAT-R78.** Every reader of a persisted Workflow snapshot decodes it strictly
and applies the complete Workflow graph validation WorkflowCatalog applies at
load; a snapshot that fails it is invalid on read. The check belongs to the
decoder, so no reader skips it and none repeats it.

### Instruction resources

**CAT-R36.** The authoring `instructions` object contains exactly one
`ref`. It is not an ArtifactRef and is never resolved through UserScope or
RunScope; it names a UTF-8 text resource under the configured `configs/` root.

**CAT-R37.** The normalized ref is a non-empty `/`-separated
relative path. Absolute paths, URI schemes, backslashes, empty segments, `.`
segments and `..` segments are invalid.

**CAT-R38.** A local configuration loader rejects a symlink whose
resolved target escapes the configured root.

**CAT-R39.** WorkflowCatalog resolves the ref while loading the
Workflow, requires non-empty text, and records the normalized ref, the content
digest and the resolved text.

**CAT-R40.** The loader first verifies that the source bytes decode
as strict UTF-8 and that the decoded text is not whitespace-only.

**CAT-R41.** The instruction digest is SHA-256 over the exact
source bytes, encoded as `sha256:<64 lowercase hex>`. The loader performs no
Unicode, line-ending, BOM or trailing-newline normalization before hashing, so
the stored text and digest identify exactly the bytes loaded from the
configuration resource.

**CAT-R42.** Apart from the per-file read bound of CAT-R77, no separate
maximum size applies to an instruction
resource: it is an operator-authored file under the configuration root, loaded
once at startup, and its only content rule is non-empty strict UTF-8. Every
Workflow that embeds it must still fit its snapshot bound (CAT-R76), and the
Planner budget must carry the rendered text
([Planners](../execution/planners.md)); together they bound a used instruction
in practice.

**CAT-R43.** WorkflowCatalog does not read the instruction file
again while creating or executing a Run. The complete resolved instruction
dependency is embedded in the immutable Run snapshot, so editing or deleting
the configuration resource cannot change an existing Run
([LIFE-CAT-2](../platform/lifecycle.md)).

### Deployment model compilation

**CAT-R80.** Deployment sources under `deploy/models/` separate immutable
profiles (`catalog/<id>.yaml`) and versioned budgets and generation
parameters (`roles.yaml`) from `selection.yaml`. The latter must supply
only `initialSelection` for first installation ([OPS-R224](../operations/operations.md)).
Profiles name API-key environment variables symbolically. No credential
values or live concurrency settings belong in these inputs. Generation emits
exact model-specific policies, digest-qualified LiteLLM routes and a safe
model-choice catalog. A route cannot establish a provider weights revision
([EVM-R61](../evals/managed-evals.md)).

**CAT-R89.** The compiler must publish the full set of exact inference
aliases per profile in the internal model-choice catalog, including the
compactor when compatible (LIM-CAT-16). Keep this index separate from the
selectable role map. Validate uniqueness and exact agreement with the
generated policies and route metadata at load. Each effective alias,
including one reused by an authored policy, maps to exactly one profile.
Never parse an alias suffix, derive capacity from an upstream name or split
capacity by credential or role. Reject ambiguous mappings, unknown executable
aliases and drift at validation and publication. A role policy used only
as an inherited budget contributes no inference alias. A deployment with
no compiled catalog uses [OPS-R50](../operations/operations.md).

**CAT-R90.** Changing a valid bootstrap choice, including one role override,
must leave every other output and the catalog fingerprint unchanged.
The generator must never reconstruct standard policy manifests from this
choice. Existing standard policy bodies and their locked Workflow closures
remain immutable catalog inputs (CAT-R74). A standard role reference
identifies its budget by exact role ID and version. Validate budget agreement
independently of profile capacity and resolve each eligible role and selected
profile into the exact model-specific policy at new execution resolution
([TPL-R111](agent-templates.md)). A changed budget requires a new version
and new consuming manifests. Never edit an existing role policy, infer a
match across versions or generate a policy per Project.

**CAT-R81.** Model compilation accepts at most 32 profiles (LIM-CAT-6), reads
at most 64 KiB per source (LIM-CAT-7), and generates policies for Planner,
Worker, summarizer, Audit completion Worker and compactor. The first four roles
participate in deployment selection; compactor selection belongs to execution
configuration. The optional Assistant selection uses the Worker policy,
budget and route for the selected profile. The compiler generates up to five compatible model-specific
policies per profile plus the catalog and route file (LIM-CAT-8); cleanup examines at most 256 generated policy files to recover
an interrupted generation (LIM-CAT-9). Unknown fields, duplicate keys, YAML
indirection, invalid capabilities/budgets, unsafe endpoints, missing selections
and symlink targets reject generation before writes. A role's output budget
must fit the selected model's declared output capacity and context. Context and
cumulative spend remain separate; compilation changes no AgentTemplate summary
trigger, tool, instruction or Workflow reference. Individual replacements are
atomic; check mode detects an interrupted multi-file write or drift and the
operator reruns generation before deployment. Generation never contacts a
provider or changes a running service. The role-policy directory dedicated to
generation contains no operator-authored files; unexpected files prevent cleanup.
Upstream API bases require HTTPS, except an explicitly selected `lm_studio/`
provider may use HTTP with a loopback, RFC1918 or IPv6 ULA literal, `localhost`
or `host.containers.internal`. Public and arbitrary DNS HTTP endpoints are
rejected. Both schemes forbid embedded credentials, query and fragment, and
require a valid nonzero port when present. This is offline profile validation;
the operator owns network reachability and any local tunnel lifecycle.

**CAT-R82.** Profile IDs use lowercase ASCII letters/digits, dots and hyphens,
start with a letter or digit and have the [LIM-CAT-10](../platform/limits.md)
bound. The compiled catalog is bounded by [LIM-CAT-11](../platform/limits.md),
validated against exact deployed policies at load, and contains no credentials.
Generated model aliases must fit the existing public model-name bound. The
catalog's bootstrap selection initializes durable Server settings under
[OPS-R224](../operations/operations.md); changing files does not overwrite a
saved selection. Deployed routes and policies needed by pinned executions must
remain available until those executions no longer need them. Registration
and removal of profile identities must obey [OPS-R228](../operations/operations.md).
A removed profile referenced only by an ordinary Project preference makes
that preference unavailable under [PRJ-R108](../artifacts/projects.md).

### Immutability

**CAT-R44.** A configuration version published at runtime is
immutable and is never edited in place. Managed publication is create-only: a
publication that reuses an existing identity with different content conflicts
(CAT-R59), and it never replaces an identity that the operator root defines,
even with identical content (CAT-R46). Content that the Server seeds from the
operator root at runtime keeps its own drift checks: bundled Skill sources
([SKL-R54](../tools/skills.md)) and Audit standard packages, whose changed
content needs a new version ([AUD-R54](../audits/audits.md),
[AUD-R55](../audits/audits.md)). The shipped catalog also follows CAT-R74. For ModelPolicy and LLMGatewayConfig see also
[TPL-R36](agent-templates.md); for Workflow `presentation` metadata see
[WFL-R12](workflows.md).

The user-authorized offline pre-production reset on 2026-11-23 retains only
the latest supplied definitions, resets their versions and references to `1`,
and rebuilds the shipped lock. It removes obsolete instructions and selector
history. This one-time source reset requires a fresh demo database; it does not
add aliases, alter exact selection, or relax runtime publication immutability.

**CAT-R74.** The shipped catalog has a committed `catalog.lock.json` with
schema `contractor.catalog-lock/v1` and an `entries` object mapping
`<subtree>/<name>@<version>` to a `sha256:` digest. Instruction entries use
their existing `instructions/<path>` identity. The lock covers Workflow,
AgentTemplate, ModelPolicy, LLMGatewayConfig, AuditProfile, sandbox environments and instruction
resources in the operator root; managed resources, bundled Skills and Audit
standard packages retain their existing immutable publication mechanisms.

AgentTemplate, ModelPolicy, Gateway and instructions use their existing
canonical digests. Workflow and AuditProfile entries pin their resolved
execution closures, so changes to their dependencies also require new
identities. A changed instruction gets a new path; callers select that path in
new manifest versions. The file has the 4 MiB bound of LIM-CAT-5 and strict JSON
validation, including duplicate-key and unknown-field rejection.

Every configuration load, Server startup and publication reload verifies a
present lock. Missing current entries and changed digests reject the complete
load; a rejected reload retains the prior snapshot. Unlocked custom operator
roots are allowed explicitly, with Run snapshots and Eval selection digests
remaining their exact-content authority. Release validation invokes
`config validate --root ./configs --require-catalog-lock`, which also refuses
a missing lock. This replaces the pre-production in-place editing exception.

`config lock --root <operator-root>` is an offline single-writer operation. It
validates the ordinary roots, bundles and model choices, adds new identities,
and atomically writes the complete bounded lock. It refuses to replace an
existing digest and retains removed identities so they cannot be reused with
different content. Validation failures leave the previous file untouched;
a failed filesystem flush may be retried after inspecting the file. The
command makes no network calls and leaves no background work.

A retained digest reserves an identity without publishing it. Removing a
shipped manifest leaves separately published copies untouched. If an exact
Workflow is absent from the effective catalog, Repeat reports
`workflow_unavailable`. Test fixtures never participate in default discovery.

Run snapshots retain complete resolved Workflows and digest-bearing refs.
Started Audits retain their pinned closures, and managed Eval rejects changed
selection digests with `eval_pin_mismatch`. Locking does not change existing
Run snapshots or those checks.

**CAT-R45.** AgentTemplate and instruction resources are operator-authored
and read-only. Managed publication accepts Workflow, ModelPolicy and
LLMGatewayConfig manifests; Workflow uses its existing Workflow API.

**CAT-R46.** At runtime Operations may create a new immutable Workflow,
ModelPolicy or LLMGatewayConfig version only in the managed root, through managed
publication; it cannot replace an existing identity.

**CAT-R47.** Operations lists the version-indexed configuration
kinds. Instruction refs and digests are visible through their consuming
resources, and the Catalog adds the exact-template instruction read
([TPL-R104](agent-templates.md)).

**CAT-R48.** UI publication is create-only: it cannot edit,
replace, disable or delete an existing published identity
([LIFE-CAT-1](../platform/lifecycle.md)).

**CAT-R49.** An implementation must not approximate retirement by
silently hiding a file that is still referenced by a Workflow or Run.

**CAT-R50.** Drafts are not executable configuration and may be stored
separately without becoming a source of truth.

### Managed publication

**CAT-R51.** Publication atomically adds a complete validated
version to the Server's current configuration set. Readers observe either the
set before publication or the set including the new version, never partial
dependency resolution. Before creating a managed file, the shared publisher
rejects a canonical target path already occupied in the operator subtree, even
when that file declares another identity; a rejected publication writes nothing
and leaves both roots reloadable.

**CAT-R52.** Publication does not mutate an existing version and
does not require re-resolving existing Runs.

**CAT-R53.** The startup file loader is a valid bootstrap
and import path but is not by itself sufficient for writable Operations UI
behavior.

**CAT-R54.** For one publication the Server, in order:

1. acquires the single configuration-publication lock;
2. normalizes the document and validates the complete union of operator,
   managed and candidate manifests, including refs, consumer compatibility and
   digests;
3. commits the normalized request binding in the existing immutable
   `mutation_receipts` through `KeyedMutation` (PER-R24); a failed or ambiguous
   commit returns an error before any filesystem mutation;
4. writes the canonical YAML durably into the managed kind subtree
   (CAT-R55);
5. atomically swaps the in-memory configuration snapshot.

**CAT-R55.** The Server writes the canonical YAML to a new
same-directory temporary file in the managed kind subtree and flushes it,
atomically creates the stable name with a hard link that never replaces an
existing entry, removes the temporary name and flushes the parent directory.

**CAT-R56.** The link and unlink steps use descriptor-relative
`linkat`/`unlinkat`, which support Linux and macOS.

**CAT-R73.** The managed filesystem must support hard links
([OPS-R10](../operations/operations.md)).

**CAT-R57.** No successful response is returned before the
file and the in-memory snapshot are both published.

**CAT-R58.** A crash after file publication but before the
snapshot swap is recovered by the ordinary startup load. A temporary `.tmp`
name left by a crash between link and unlink is ignored by that loader
([FAIL-CAT-2](../platform/failure-model.md),
[LIFE-CAT-3](../platform/lifecycle.md)).

**CAT-R59.** Publication requires an `Idempotency-Key`, bound durably to the
normalized request across all managed configuration kinds, actors and Server
restarts. Another identity, kind or body under a bound key is the permanent
`409 idempotency_conflict`. An identical retry finishes a reserved publication
or returns that published version. A fresh key replaying the same version is
also bound durably. The same identity with different normalized content under
a fresh key conflicts with permanent `409 configuration_conflict`. Validation
and drift rejection reserve no key ([FAIL-CAT-2](../platform/failure-model.md)).

**CAT-R75.** Before each publication the Server reloads both roots and
compares the union with its current snapshot. The union may differ only by
managed versions whose durable link this Server made without swapping its
snapshot, because a later publication step failed, and by the identical version
the request retries; the Server adopts those exactly as the startup load would
(CAT-R58); its key was already committed before the durable link. Any other
difference is configuration drift: an edited, added or removed operator-root
file, or a managed file the Server did not write. Drift fails the publication
with `409 configuration_drift`, `retryable` false, and publishes nothing
([FAIL-CAT-2](../platform/failure-model.md)). Publication resumes without a
restart once the roots match the loaded snapshot again; restoring the changed
files is the recovery for an in-place edit, which CAT-R44 forbids. A restart
instead loads and validates the roots as they are (CAT-R24).

**CAT-R60.** YAML owns the published configuration and its startup recovery;
PostgreSQL owns the immutable key-to-request binding, not publication success
or an audit record. A committed receipt may precede the manifest; cancellation
or failure after reservation does not release the key. Retrying the identical
request finishes or replays publication. Receipts are never purged, matching
managed identity retention, and each lookup reads one key; no process-local
key dictionary grows with replay keys. This existing receipt mechanism avoids
a separate publication table and the crash window of recording a key after
YAML. Revisit this ordering only if publication gains a common transactional
owner for both the manifest and key (PER-R24).

**CAT-R61.** The client never supplies a filesystem path. The
Server derives a stable relative path from the validated kind, name and
version and creates parent directories inside the dedicated managed root.

**CAT-R62.** The Server rejects symlinks and any resolved escape from
the managed root. Temporary and final creation use exclusive, no-follow
semantics; an existing destination is handled only by the idempotency
comparison (CAT-R59).

### Catalog discovery

**CAT-R63.** Catalog discovery is performed by the Server
before pagination. `GET /v1/workflows` and `GET /v1/configurations/{kind}`
accept an optional `q` of at most 200 Unicode code points
([LIM-CAT-3](../platform/limits.md)) and an optional exact `name`.

**CAT-R64.** The Server trims Unicode whitespace around `q`,
normalizes it to NFC, applies Unicode case folding and then performs literal
substring matching; no wildcard or regular-expression syntax is interpreted.
An empty normalized query is equivalent to omission.

**CAT-R65.** Workflow matching covers the exact name, the opaque
version and the available authored `presentation.displayName` and
`presentation.description`. Configuration matching covers the exact name, the
opaque version and an available safe authored description, notably
`AgentTemplate.description`.

**CAT-R66.** `name` uses the ordinary exact configuration-name
grammar (CAT-R18) and never implies latest-version selection.

**CAT-R67.** Filtering precedes the bounded keyset pagination
([Public API](../api/public-api.md)). A continuation cursor is bound to the
normalized query, the exact-name filter and a SHA-256 fingerprint of the
immutable catalog source used to build that result. The Server computes each
fingerprint once, when it builds a configuration snapshot at load or
publication, and takes a page's resources from that same snapshot; a page read
neither copies nor encodes the whole catalog.

**CAT-R68.** Reusing a cursor with another query, kind or catalog
snapshot is a bounded `400 invalid_request`; the client restarts from the
first page.

**CAT-R69.** Versions remain opaque strings ordered by the
existing exact selector order.

## Interfaces

- `GET /v1/workflows` and `GET /v1/configurations/{kind}`: catalog discovery
  parameters `q` and `name` and cursor binding (CAT-R63 to
  CAT-R69).
- Managed publication of Workflow, ModelPolicy and LLMGatewayConfig versions, with a
  required `Idempotency-Key` (CAT-R45,
  CAT-R59).
- The public `ConfigurationName`, `ConfigVersion` and `Selector` schemas in
  [`contractor-public-v1.yaml`](../../../api/openapi/contractor-public-v1.yaml)
  and the shared cases in
  [`config-identity-cases.json`](../../../api/testdata/v1alpha1/config-identity-cases.json)
  (CAT-R20).
- The AgentTemplate instruction read: [TPL-R104](agent-templates.md).

## Limits, failures and errors

Registry entries owned by this document:

- [LIM-CAT-1](../platform/limits.md): a configuration id has at most 128
  characters (CAT-R20).
- [LIM-CAT-2](../platform/limits.md): a configuration version has at most 64
  characters (CAT-R20).
- [LIM-CAT-3](../platform/limits.md): the catalog discovery `q` has at most 200
  Unicode code points (CAT-R63).
- [LIM-CAT-5](../platform/limits.md): one YAML manifest or instruction resource
  is read with at most 4 MiB (CAT-R77).
- [LIM-CAT-6](../platform/limits.md) to [LIM-CAT-9](../platform/limits.md):
  bounded offline model compilation and recovery (CAT-R81).
- [FAIL-CAT-1](../platform/failure-model.md): loading and resolving the
  configuration set (CAT-R24, CAT-R15,
  CAT-R32).
- [FAIL-CAT-2](../platform/failure-model.md): managed publication of a
  configuration version (CAT-R58, CAT-R59, CAT-R75).
- [LIFE-CAT-1](../platform/lifecycle.md): published configuration version
  (CAT-R48).
- [LIFE-CAT-2](../platform/lifecycle.md): instruction resource and other
  configuration files referenced by an existing Run (CAT-R43).
- [LIFE-CAT-3](../platform/lifecycle.md): managed publication temporary file
  (CAT-R58).

Errors owned by this document ([errors](../platform/errors.md)): reusing a
catalog cursor with another query, kind or catalog snapshot is a bounded `400`
(CAT-R68); publishing an existing identity with different
normalized content is an immutable-definition conflict (CAT-R44,
CAT-R59); a publication against configuration roots that changed outside the
Server is the permanent `409 configuration_drift` (CAT-R75).

## Security

- The `llm-gateways/` subtree never holds secret values; where secret values
  live and the `LLMCredentialRef` contract are specified in
  [TPL-R74](agent-templates.md) and [Security](../platform/security.md).
- Instruction refs are confined to the configuration root
  (CAT-R36, CAT-R37, CAT-R38).
- Managed publication never accepts a client filesystem path and never
  follows a symlink out of the managed root (CAT-R61,
  CAT-R62).

## Non-goals

- An S3-backed configuration loader. A future one maps the same seven logical
  manifest/resource subtrees to prefixes and preserves the same document keys
  and relative instruction refs, so the instruction resource rule can be
  backed by an S3 prefix without changing Workflow YAML.
- Editors for Workflow, AgentTemplate and instruction
  resources; they require a separate contract.
- A standalone path-indexed instruction API. Instruction resources are not
  given an invented `name@version` identity; their refs and digests are visible
  through their consuming resources (CAT-R47).
- Managed publication of AuditProfile and its acceptance by
  `/v1/configurations/{kind}` ([AUD-R25](../audits/audits.md)); that requires a
  separate API and versioning decision.
- Retiring configurations and safe garbage collection of published versions
  (CAT-R49).
- Exercise the committed shipped-catalog lock in release validation (CAT-R74).

### Workflow publication

**CAT-R83.** `POST /v1/workflows` accepts strict JSON containing only
`manifestYaml`, with Operations capability, ordinary session CSRF protection
and a required Idempotency-Key. The complete encoded JSON body obeys LIM-API-1.
Metadata in the single authored Workflow YAML document is the name/version
authority. Server uses the same strict YAML decoder and Workflow resolver as
startup, including anchors/aliases, exact installed dependency selectors,
instruction refs, graph and consumer checks and LIM-CAT-4. Publication performs
no credential lookup or provider call and does not capture deployment model
defaults; ordinary Run/Eval admission retains that responsibility.
Pure authored-YAML, dependency/graph and managed-capacity validation failures
return `400 invalid_request` with an actionable UTF-8 `message` bounded to
512 bytes. The message may identify submitted fields/selectors; operator-root,
filesystem and other internal causes retain the generic classified response.

**CAT-R84.** Workflow publication uses the existing Manager publication lock,
root reload/drift checks, durable writer, recovery and atomic snapshot swap.
Resolution uses one reconciled catalog under the lock. All resulting discovery,
template bindings and Eval capabilities follow the new snapshot. The response is
201 WorkflowResource, with Idempotency-Replayed on replay. Internal equality is
contentdigest.JSON of the resolved Workflow before deployment and Project defaults, as in
the operator catalog lock. It adds no public Workflow digest or execution identity.
Equivalent formatting/aliases replay; different content or an operator-owned
identity conflicts. Canonical persisted YAML obeys LIM-CAT-5 and must resolve to
the same content on restart. Existing Runs, Eval pins and Audit closures retain
their authority; publication never starts or retargets execution.

**CAT-R85.** Startup and publication share managed Workflow capacity accounting
(LIM-CAT-12, LIM-CAT-13). Exceeding capacity returns permanent invalid_request
before writing; identical replay remains available at capacity. Versions are
create-only under LIFE-CAT-1, with no retirement or automatic deletion. Persistent
managed storage remains required across process/container replacement (OPS-R9).

**CAT-R86.** Cancellation is checked before load/resolution and before durable
mutation. File operations stay synchronous with the caller; an operation begun
before cancellation is joined. After a durable link the version may have committed,
so cancellation/timeout is not rollback; FAIL-CAT-2 replay/restart applies. The
ordinary request deadline owns the HTTP request; no background retry is created.

**CAT-R87.** This slice reuses full-root reload and snapshot reconstruction for
infrequent manual publication. Managed Workflow capacity bounds API growth,
not the containing operator catalog or other managed kinds. Catalog maintainers
revisit incremental construction on a measured scale failure or a requirement
for frequent publication. YAML retains exact dependency refs without a second
persisted closure; the shipped operator lock protects shipped dependencies.
Offline edits in an unlocked custom root do not gain cross-restart dependency
reproducibility. Revisit closure packaging when standalone portable packages are
required. Already created Run snapshots retain their full guarantee.

**CAT-R88.** An Operations user may check one applied draft against a single
installed snapshot through [API-R114](../api/public-api.md). Validation shares
the publication decoder, resolver, resolved size checks and canonical round trip.
It neither reloads the roots nor checks availability of an identity or capacity.
It takes no receipt or publication lock, makes no inference or credential calls,
and creates no file, event, version or reservation. Publish always rechecks
under CAT-R83 through CAT-R87 regardless of any earlier verdict. A check
answers only for the snapshot captured by that request.
