# V61 · LiteLLM MCP Gateway and the Runtime MCP client

Revised 2026-12-15 · Original plan 2026-09-19 · **Deferred, P2** ·
[Milestone](../../tasks/index.yml) · [Backlog](../../tasks/BACKLOG.md)

## Outcome and authority

An operator connects a service to LiteLLM once. A Workflow author gives an ADK
Worker an explicit list of its tools. A user selects a reusable Gateway connection
when starting a Run. The Worker can use its local tools and the selected remote
tools in the same model turn, with the usual call limits and observations.

- **User decision, 2026-12-15.** LiteLLM is the MCP Gateway. Runtime uses a
  standard MCP client. The request revises the plan and all nine tasks.
- **Retained from September.** Streamable HTTP, one connection for `mcp@1`
  per Run, explicit AgentTemplate selection and existing RuntimeConfig labels.
  Operators add upstream services in LiteLLM. A Run selects a connection to
  the Gateway. Contractor does not maintain a second upstream registry.
- **Scheduling decision, 2026-12-03.** Keep V61 deferred at P2. Reactivation
  requires explicit user direction naming the first Workflow, its external
  service and the tools it needs. Review that scope against current contracts
  first. No implementation, deployment or external operation is scheduled.
- **Proposal for that review.** Start with a stateless documentation lookup
  in an ordinary Run. All names, bounds, credential shape and examples below
  are planning proposals. The user has not selected a production service.
  The [specification](../spec/README.md) remains authoritative today.

The first demonstration pairs a local function with one lookup behind the
pinned LiteLLM image, using a scripted model. Verify the provider sees both
results, the local function runs locally, the remote service counts exactly one
call, and the Worker can refuse the next operation before dispatch. Only then
extend the production contracts. Release additionally requires the real Run,
credential, browser and failure cases in V61-009.

## Two separate calls

```text
ADK Worker in one Runtime allocation
  |-- model request, ordinary function declarations
  |     -> configured OpenAI-compatible Gateway /v1/chat/completions
  |     <- assistant message with tool_calls
  |
  +-- Worker validates and admits each tool call
        |-- native function -> current local implementation
        +-- selected MCP function -> allocation-owned Python MCP SDK client
                  -> LiteLLM /docs/mcp -> operator-registered service
                  <- bounded CallToolResult
        -> Worker records each outcome and decides whether another model call fits
```

| Owner | Responsibility |
| --- | --- |
| LiteLLM operator | Register upstreams, configure their credentials, grant access to specific servers and tools, rotate and revoke Gateway keys. |
| Contractor Server | Validate template selection and eligible uses, pin one connection in the Run transaction, project settings only to consuming allocations, maintain credential holds. |
| Runtime | Own the MCP session, discovery, schema checks, HTTP route, calls, cleanup and safe diagnostics. |
| Worker | Present only selected functions, enforce model and tool budgets before dispatch, keep observations, history, completion and cancellation under the existing ADK callbacks. |

Keep the model route independent under [RCF-R10](../spec/configuration/runtime-config.md)
and [WRK-R8–9](../spec/execution/worker.md). Both routes may use the same
LiteLLM deployment. Changing one never implicitly changes the other. The Worker presents ordinary
function declarations to the model. No `type: mcp`, `litellm_proxy`,
`require_approval`, tool credentials or automatic tool loop in Chat Completions
or Responses. No LiteLLM SDK, REST bridge or provider-specific API in the model
adapter. A direct connection to an upstream, stdio and legacy SSE transports
are outside V61. Streamable HTTP can return JSON or an event stream.

### Evidence and alternatives

On 2026-12-14 an isolated check used LiteLLM 1.85.0 from the
[deployment pin](../../deploy/litellm/run.sh), a local MCP fixture and
scripted OpenAI-compatible replies. The image included MCP SDK 1.26.0. These
observations qualify the design choice only. The actual Worker, DB-backed
virtual keys and a deployed Run were outside that check.

| One client request or session | Observation | Consequence |
| --- | --- | --- |
| Plain function call | One model call, local request returned to client | Retain normal ADK dispatch. |
| MCP inside Chat Completions, approval omitted | One model call, remote call returned to client | Still needs a local handler. Avoid a second source of tool declarations. |
| Auto-execution with `require_approval: "never"` | Two model calls reported 8 and 15 tokens. Final usage was 15. With both functions selected the proxy sent a local-function error to the model. | Worker cannot enforce the intermediate limit or dispatch the local function. The experiment measured response usage. Billing was outside its scope. |
| Standard SDK through `/docs/mcp` and `/mcp/` | Exact name `docs-lookup`, structured result and business error preserved. `/mcp` returned 307. One client list and two calls saw three upstream initializations per route. | Supply the exact endpoint. Keep redirects off. Allocate a private client and make no upstream session-affinity promise. |
| LiteLLM REST list/call | Worked with a separate server ID and unprefixed name | Simpler HTTP client, but introduces a provider-specific protocol. Reconsider only by explicit transport decision. |

See the [LiteLLM connection reference](https://docs.litellm.ai/docs/mcp_config_reference),
[permission model](https://docs.litellm.ai/docs/mcp_control),
[Streamable HTTP specification](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
and [Python SDK](https://github.com/modelcontextprotocol/python-sdk).
Qualify exact pins in V61-001 and V61-009. Reopen automatic execution only
if the Worker can admit each action before it happens and mixed dispatch,
complete accounting, cancellation and safe replay are demonstrated.

## First connection

Proposed examples use test identities. Nothing here is a published config.

```yaml
# AgentTemplate fragment
spec:
  toolsets:
    - ref: mcp@1
      tools: [docs-lookup]
```

```yaml
apiVersion: contractor/v1alpha1
kind: RuntimeConfig
metadata:
  name: documentation
  version: "1"
spec:
  worker:
    mcp:
      endpoint: https://gateway.example.org/docs/mcp
      credential: docs-reader
```

The existing binding `docs-read` points at the exact RuntimeConfig version
and digest. The Run sends `{"runtimeLabels":["docs-read"]}` alongside its
ordinary fields. No Workflow or Stage connection fields, model-policy changes,
new resource or generic schema registry. One explicit `worker.mcp` block
follows the existing adapter pattern. Revisit a common settings map when a
second concrete consumer needs it.

### Credentials and authority

- LiteLLM owns upstream URLs, upstream auth and the effective permission
  policy. A dedicated restricted virtual key is provisioned there. Contractor
  imports that key via the encrypted write-only Runtime credential store,
  proposed kind `mcp-gateway-key@1`, bound to the exact approved endpoint.
  Runtime sends it only to that endpoint as `x-litellm-api-key: Bearer …`.
  No arbitrary header map, forwarded upstream auth, master key, model-key
  reuse or changes to the managed inference-key manager.
- Do not infer access from `key_type: llm_api`. The pinned proxy includes MCP
  routes in its inference route group. Check actual list and call permissions
  with dedicated and ordinary model keys, including team inheritance. A model
  key must have no access to the pilot tools. Prove the MCP key cannot use
  unrelated tools. A broader permission grant never expands a template.
  This design assumes one trusted Gateway connection per Run. If two Workers
  require independently enforced upstream identities, reopen that boundary
  before onboarding them. Template filtering alone cannot provide that isolation.
- Require an explicit full HTTPS endpoint, with HTTP limited to isolated
  loopback fixtures. No userinfo, query, fragment, redirects or path derivation
  from the model URL. Preserve meaningful trailing slashes. Validate CA, host
  restrictions and configured `tool-http` routing on every request. Network
  policy for Runtime to Gateway cannot attest to upstream routing.
- Credentials and session IDs stay out of public responses, drafts, arguments,
  logs, errors, traces and results. Rotate through a new credential and config
  version. Deletion obeys current binding, snapshot and allocation holds.
  Deleting a local reference does not revoke a key at LiteLLM.
- The pilot covers ordinary `adk@1` Workers only. Reject generic MCP selection
  for `tool@1`, Planner, auxiliary model roles and Audit admission. Reopen
  Audit use only with separately reviewed effect classification and authority.
  Remote names, annotations and descriptions grant no native privileges.

### Selection and snapshot

Apply the existing [Run pinning rules](../spec/configuration/runtime-config.md)
to the new atomic setting. Omission inherits, an object replaces the whole
block and explicit null clears it. Normalize before comparison. Equal values
retain all sources. Conflicting values in one layer fail regardless of order,
including clear versus object. Permit default and explicit Run bindings only.
Reject physical Agent assignment and rebind to any document carrying the patch,
including null and mixed profiles. Other settings keep their current precedence.

Validate the union of consumers across all Stages before accepting a Run.
Lock and pin the same revisions used for validation. No MCP I/O in a database
transaction. An accepted idempotency key replays the original Run before
checking changed labels. Later Stages and replacement allocations reuse its
pins. Repeat reviews current bindings and creates a new Run. Private settings
and materialized secrets go only to selected consumers. The snapshot pins
the connection and selection. External availability, permissions, server code
and schemas can change. Each allocation establishes its own validated view.

Keep explicit case-sensitive Gateway names end to end. In the archived branch
the name grammar rejected hyphens. Current Contractor names allow them and
an ADK 2.15.0 declaration check on 2026-12-15 passed `docs-lookup` through the Contractor
request encoder unchanged. Verify the complete round trip before settling the
portable subset. Reject unsupported names, collisions with native, Skill or
history functions, duplicates and wildcards. Never silently rewrite names or
alter the global LiteLLM separator.

The proposed `mcp@1` descriptor advertises local ability to discover tools at
allocation time. Preserve strict static tool inventories. Document the narrow
exception to [TPL-R39 and TPL-R42](../spec/configuration/agent-templates.md),
[TLS-R16–21 and TLS-R38](../spec/tools/toolsets.md) and
[Runtime probes](../spec/execution/runtime-agent.md) with its implementation.
Startup checks local prerequisites only. Registration and placement convey no
claim about remote availability. No production advertisement until the whole
Worker path exists.

## Runtime contract and proposed bounds

An allocation owns its client, cookies, headers, SDK context and in-flight work
before the first cancellable await. Selected tools share that client within
one allocation. Use official SDK initialization, complete paginated `tools/list`
and `tools/call`. Inspect the full bounded inventory before admitting the Worker.
Missing or duplicate names, incompatible selected declarations or incomplete
discovery fail preparation before a model call. Freeze selected descriptions
and input/output schemas with a digest for the allocation. Reconnection must
revalidate them. A change notification cannot add tools or replace a schema.
No sampling, prompts, resource fetching, external schema resolution, roots or
upstream instructions as system authority.

These starting limits come from the old design and the proposed pilot.
V61-001 tests and records the selected values. The implementing tasks update
their owning contracts and limit registries when each reader lands.
Use [platform limits](../spec/platform/limits.md) for existing bounds.

| Subject | Proposed ceiling and owner |
| --- | --- |
| Connection | One per Run, one client per consuming allocation. Existing RuntimeConfig, URL, PEM, credential and label bounds apply. |
| Time | Optional connect 1–60 s (default 10), RPC 1–600 s (default 60). Apply the earliest relevant RPC, Runtime request, preparation, invocation and Stage deadline. Use the existing independent release deadline. |
| Discovery | 16 pages, 1,024 entries, 2,048-byte cursor, 8 MiB total, 2 MiB per message. Reject repeated cursors and oversized streams before buffering them. |
| Selected declarations | 1–64 names per template, 64 characters each, 4 KiB per description, 64 KiB per schema, depth 16, 2,048 nodes and 256 KiB combined declarations per allocation. Validate the supported object-schema subset without fetching references. |
| Invocation | 64 KiB arguments, 256 KiB encoded result. Keep text, structured JSON and `isError`. Reject unsupported or oversized blocks explicitly. Existing Worker policy limits and smaller enclosing byte budgets still apply. |

| Event | Required disposition |
| --- | --- |
| Invalid configuration, missing or conflicting selection | Existing typed validation/conflict responses. No partial Run or best-effort subset. |
| Unavailable client or failed preparation | Distinguish placement, auth, protocol, schema and transient connection failure. Bound work by the original deadline. Fail closed and join cleanup. |
| Local argument error or exhausted budget | Zero outbound calls. Preserve normal Worker accounting for rejected operations. |
| Tool returns `isError` | Record a tool-domain failure even with HTTP 200. Keep it separate from SDK, transport and model failures. |
| Lost reply after dispatch | Report unknown outcome. Never resubmit the operation automatically through client, proxy, reconnect or model transport retry. Count actual upstream calls in the fixture. A fresh explicit model decision is a separate invocation. |
| Abort, cancellation, timeout or lease loss | Stop admissions, join owned work, close the session without closing borrowed clients. Preserve the existing fence if release is unconfirmed. Cancellation cannot promise remote rollback. |

## Operations and launch

Keep server registration, upstream secrets, grants and key issuance in LiteLLM.
Reuse Operations for importing a restricted key, publishing RuntimeConfig and
creating a binding. Each mutation retains its own idempotency key and revision
preconditions. Resume only the unfinished step after an ambiguous response.
Never retarget a shared label implicitly or delete another user's resources.

The launch form uses paged label summaries and Workflow requirements. Show
selected functions, affected logical agents, defaults, clear, equal settings,
conflicts and other effects of mixed profiles. Distinguish configuration
coverage from availability. Runtime supplies the latter during preparation.
No browser connection probe, live catalog sync, extra preflight service or
one config read per label. Show safe diagnostic categories and provenance
without private values.

## Delivery sequence

All nine task IDs, historical implementation pointers and external prerequisites
are retained. The dependency column shows only edges inside V61.

| Task | Deliverable | Requires |
| --- | --- | --- |
| [V61-001](../../tasks/v61-001-toolset-configuration-contracts.yml) | Pinned LiteLLM, restricted keys and real ADK demonstration. Settle contract and limits. | — |
| [V61-002](../../tasks/v61-002-toolset-runtime-config-store.yml) | Typed Gateway connection, encrypted credential, merge and binding lifecycle | 001 |
| [V61-004](../../tasks/v61-004-allocation-tool-discovery.yml) | Exact template names, eligibility, local capability and admission | 001 |
| [V61-003](../../tasks/v61-003-run-toolset-pinning-allocation.yml) | Run pinning and private allocation projection | 002, 004 |
| [V61-005](../../tasks/v61-005-mcp-session-lifecycle.yml) | Official SDK transport, discovery and owned cleanup | 003 |
| [V61-006](../../tasks/v61-006-mcp-tools-adk.yml) | Production ADK dispatch, budgets, observations and activation | 005 |
| [V61-007](../../tasks/v61-007-toolset-configuration-read-api.yml) | Safe Workflow requirements and paged label summaries | 003 |
| [V61-008](../../tasks/v61-008-toolset-connections-ui.yml) | Operations setup and Run selection, recovery and Repeat | 007 |
| [V61-009](../../tasks/v61-009-toolset-configuration-release.yml) | Real multi-agent Run, PostgreSQL, Gateway, browser and failure verification | 006, 008 |

Each task owns its corresponding specification, shared fixtures, wire changes,
and any OpenAPI changes and regenerated clients together with their readers.
Use shared cases in `api/testdata/mcp-gateway/` for the connection and private
settings and extend `api/testdata/toolset-descriptors.json` for the descriptor.
Declare actual readers in `api/testdata/readers.json`. Use targeted checks.
New test names and targets in the tasks are deliverables.
A zero-match selection or skipped required case cannot establish acceptance.
No full component suite or release-wide gate is authorized by this plan.

**Release evidence.** Demonstrate two Workers sharing one pinned connection
with different tool lists and isolated clients, plus a native-only Worker with
no MCP settings. Verify mixed calls, access boundaries, bounded failure cases,
rebind, restart, recovery and browser Repeat through real components. Use
disposable databases, fixture catalogs and a scripted model. No live upstream
or deployment is required. Record exact versions, outcomes and remaining limits.

## Historical implementation

The original V56 plan became V61 on 2026-09-20. Its implementation and release
evidence stayed on an unmerged branch. The series was deferred on 2026-10-11.
The archived tip is `f6dfd6ed16240574ed3565bc6460f737fd072b49` under
`refs/archive/origin-cleanup/20261124-012537/feat/v61-toolset-runtime-configuration`.
Each task records its corresponding archived commit. Inspect with
`git show f6dfd6ed1:tasks/evidence/v61-009.json` where available. Historical
results do not verify today's code.

Port useful SDK session, schema, redaction and fixture tests selectively.
The archive used ADK 2.8.0 and MCP 1.30.0. Recheck dependency resolution,
Worker ownership, the current baseline migration, descriptors, generated
clients and UI. Retire direct endpoint management, arbitrary auth headers,
the speculative general settings map and the old release commands from the
implementation scope. No merge of pre-release history or compatibility shim.
