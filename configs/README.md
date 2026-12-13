# Contractor configuration

The pre-production catalog was reset on 2026-11-23. Versioned definitions can
coexist; exact selectors and content locks still apply, and discovery never implicitly chooses the latest version. Source Audit
checkers and their dependent profiles use `@4`; investigation fact-guidance
successors use new exact versions listed below.

This directory contains the executable default configuration for Contractor's
Application Security orchestration platform. Versioned Workflows define checks
and supporting analyses; AuditProfiles define how Audits coordinate selected
Workflows into assessment programs. Extend the catalog with new Workflow and
AgentTemplate definitions, instructions and Skills, using the available toolsets and the
[configuration contract](../docs/spec/configuration/workflows.md).

[`server.local.yaml`](server.local.yaml) is a separate, non-secret
`ServerConfig` for the loopback demo process. It is not a published catalog
resource and the Workflow configuration loader ignores root-level YAML files.
Start the process with `contractor server run --config
./configs/server.local.yaml`; relative paths in that document resolve from the
document's directory. Database URLs, public bearer tokens, development LLM
tokens and all key bytes remain environment/file secrets and are deliberately
not valid `ServerConfig` fields.

The current user-facing Workflow set is:

- `openapi-prepare-work@1` for passive deterministic Server preparation of an exact
  OpenAPI document into separately selectable operation work. Supply
  `checking_workflow`, `selection` (`operations` or `scan-requests`) and
  `max_items`; scan-request selection also requires the exact `settings` input.
  The Workflow creates ordinary JSON materials, without a model or Runtime.

- `ffuf-wordlist@2` and `web-ffuf-discovery@1` for engagement-controlled path
  discovery with an exact wordlist. Pass `target` including `FUZZ`; the Audit
  retains the scanner report as coverage material, without a vulnerability verdict.
- `audit-web-nuclei-scan@1` for the `web-scan@1` AuditProfile: one explicit
  target with installed or exact custom rules; see [scanner setup](../runtime/README.md#cli-scanners);
- Select [`openapi-from-materials@1`](workflows/openapi_from_materials.yaml)
  for a checked OpenAPI document with read-only reference files. Supply
  `source` as ZIP and optionally `dependency_report`, `project_report`,
  `requirements`, `architecture` (PNG or JPEG) and `existing_openapi`.
  Only image-capable routes receive the picture. The builder reads reports
  by path and edits a private working copy through targeted OpenAPI tools.
  The only Workflow output is `openapi`.
- Select `openapi-from-workspace@7` or `likec4-from-workspace@6` to build one
  document from a source ZIP. Both accept an optional seed and optional
  Markdown `project_report` and `dependency_report` independently. Neither
  generates a project overview. The isolated builder checks each revision
  and can compact history within its token budget and deadline. OpenAPI
  starts at one eighth of the context window with up to 16 checkpoints.
  LikeC4 starts at one half with up to eight checkpoints. Each returns a
  validation report, document manifest and comparison. Review limitations
  on unsupported source constructs and effective mount paths.
- For a reusable overview, choose the separate `project-discovery@1`
  AuditProfile. Its single supporting Task creates one `project_report`.
  [Publish and select the report explicitly](../docs/guides/project-workflows.md#reusing-explicit-analysis-reports)
  if either builder needs it. Earlier combined discovery, Streamline and
  analysis-only versions remain addressable by exact pins.
- `security-analysis@2` and `taint-trace-from-workspace@2` for their explicit
  focused analysis contracts, and `taint-trace-from-workspace-compact@2`, the
  same trace with opt-in Worker context compaction;
- `audit-openapi-operation-observe@2` for graph-backed operation analysis in
  the limited `openapi-operation-observe@2` comparison variant;
- `audit-openapi-operation-trace@2` for graph-backed analysis and finding proposals
  in `openapi-operation-trace@2`, plus `findings-review@1` for a supplied collection
  and `source-findings-review@2` for exact source-backed proposal review;
  `project-findings-review@1` discovers current Project findings and retains an explicit exact selection;
- `audit-openapi-nuclei-scan@1` and `audit-openapi-sqlmap-scan@1` for the
  `openapi-nuclei-scan@1` and `openapi-sqlmap-scan@1` AuditProfiles;
- `finding-http-validation@1` / `finding-http-retest@1` for explicit target checks
  and `finding-source-validation@1` / `finding-source-retest@1` for explicit exact
  source checks of one existing Finding, using common accepted evidence/results;
- `project-facts-extract@4` for optional observation selection from an exact Memory snapshot, using one passthrough Worker and common fact, with bounded same-Stage response recovery preserving partial publications;
- `artifact-copy@1` as a deterministic Server copy over an exact source, without a Worker;
- `podman-python-check@1` as the explicitly selected offline Podman execution fixture.

The passthrough stages of the workspace and analysis-based OpenAPI/LikeC4
Workflows, security analysis, taint tracing and both findings-review Workflows
retain terminal summaries and continue once with `streamline@1`. Each
continuation has a 30-minute allowance capped by the Server's Planner timeout,
and retains the original task, Worker selection, namespace, recorded artifacts
and selected Memory. Normal completion follows the original Stage graph.
Existing Streamline variants already use that Planner. Bounded Audit Workers
have no terminal summarizer. The Podman smoke fixture retains direct passthrough
completion and failure checks; artifact-copy executes as a Server operation.

All shipped Streamline/Router Planner Stages and summary-continuation targets
explicitly select `compact@1` with the shared generated `compactor@1` ModelPolicy
and `instructions/planner-compaction.md`. The Planner keeps recent complete
steps and a rolling summary while exact earlier Worker results remain readable.
For a direct Planner Stage, enable the strategy in `plannerContextManagement`.
For a summary continuation, set it under `on.summarized.escalate`. In either
case a custom compactor belongs in the corresponding
`executionConfig.planner.compactorModelPolicy`.
The source Worker configuration remains independent.

### Omitting auxiliary policies in a new Workflow

Compare the tested [explicit](../internal/config/testdata/auxiliary-defaults/explicit.yaml)
and [inherited](../internal/config/testdata/auxiliary-defaults/inherited.yaml)
examples. Both have a summarizer-enabled Worker and a separate continuation
Planner. For a new version, if the only Agent override is
`builder: {summarizerModelPolicy: summarizer@1}` and no other selection
would take precedence, omit that leaf. Remove each empty parent from
`spec.executionConfig.stages.copy.agents` through `stages`. Keep the main
Worker model and Gateway and any other fields or siblings. Do not insert
empty mappings or nulls in place of omitted selectors.

| Consumer | Safe choice |
| --- | --- |
| Worker with terminal summaries | Omission selects the installed `summarizer@1` budget. Its model follows the Worker unless deployment selects a summarizer role. |
| Worker or Planner using `compact@1` | Keep strategy, instructions and context settings. Omission selects the installed `compactor@1` budget. This also applies to a new continuation Planner. |
| Different budget or fixed auxiliary model | Keep the exact custom selector. A broader custom selection also survives removal of a narrower override. |
| Mixed Stages | Use per-Agent settings when a broad Worker selection would include an ineligible binding. Keep a custom Stage selection that overrides a broader policy. |
| Tool-only Worker | Supply no model or auxiliary selections. Worker defaults must not reach it. |

Omitting a policy never enables the behavior. An enabled behavior with no
applicable selection requires its canonical policy to be installed. Equivalent
effective limits can still have different selection origins and digests.
Publish a fresh identity and leave existing versions and Run, Audit and Eval
pins intact. See [policy precedence and inheritance](../docs/spec/configuration/agent-templates.md#TPL-R117).

### Planner examples

Within each multi-Stage Workflow, standard YAML anchors and aliases define an
identical Planner block once at its first use. Direct Stages reuse
`&planner_compaction` / `*planner_compaction`; identical summary-continuation
targets reuse `&planner_continuation` / `*planner_continuation`. They produce
ordinary fully resolved Stage snapshots; there is no separate template/profile
or cross-file `$ref` mechanism.

[`examples/streamline_review_workflow.yaml`](examples/streamline_review_workflow.yaml)
and [`examples/router_openapi_workflow.yaml`](examples/router_openapi_workflow.yaml)
can be copied under `workflows/` directly; each uses the existing `compactor@1`.
The API still allows an explicit uncompacted Planner policy. Deterministic
Passthrough, scan-plan and server-operation Stages do not invoke a Planner model.

Set optional `spec.maxSubtasks` on a Workflow to bound each Streamline/Router
plan, including summary continuation. For example, `maxSubtasks: 64` allows up
to 64 records per invocation. Omission selects 32; explicit values must be
integers from 1 to 1000. Model-call, Worker-call, token, byte and time budgets
remain independent. Existing Runs retain their pinned selection.

Pre-reset source-analysis and workspace/Skill definitions remain deleted.
Post-reset published predecessors retained for exact selection are unchanged. Existing Runs retain their complete resolved
Workflow snapshots; the Audit catalog now starts at `@1` with current completion semantics.
This deliberate demo-era reset does not preserve pre-reset selector meanings. Process-only
Router/Streamline Memory fixtures live under `configs/e2e` and do not enter the
default catalog. The working successors listed above select Memory explicitly.
Repeat is blocked with `workflow_unavailable` when
the original exact Workflow is absent. Removing a bundled resource does not
remove copies published into a separate managed or operator catalog. Frozen
instruction-evaluation inputs retain their own exact catalog under `tests/eval`.

The shipped Audit catalog contains six common programs:
`openapi-operation-observe@2`, `openapi-operation-trace@2`,
`openapi-sqlmap-scan@1`, `openapi-nuclei-scan@1`,
`source-openapi-sqlmap-scan@2` and `web-scan@1`.
Eight checklist/standard profiles execute fixed assertions through the common
Task/Run/result path: `source-checklist`, Top 10 2025 source risk, ASVS 5.0 L1
pilot/source review, and full/fast WSTG 4.2 source/active HTTP checks. Checklist
inputs use `contractor.audit.assertions.v1`; standard selections pin the immutable
curated package version. Start derives fixed seeds without a model and preserves
the original requirement denominator. HTTP checks require an engagement and
selected materials. Model completion emits scoped conclusions through
`audit-check-results@1`, with optional evidenced problem Findings.

A profile pins ordinary Workflows, exact input mappings, policy and budgets.
OpenAPI preparation runs the existing deterministic Server operation and emits
a bounded ordinary work list. Common intake accepts separate operation Tasks;
the coordinator dispatches them through RunService. Web-scan accepts one Task
for the selected target.

Model-backed observation/tracing uses `audit-results@2` with a trusted exact
Task context and `workerCompletion: audit-check-results@1`. Workers record
bounded rationale, tested conditions, limitations, evidence and an optional
verdict. Runtime assembles ordinary JSON output; Server derives Task/hypothesis
origin. Exploration needs no hypothesis or Finding. Trace can explicitly
publish evidenced Project problems through the existing Finding tool.

The Nuclei and SQLMap Workflows use model-free tool Workers and retain an
ordinary, self-contained JSON operation report. Preparation and checking
outputs remain exact Audit materials after producer Runs are removed. There
is no special preparation phase, execution role or result ZIP in this path.
See the [Audit guide](../docs/guides/audits.md) for inputs and API continuation.

`audit-standards/` remains the operator-owned source of immutable curated
standard packages. Changing published standard content requires a new version.
Exact sources, licensing and regeneration instructions remain in the
[standard source guide](../docs/guides/audit-standard-sources.md).

The document-generation overlay workspace Workflows hydrate the exact `inputs/source` ZIP below a
private project-workspace root for every Stage and uses bounded filesystem/code
tools. It exports exact cumulative `workspace_state` plus checkpoint
`workspace_diff`; a later Stage imports the exact prior state revision. With no
imported state, the cumulative overlay is the canonical empty delta over the
hydrated sources. An unchanged Stage therefore exports an identity state and
empty diff. These are internal lineage artifacts retained for future explicit
Workflow composition; no join behavior or implicit workspace sharing exists.

`podman-python-check@1` is a separate opt-in **direct** workspace example. It
selects `podman_python_fixer@1`, fixes a small offline Python fixture and publishes
only an explicitly written JSON report. It neither exports nor imports overlay
state, mounts Skills nor downloads packages. See the [local Podman setup and
source ZIP recipe](../runtime/README.md#local-podman-workflow). Existing agents
need no policy changes; only agents advertising verified local/direct Podman
execution can accept this workflow.

The original workspace discovery Stages use `workspace_source_graph_analyst@1` and select all
eleven bounded structural operations. They wait for a Runtime Agent whose
positive capability includes the complete local Trailmark graph surface; there
is no automatic downgrade to shallow analysis.

Model authoring is split into three deployment sources:

| Change | Source |
| --- | --- |
| Upstream model, endpoint, API-key environment name, context and output capacity | `deploy/models/catalog/<model>.yaml` |
| Initial model for all roles and optional role overrides | `deploy/models/selection.yaml` |
| Planner, Worker, summarizer, Audit completion and compactor spending/generation budgets | `deploy/models/roles.yaml` |
| Whether and when a Worker produces a terminal summary | `agent-templates/*.yaml`, `spec.summarizer` |
| Whether a Workflow's Worker compacts its context and continues | `workflows/*.yaml`, agent `contextManagement` |

For a changed locked policy, increment its `policyVersion` and update the
referring manifest versions before extending the catalog lock.
Run `make model-config` after editing these deployment sources, then
`make test-config`. The generated `model-policies/*.yaml`,
`model-policies/models/*.yaml`, `model-selection.json` and
`deploy/litellm/litellm_config.yaml` must not be edited by hand;
`make model-config-check` (also in `make lint`) detects drift. The model-choice
catalog contains all deployed model-specific policies, so a Run or Eval can
select an exact policy without replacing a shared route. The initial selection
is a deployment bootstrap; it is not a mutable setting of an active Run.
E2E and optional Eval fixtures have their own policies outside this generator.

The default catalog uses `planner@1` and `worker@1` for normal execution,
`summarizer@1` for terminal summaries, `audit_completion_worker@1` for the
separately selected Audit completion example and `compactor@1` for Workflows
that select `compact@1`. Each model also has up to five exact model-specific
policies under `model-policies/models/`. The canonical
compactor inherits the model of its own Planner or Worker and keeps its
separate spending limits. There is no independent deployment compactor role. Aliases carry the
upstream model name, a model-profile digest and the role; changing the selection
never retargets an old alias. A changed profile produces new aliases. Keep a
profile deployed for as long as its pinned Runs may still execute. A requested
model identifier is not proof of a provider's observed weights revision.

The Planner and Worker policies both permit 200 model calls at temperature 0.6.
`planner@1` permits 2,500,000 cumulative provider-reported tokens, 16,384 output
tokens per response and 200 Worker calls; `worker@1` permits 25,000,000 cumulative
tokens, 32,768 output tokens per response and 200 tool calls. Cumulative token
budgets are independent of model context; a larger context can exhaust the
spending budget before the call budget. Model changes never raise these budgets.

The passthrough workspace Workflows pin `worker@1`.
`openapi-from-workspace-streamline@2` and `likec4-from-workspace-streamline@2`
retain the exact graph-backed workspace, artifact handoffs, cumulative state/diff
and output contracts of their respective `*-from-workspace@1` variants, with
`streamline@1` in every Stage. Their modeled Planners use `planner@1`;
their Workers use `worker@1`. The three OpenAPI workflow families retry validation
with `maxAttempts: 2`: the initial attempt and at most one retry for a retryable
failure. The retry preserves the effective Run policy; no production escalation
profile is published. Escalation fixtures remain under testdata.
Choose these when each semantic Stage benefits from explicit
ordered subtask decomposition; the passthrough variant remains the simpler
default when one Worker invocation can own the complete Stage objective.

The GLM-5.3-Flash profile pins an operating context of 1,000,000 tokens and
an output capability ceiling of 128,000 tokens; individual role output budgets
remain lower. Ordinary model-backed Worker templates enable a one-shot,
tool-free terminal summarizer at `contextWindowRatio: 0.8`: the threshold is
`min(floor(worker context * ratio), worker context - worker max output)`.
With the current Worker policy this is 800,000 provider-reported prompt tokens.
The check occurs after a completed normal model response, not before the next
request; context metadata does not guarantee prompt admission at the provider.
The summarizer has its own selected model and an 8,192-token output budget.
No cumulative summary threshold is configured in the default templates.

The summarizer completes the invocation; it does not compact history and resume
the same tool loop. Required output artifacts must already exist, and an invalid
or incomplete summary still fails the task. Its transcript projection remains
bounded to 512 KiB, with individual projected text bounded to 64 KiB. These byte
limits do not grow with the model window and do not prove that the projection
fits a smaller summarizer model's token window. Planner request/response bounds,
tool read sizes and request timeouts are separate absolute limits; see
[deployment](../docs/deployment.md#llm-gateway) and
[timeout configuration](../docs/operations/timeout-configuration.md).

The model-backed Audit Worker templates, including the
`audit_source_checker@3` completion variant, retain mandatory
`audit-results@2` submission and omit terminal summarization;
`audit-check-results@1` completion prohibits it. The two tool-runtime scan
templates use `scan@1` instead.
Planner context metadata does not enable a Planner summarizer.

Terminal summarizer instructions live in `instructions/terminal-summarizer.md`.
Templates select the file through `spec.summarizer.instructions.ref`; resolution
pins its exact text and digest into the Run snapshot. The file may contain at
most 8,000 Unicode characters (including whitespace and newlines); blank text
is invalid. Roughly 2,000 tokens is a planning estimate, not a guaranteed bound
for arbitrary text or tokenizers. Literal braces are preserved. Legacy templates
that omit this field retain the built-in instruction for compatibility.

V47-003 context admission has been removed: summarizer no longer charges one
token per byte or trims its request against that estimate. Context errors come
from the gateway. The earlier 512 KiB document projection remains in place.

A Workflow can instead let an isolated, ordinary Worker continue past its
context boundary. `workflows/taint_trace_from_workspace_compact.yaml` is the
opt-in example: its analyst binding selects `contextManagement: compact@1` with
`compactor@1` and `instructions/worker-compaction.md`. That branch replaces the
template's terminal summarizer for this binding only; the AgentTemplate and its
digest stay unchanged. When the measured prompt reaches
`min(floor(worker context * contextWindowRatio), worker context - worker max
output)` (ratio 0.75 by default), Runtime asks the tool-free compactor for one
summary of the oldest complete call groups, keeps the most recent groups
(`keepRecentGroups`, default 4), and continues the same subtask; the Worker can
read compacted groups again with `read_context_history`. A Workflow that uses
`compact@1` cannot also declare `on.summarized`, and shared sessions and Audit
completion Workers are rejected for now. See
[Workflows](../docs/spec/configuration/workflows.md#WFL-R91).

The local LiteLLM model and request timeouts are 240 seconds; the Worker client
timeout is 300 seconds. Planner execution retains its 30-minute timeout;
Stage preparation uses the separate scheduler operation budget. See
[timeout configuration](../docs/operations/timeout-configuration.md). Model context capacity, individual request timeouts and Stage
deadlines remain separate bounds. No aggregate Workflow/Run/Audit token budget
is introduced. Process-only policies under `configs/e2e` are independent of
these defaults.

The earlier LikeC4 template families select the versionless logical
`skills/likec4` artifact for detailed DSL guidance while retaining mandatory
artifact, evidence, validation and completion rules in always-on instructions.
The package source is `skills/likec4/SKILL.md` plus its on-demand references. It
is packaged and published into the owner-scoped `skills/likec4` artifact by the
Skill Catalog path; configuration refers to the logical binding, not a
checked-in digest.

`skills/security-audit/` bundles Cloudflare's MIT-licensed source-first security
review methodology with fourteen on-demand references, its JSON report schema
and two inert Node.js validator sources. Provenance and Contractor-specific
capability requirements are recorded in its `assets/provenance.md`. It is seeded
into the owner Skill catalog without changing existing Workflow selections.
See [the Skill guide](../docs/guides/agent-skills.md) for selection and execution.

`skills/vulnerability-chaining/` supplies evidence-based composition analysis to
the opt-in `findings-review@2` and `project-findings-review@4` Workflows. Their
new analyst templates keep exact finding selections, evidence paging and the
ordinary Markdown report output. The package checks each capability-to-condition
bridge, compatible identity/tenant/baseline/session state and missing evidence;
analytical support is separate from an observed end-to-end sequence. It adds no
target activity, graph publication or finding-verification authority.
`project_findings_analyst@2` uses ordinary Worker response handling: the separate
`document@1` recovery mode does not admit Skills. Existing caller identities and
the old recovery selection stay exact. These additions are opt-in methodology,
not evidence of improved model quality; native qualification is recorded separately.

`patch-diff-research@1` is an opt-in source-only comparison Workflow. It requires
an `objective` and two source ZIPs named `vulnerable` and `fixed`, and accepts
optional advisory text. Those names label the sides rather than attest a defect
or a complete fix. Its `patch_diff_researcher@1` selects `patch-diff-research`
and `source-review-evidence`, reads the two exact artifacts through the existing
single-active-archive source reader, and writes one Markdown `report`.
It has no execution, network or finding-publication tool. Proposed runtime
comparisons remain proposals; independently assessed variants and coverage gaps
remain in the report. Source and uploaded revision labels are distinguished.

`auth-v2` and `exploit-v2` are compact rewritten methodology packages for the
opt-in `audit-wstg-active-http@3` and `security-analysis@5` callers. The former
selects both packages; the latter adds `exploit-v2` alongside its existing Caido
and web-class guidance. On-demand references cover session prerequisites and
commit order, actor/action/object authorization, workflow/replay/concurrency
checks and calibrated common HTTP oracles. They retain caller-owned result
schemas and protected session references rather than copying historical verdict
APIs or storing credentials in Memory. Missing parallel/browser/session tools
remain gaps; no operation allowlist or model selection is expanded.
`owasp-wstg-4-2-active-http@3` and `owasp-wstg-4-2-fast-active-http@3` select the
new check Workflow with unchanged standards and limits. Older packages, profiles
and Workflow closures remain exact; publication is not a quality-promotion claim.

The four passive source-review Worker templates (`audit_source_checker@3`,
`audit_risk_source_checker@3`, `audit_standard_source_verifier@3` and
`audit_asvs_source_verifier@3`) select both `trace` and `vuln-scan`. Their
instructions direct the Worker to load both through `load_skill` before
investigating and keep the passive source-review contract: skill guidance is
supplementary method and grants no authority to send requests or execute code.

The active HTTP Workers select the offensive-methodology skills that match
their operations: `audit_wstg_http_verifier@1` loads `exploit` (probe
discipline, oracle calibration, the proof-of-exploitation ladder) and `auth`
(authorized authentication-flow discovery and controlled two-user setup);
`caido_analyst@1` adds `vulns` alongside its Caido package; `http_explorer@1`
selects `vulns`; `interactsh_analyst@1` selects `exploit` for out-of-band
probe design. Their instructions keep the engagement policy, target scope and
evidence contracts mandatory over any skill technique.

`audit_hypothesis_generator@1` selects `stride`: its instruction directs the
generator to derive proposals from the entry-point catalog, IDOR/BOLA
candidates and boundary crossings, and to load the package's
`references/likec4-modeling.md` (the English LikeC4 threat-modeling guide)
when materials include a LikeC4 model. STRIDE report shapes remain analysis
aids; the generator publishes hypothesis proposals only.

`security-analysis@2` is an opt-in single-Stage workflow for authorized HTTP
and Caido analysis. It requires the caller to provide `objective`, `target` and
`authorization_scope` string parameters, accepts one optional text context
artifact, and freezes one Markdown report. Its `caido_analyst@1` template pins
the versionless `skills/caido-stored-evidence` artifact and explicitly selects every HTTP and
Caido operation named by that package. `http_explorer@1` provides a reusable
HTTP-only template without the Caido Skill or adapter requirement.

Infrastructure is not embedded in those manifests. Before starting the
workflow, publish and bind a RuntimeConfig such as the secret-free
[`caido-analysis@1` example](../deploy/runtime-labels/runtime-configs.example.yaml),
create its write-only credential separately, and add the resulting `caido`
label to the Run. Omitting the label leaves the Stage waiting for a compatible
allocation configuration; it does not silently fall back to an unconfigured or
direct Caido client.

All limits remain finite and are enforced per Planner or Worker invocation.
Select the passthrough variant when one Worker can follow the complete Stage
contract directly; select Streamline when the Planner should decompose that
Stage into ordered subtasks for its one fixed logical Worker. Validate the
complete set from the repository root with:

```sh
contractor server config validate --root ./configs
```

The command also checks the sibling `managed-configs/` root without creating
it. Use `--managed-root` when Server has a different managed root. Offline
validation checks AuditProfile standard selections against bundled standards;
it rejects references that exist only in the database because it cannot
verify them before startup.

Manifest identity comes from `kind`, `metadata.name`, and `metadata.version`;
file names and nesting are only organizational. Instruction references are
paths relative to this directory.

The committed `catalog.lock.json` freezes shipped identities and their semantic
content ([CAT-R74](../docs/spec/configuration/catalog.md)). Use a new manifest
version or instruction path for changed content, then run:

```sh
go run ./cmd/contractor-server config lock --root ./configs
go run ./cmd/contractor-server config validate --root ./configs --require-catalog-lock
```

The offline lock command adds new identities and retains retired entries; it
refuses to replace an existing digest. Commit the manifest changes and lock
together. Startup verifies a present lock, and the release gate requires it.
Custom operator roots may remain unlocked. Runs, started Audits and Eval pins
still retain exact content digests. `audit-standards/` and `skills/` keep their
own create-only seed rules.

`llm-gateways/` contains immutable, non-secret endpoint descriptions. The
shipped `local-litellm@1` config uses the OpenAI-compatible `/v1` inference
path and a loopback-only HTTP LiteLLM management origin. Tokens and LiteLLM
admin keys are never valid fields in these manifests. An optional
`spec.failureSignatures` block declares the provider's exact
model-unavailable responses and permanent error codes for model recovery;
when omitted, the `openai-compatible@1` default (LM Studio unloads observed
through LiteLLM) applies, and the block joins the Gateway digest only when
declared.

Managed credentials bind that exact digest-bearing Gateway ref to an
owner-only admin-key file through the separate process bootstrap document
passed with `--llm-gateway-admin-bindings-file`. The binding document is not a
configuration resource, is never served by the public API, and must be updated
explicitly when the immutable Gateway digest changes.

Workflow `spec.executionConfig` contains reference-only defaults. A modeled
consumer resolves an exact `modelPolicy`, `llmGateway`, and optional non-secret
credential ID; per-Stage and per-Agent leaves override Workflow-wide defaults.
Run and Eval callers select an authored Workflow. Inline escalation alone
accepts `credential: null` to clear an inherited credential. The resolved bodies,
digests, origins, and credential IDs are pinned in the Run snapshot, while
token bytes are resolved only when constructing a Planner client or Worker
allocation.

Escalation execution settings are inline in the owning Workflow. Standard YAML
anchors and aliases reuse a block within that document, for example
`executionConfig: &strong_execution` at its first use and
`executionConfig: *strong_execution` at another compatible transition. There is
no standalone ExecutionConfig manifest or cross-file profile lookup. The process
example is [`e2e/workflows/escalating_copy.yaml`](e2e/workflows/escalating_copy.yaml).

For local development only, `CONTRACTOR_LLM_GATEWAY_TOKEN` and
`CONTRACTOR_PLANNER_LLM_GATEWAY_TOKEN` bootstrap the fixed credential IDs
`development-worker` and `development-planner` against `local-litellm@1`.
The shipped `workflows/` manifests select these IDs explicitly and separately
for Workers and modeled Planners. They do not override the Gateway URL or model
selected by configuration. If the corresponding token is absent, Run creation
fails while resolving the selected credential, before a Stage or allocation is
started. Deployments using different credentials select those identities in their own
Workflow definitions.

`examples/` contains Memory-enabled Router and Streamline examples, plus
copyable multi-Stage, bounded-retry, single-Worker
`streamline@1`, and multi-Worker `router@1` Workflow manifests. They are
intentionally outside `workflows/`, so they document supported shapes without
changing the default end-to-end fixture.

### Changing the active model selection

After deploying profiles and their Gateway routes, use **Operations → Settings →
Models** to change the default or a role override for new executions. PostgreSQL
stores this selection with a revision; `selection.yaml` initializes it only on
the first startup. Restarting or regenerating files does not reset a saved
selection. Removing a selected model makes startup fail until a valid deployment
and saved selection agree. The UI does not install provider credentials or
provision remote routes.

Workflow definitions can select exact model-specific policies for Run and Eval experiments,
including `workers.summarizerModelPolicy` for a summary-enabled Worker. An Audit
pins defaults at draft creation; a prepared Eval retains its binding through
submission. Run history shows requested aliases and exact policy digests per
consumer; provider weight revisions remain unknown unless observed. Context
capacity comes from the profile, role spending/output budgets from `roles.yaml`,
and the terminal-summary trigger and instructions from the AgentTemplate.

Worker model selection belongs to Workflow `spec.executionConfig`. AgentTemplate
contains instructions, tools, Skills and optional summarizer behavior. Every
modeled binding needs an effective `modelPolicy`; terminal summarization also
needs `summarizerModelPolicy`. Use Workflow-wide defaults for shared selections
and Stage/agent selections for exceptions, for example a small model for a
bounded secret review Worker and a stronger model for a deeper source review.
YAML anchors can reuse these selections within the same Workflow document.

Planner compaction follows the same split: select its `compactorModelPolicy`
in Workflow `executionConfig.planner` or the Stage's Planner execution selection.
`plannerContextManagement` contains the strategy, instructions and thresholds.
It contains no model selection; summary continuations use the same grammar.

Investigation templates select common `security-findings@1` `fact` alongside their
source/HTTP/trace finding facade. Discovery and dependency analysis, source review,
Audit source/operation/WSTG investigation, taint analysis and callback investigation
can preserve reusable observations while reading primary evidence. Instructions
select facts useful for later checks, preserve scope and uncertainty, allow zero
facts, and keep normal reports and Audit evidence/results. Facts require an active
Project; a publication denial is a reported limitation. Audit publication precedes
final result submission. Builders, validators, scanners, hypothesis generation and
existing-Finding review retain their existing roles. See FND-R242.

Source checklist, Top 10, ASVS and WSTG source checks prepare the exact ZIP
through `context.workspace` before the Worker starts. Their read-only filesystem
tools inspect the prepared overlay; code evidence uses `workspace=true` to retain
exact source provenance. Archive validation failures stop allocation preparation
before a model call. Existing Audits retain their pinned definitions; select a
new `@3` profile for checks using prepared workspaces.


`semgrep-scan@1` runs offline Semgrep static security checks over an exact
`source` ZIP with the pinned installed rules, or an optional custom `rulepack`.
It requires `scan@1.scan_semgrep` and `tool@1`, without a model or engagement.
See [Runtime provisioning and invocation](../runtime/README.md#semgrep-static-checks).

`project-semgrep-scan@1` additionally publishes unassessed Project Findings through
`publish-findings@1`, with selected code windows and tool/rule/source/package
provenance. Source windows remain in evidence after the scanner Run is purged;
LLM validation and dedicated tool-origin filters are separate future work.

## Investigation Fact guidance successors

The following versions use exact primary sources, distinguish a selected frozen
`memories` snapshot from writable Memory, and explain correction after named input
errors. The eight-call quota applies only when `memories` is selected. Fact
publication requires an active ordinary Project (`kind=project`); known projectless
or evaluation-Project work skips it. Optional facts and publication failures retain
each Workflow's normal required reports and Audit evidence/conclusions. Tools,
model policies, budgets, result contracts and continuation remain unchanged.

| Existing exact selector | Fact-guidance successor |
| --- | --- |
| `audit-asvs-source-verification@3` | `audit-asvs-source-verification@4` |
| `audit-openapi-operation-observe@1` | `audit-openapi-operation-observe@2` |
| `audit-openapi-operation-trace@1` | `audit-openapi-operation-trace@2` |
| `audit-source-check@3` | `audit-source-check@4` |
| `audit-standard-source-review@3` | `audit-standard-source-review@4` |
| `audit-top10-source-risk@3` | `audit-top10-source-risk@4` |
| `audit-wstg-active-http@1` | `audit-wstg-active-http@2` |
| `likec4-from-workspace@1` | `likec4-from-workspace@2` |
| `likec4-from-workspace-streamline@1` | `likec4-from-workspace-streamline@2` |
| `openapi-from-workspace@1` | `openapi-from-workspace@2` |
| `openapi-from-workspace-streamline@1` | `openapi-from-workspace-streamline@2` |
| `security-analysis@1` | `security-analysis@2` |
| `source-findings-review@1` | `source-findings-review@2` |
| `source-openapi-prepare-work@1` | `source-openapi-prepare-work@2` |
| `taint-trace-from-workspace@1` | `taint-trace-from-workspace@2` |
| `taint-trace-from-workspace-compact@1` | `taint-trace-from-workspace-compact@2` |

The thirteen AuditProfile callers also have new exact versions:

| Existing exact selector | Caller successor |
| --- | --- |
| `hypothesis-research@3` | `hypothesis-research@4` |
| `hypothesis-research-grounded@1` | `hypothesis-research-grounded@2` |
| `openapi-operation-observe@1` | `openapi-operation-observe@2` |
| `openapi-operation-trace@1` | `openapi-operation-trace@2` |
| `owasp-asvs-5-0-l1-source-pilot@3` | `owasp-asvs-5-0-l1-source-pilot@4` |
| `owasp-asvs-5-0-l1-source-review@3` | `owasp-asvs-5-0-l1-source-review@4` |
| `owasp-top10-2025-source-risk@3` | `owasp-top10-2025-source-risk@4` |
| `owasp-wstg-4-2-active-http@1` | `owasp-wstg-4-2-active-http@2` |
| `owasp-wstg-4-2-fast-active-http@1` | `owasp-wstg-4-2-fast-active-http@2` |
| `owasp-wstg-4-2-fast-source-review@3` | `owasp-wstg-4-2-fast-source-review@4` |
| `owasp-wstg-4-2-source-review@3` | `owasp-wstg-4-2-source-review@4` |
| `source-checklist@3` | `source-checklist@4` |
| `source-openapi-sqlmap-scan@1` | `source-openapi-sqlmap-scan@2` |

Select the successor explicitly for new work. Previous configuration bodies
and catalog lock digests remain unchanged; frozen Run/Audit/Eval selections retain
exact identities. These authoring changes do not deploy a demo release or establish
a measured live-model quality improvement.

`hypothesis-source-cycle@1` is an opt-in iterative source Audit. Its required
`source` ZIP goes to `audit-hypothesis-source-generation@1` and
`audit-source-check@4`. Optional `material` accepts a text/JSON document;
optional `materials` accepts the ordinary exact material-set descriptor. Absent
supplementary inputs require no placeholder. Generation uses source readers,
selected documents and settled checks, with at most two proposed checks in the
initial task. Empty work stops continuation. Hard limits are 12 Tasks/Runs,
eight hypotheses, one attempt and two hours; reaching a bound is reported as a
limit, not a claim of exhaustive coverage. The configured model remains selected.

`hypothesis-source-cycle@2` selects `audit-source-check@5`, which also receives
optional `material` and `materials` inputs. The checker verifies documentary
claims against the selected exact documents and source, preserving missing
policy as uncertainty. `audit_completion_worker@2` raises only the response
ceiling from 4096 to 16384 tokens; the upstream model, temperature and other
budgets are unchanged. Existing checker/profile/policy identities remain pinned.

`hypothesis-source-cycle@3` selects `audit-hypothesis-source-generation@2`.
Its generator reads selected checking conclusions through `read_hypothesis_results`,
including bounded earlier observations retained by continuation. Technical gaps,
accepted judgments and truncated excerpts remain distinct. This version does not
add semantic deduplication, retry or stopping rules.

`source-checklist@5` accepts optional exact `material` (text/plain or JSON)
and `materials` (the ordinary material-set descriptor) alongside `source` and
`checklist`. Each assigned check receives those selected documents through
`audit-source-check@6`, the existing document-aware `audit_source_checker@5`
and common Artifact preparation. Omit supplementary inputs for source-only
checks; no placeholder is required. Material-set members retain the exact
selected revisions and must be readable by the selected Artifact tools.

Unlike `audit-source-check@5`, the new Workflow retains the original
`audit_completion_worker@1` budget, including the 4096-token response ceiling.
The new profile preserves `source-checklist@4` limits, batching, retries and
passive policy. Documents supply attributed context, not authority to execute
requests or proof of a security violation. Missing policy remains uncertainty.
The [paired demo study](../docs/research/source-checklist-documents-evaluation-20261209.md)
verified exact document reads but retained only6/36 assigned answers versus36/36
for the old checking closure at GLM/4096. This version is not recommended as a
replacement at that budget; the study preserves every failed attempt and cost.

`source-checklist@6` → `audit-source-check@7` retains the exact-document path
and selects `source_checklist_qwen4_32k@1`: the demo's Qwen4 route with a
32768-token response ceiling and 262144-token context. This explicit policy
preserves the other invocation and Audit budgets without changing global model
defaults. The matched eval control is `eval-source-checklist-control@2`, which
uses the original source-only instructions and the same Qwen4 policy.
The [Qwen4 repeat](../docs/research/source-checklist-qwen32k-evaluation-20261209.md)
retained all 72 answers: 26/36 correct judgments with documents versus 21/36
without. Policy checks improved; production uncertainty, one inverted verdict
and redundant Findings remain. This authored probe is not a general quality gate.

## Exact documents for source-standard Audits

The following `@5` profiles accept optional `material` (text/plain or JSON) and
`materials` (an ordinary exact material-set descriptor), alongside the source ZIP:

| AuditProfile | Checking Workflow | Fixed checks |
| --- | --- | ---: |
| `owasp-asvs-5-0-l1-source-pilot@5` | `audit-asvs-source-verification@5` | 5 |
| `owasp-asvs-5-0-l1-source-review@5` | `audit-standard-source-review@5` | 70 |
| `owasp-wstg-4-2-fast-source-review@5` | `audit-standard-source-review@5` | 16 |
| `owasp-wstg-4-2-source-review@5` | `audit-standard-source-review@5` | 94 |
| `owasp-top10-2025-source-risk@5` | `audit-top10-source-risk@5` | 10 |

The three checking templates select one shared document-reading instruction and
the existing `read_artifact` tool. Common Artifact preparation pins selected
versions, checks authority and prepares readable local material-set members.
Workers compare relevant documents with inspected code and retain both sources
through ordinary Audit evidence. Omit supplementary inputs for source-only work;
no placeholder is required. Documents and hypothesis grounds do not grant
operation authority or prove deployment properties.

These versions preserve the standard packages, seed selection, passive policy,
workspace and model/Audit budgets of their `@4` predecessors. Fixed check counts
do not imply complete live-standard coverage. This extends the document-delivery
capability proven for source-checklist; model quality has not been measured anew
for these five profiles. Catalog resolution covers every caller, and real process
checks exercise each shared family with absent, singleton and selected-set inputs.

## Supporting documents for workspace modeling

`openapi-from-workspace@3`, `openapi-from-workspace-streamline@3`,
`likec4-from-workspace@3` and `likec4-from-workspace-streamline@3` accept optional
`material` (text, Markdown, JSON, YAML or LikeC4 text) and `materials` (an exact
material-set descriptor). Both build and validation Stages receive the selection;
dependency/project discovery keeps its source/report context.

The existing Workers already select `read_artifact`; these successors reuse their
templates, domain mutation tools, validators, workspace checkpoints and budgets.
Documents clarify product terms, intended contracts and architecture constraints.
Implemented routes, schemas and components still require workspace evidence;
unresolved differences and deployment assumptions stay explicit. `existing_openapi`
and `existing_likec4` remain the separate seed inputs. Omit supplementary documents
for ordinary source-only work. No new live-model quality result is claimed.

## Supporting documents for investigations

`taint-trace-from-workspace@3`, `taint-trace-from-workspace-compact@3`,
`security-analysis@4` and `project-findings-review@3` accept optional `material`
and `materials` using the same exact-document contracts as workspace modeling.
Their existing `read_artifact` readers inspect relevant selected documents.

Documents clarify declared policy and architecture intent. Taint annotations still
require inspected workspace source; HTTP conclusions still require actual captures;
Project Finding reviews preserve exact source receipts, current metadata and the
selected snapshot. A document does not independently verify a Finding or change its
state, target or authorization scope. Missing premises and contradictions remain
explicit report limitations. Omit documents to use the original input path.

The successors retain all templates, tools, Skills, model and call budgets,
compaction/recovery, result and continuation contracts. The passive process proof
covers the taint and Project-review readers; security-analysis receives catalog
and authority-contract checks without performing HTTP/Caido target operations.
These are capability changes; model-quality gains have not been measured anew.

The document versions use free identities alongside separately qualified demo
Skill callers. The initial, never-deployed shipped document definitions at
`security-analysis@3` and `project-findings-review@2` are retired; their lock
entries remain reserved. Existing demo definitions at those identities remain
unchanged. The document successors retain the shipped baseline templates and do
not import the separate Skill experiment.

## Supporting documents for analysis-based modeling and preparation

`openapi-from-analysis@2` and `likec4-from-analysis@2` accept optional
`material` and `materials` alongside the exact source archive, selected analysis
reports and optional domain seed. Both build and validation read the selection
through their existing artifact tools. LikeC4 keeps its archive readers; OpenAPI
keeps its hydrated workspace. Documents clarify intended contracts and terminology;
implementation claims still require source evidence.

`source-openapi-prepare-work@3` accepts the same supplementary documents for its
OpenAPI build/validation Stages. Dependency/project discovery and the deterministic
Server preparation operation receive their original context. The exact generated
OpenAPI and existing selection arguments still bound the prepared work; documents
supply no scanning or network authority. No scanner runs as part of preparation.

These three successors reuse all templates, tools, Skills, model and call budgets,
source/report/seed roles, outputs and continuation policies. OpenAPI reuses the
existing document instructions; two LikeC4 instruction successors refer to the
selected archive. Real-process checks cover ordinary model outputs and bounded
operation preparation with scripted model responses. No new model-quality result
or automatic Audit-profile promotion is claimed.


The integrated Skill callers use `security-analysis@5` and
`project-findings-review@4`: earlier branch/demo Skill versions @3/@2 overlap
retired, reserved document identities in the shipped lock. Their methods,
templates, inputs, tools and model policies are unchanged; only the two shipped
version identities move. The existing document callers @4/@3 stay exact and
separate. Historical demo Skill definitions and qualification Runs are not
rewritten by this integration.

## Combined document and Skill investigation callers

`security-analysis@6`, `project-findings-review@5` and `findings-review@3`
accept optional `material` and `materials` while retaining the templates and
Skills of their integrated Skill predecessors (`@5`, `@4` and `@2`). Owners can
use selected documents and the existing investigation method in one Run.

Supplementary documents remain declared context. They do not prove a deployed
property, independently verify a Finding or authorize a new target, operation or
state decision. Collection/Project readers still inspect full exact proposals
and evidence, preserve receipt inventory and distinguish current metadata from
an explicitly retained snapshot. Report recommendations do not mutate Findings.

The three successors add no template, tool, Skill, model or call allowance.
Security and Project review reuse existing document instruction resources; the
closed-collection caller adds one Stage context instruction retaining its entire
previous collection method. Process checks exercise nonempty Finding/evidence
readers through the unchanged Skill-enabled templates, with absent and exact
single/set inputs. Skill content and investigation quality are not re-evaluated;
security-analysis has contract coverage without active HTTP/Caido traffic.

## Exact supporting documents for OpenAPI operation Audits

`openapi-operation-observe@3` and `openapi-operation-trace@3` accept optional
`material` (text, Markdown, JSON, YAML or LikeC4 text) and `materials` (an exact
material-set descriptor) alongside source and OpenAPI. Their checking callers
are `audit-openapi-operation-observe@3` and `audit-openapi-operation-trace@3`.
The ordinary deterministic preparation Run receives its original inputs only.

Each version-3 checker template adds the existing `read_artifact` tool to its
previous selections. Call `read_audit_task` first, inspect relevant exact documents,
and distinguish declared intent from inspected code and deployment observations.
Retain useful already read text with the existing Audit `evidence` tool alongside
source observations; reading alone records no evidence or conclusion.

The successors preserve source/graph methods, the trace Skill, Finding and
annotation facades, Runtime result assembly and all model/Audit limits. Both
profiles retain passive policy and the original maximum 256 prepared operations
and 257 tasks. Three bounded process scenarios execute their complete original
preparation/check path with absent, singleton and selected-set documents. Exact
old document bytes remain in Audit evidence after the current Project revision
advances. No active target operation or new live-model quality measurement is
part of this package.

## Dynamic web-chain hypotheses

`vulnerability-chaining@1` is an ordinary dynamic HTTP checking Workflow. Its
`vulnerability_chain_verifier@1` uses existing HTTP/session/capture operations,
chaining/auth/exploit Skills and Runtime-owned Audit conclusions. It keeps a
whole-chain sequence inside one verification Run, and optional source/docs are
supporting data rather than live proof. It publishes native conclusions and may save a supplementary Run-local Markdown
note before final submission; it has no finding mutations or proposal tools.

The `vulnerability-chaining@1` AuditProfile binds a required brief and engagement,
optional source/documents, initial dynamic observations and bounded native
continuation. `vulnerability-chain-proposals@1` passively proposes ordinary chain
and bridge Hypotheses from exact settled observations; Audit owns identity and
checking admission. Empty decisions are valid and all work shares six Task/Run
slots. Scoped bridge results do not implicitly confirm a parent chain.

See [the web-chain guide](../docs/guides/vulnerability-chaining.md) for inputs,
execution and evidence limits. These additions do not change existing callers,
model defaults, Skill package bytes or historical qualification outcomes.

## Source finding, control and open-premise method

`source-checklist@7` selects `audit-source-check@8`, with the same Qwen4/32768
policy and exact document inputs as `source-checklist@6`. The five source-standard
profiles in the table above also have explicit `@6` successors, selecting the
three checking Workflows at `@6`. Their fixed checks, standard packages, model
and invocation budgets, passive policy and result assembly remain unchanged.

Four checker templates at `@6` add the existing `source-review-evidence` Skill
and instructions to load it after reading the assigned task. Inspect actor
authority, controlled input, actual guard order and security effect; distinguish
a supported finding, scoped control and unresolved premise, and group variants
of one causal defect. The original trace/vuln-scan methods and exact evidence
contracts remain authoritative. Skill loading consumes the existing allowance.
These are opt-in method variants; delivery checks establish no quality gain.

## Bounded graph and scanner leads for source review

`source-checklist-graph@1` selects `audit-source-check-graph@1` and
`audit_source_checker@7`. It preserves `source-checklist@7` inputs, passive
policy, batch/evidence rules and Qwen4/32768 budget, adding six read-only graph
operations for bounded interfile questions. Select it when structural links
are useful and graph-capable local Runtime capacity is available. The Scheduler
requires those capabilities. Missing or truncated graph results require source
inspection and uncertainty; they do not prove safety.

`semgrep-source-review@1` runs the existing model-free `semgrep-scan@1` once,
then one ordinary source review using `source_findings_reviewer@6`. Supply an
exact source ZIP and optional exact rulepack and supporting documents. Its
Markdown `report` and JSON `scan_report` are ordinary exact outputs. The scanner
retains its installed-rule digest pin and 300/330-second deadlines. Review uses
the unchanged configured worker policy and completion budget, plus one Artifact
reader. Failed preparation fails without invoking review. No scanner candidate
is automatically published; matches and empty scans both require interpretation
against actual source, controls and truthful coverage gaps. These selectors
provide capabilities; live quality is measured separately.

## Saved sitemap and OpenAPI documents

Use [sitemap-openapi-reconcile@1](workflows/sitemap_openapi_reconcile.yaml)
to compare a full saved Project map and OpenAPI contract. Use
[sitemap-openapi-apply@1](workflows/sitemap_openapi_apply.yaml) for an explicit
guarded update. Both run entirely on Server. Distinct report slots keep their
Project output bindings and recommendations independent. See the
[Project Run example](../docs/guides/project-workflows.md#compare-and-apply-a-saved-openapi-contract).

## Controlled HTTP discovery followed by review

`web-discovery-review@1` is an explicit one-task AuditProfile. Supply exact
`brief`, `engagement` and `wordlist` inputs plus required `target` containing
`FUZZ`; optional source and exact `materials` remain supporting context. Its
ordinary `web-discovery-review@1` Workflow runs the existing controlled ffuf once
then one HTTP checker, retaining JSON `discovery_report` and native `result`.
The scanner remains model-free; the checker preserves its configured policy,
tools, Skills and budget. Failed discovery invokes no review.

Matches, wildcard/soft-404 responses and optional source are not verified effects.
The reviewer reads the exact report, inspects fresh scoped controls and bodies,
and records the report with actual captures as accepted evidence. This initial
task is exploration and has no verdict. Use `vulnerability-chaining@1` for
separate assertion checks, and native Finding checks for source/new-baseline
retest; see [independent verification](../docs/guides/discovery-verification-retest.md).
No new transport, sitemap release guarantee or automatic analyst decision is added.

## Explicit Nuclei HTTP presets

`openapi-nuclei-response-policy@1` selects three fixed GET rules for the exact
prepared OpenAPI URLs: `http-missing-security-headers`, `weak-csp-detect` and
`csp-script-src-wildcard`. It uses `audit-openapi-nuclei-scan@2` and
`audit-nuclei-scan@2`, pinning the same complete installed package as the Web
scanner. Existing sixteen-operation/task, scan, credential and deadline bounds
remain unchanged. Supply the original exact OpenAPI/engagement and required
`server`/`operations`; `credential_id` and request values retain existing rules.

`web-nuclei-http-methods@1` selects exactly `http-trace` and `options-method`
over one exact Web target using the unchanged Web scanner. Engagement must
explicitly permit the actual TRACE/OPTIONS requests; selecting the preset grants
no method or credential authority.

Both presets freeze the installed package digest
`sha256:51a3bd4eef14e95bdeb0bad14ca4bd9bd455479a7044b244b76dee8f6dba5014`
and expose no template/tag/severity or custom-rulepack override. Use the existing
generic profiles for a separately chosen rule selection. All five rules are
informational observations: header/CSP posture or advertised methods do not
establish an exploitable defect, standard coverage or security. No model is
invoked and no analyst verdict is set. Current cookie JavaScript and raw-HTTP
CORS templates are outside these controlled presets. Package drift stops before
traffic; missing/denied/partial outcomes remain explicit native gaps.

The opt-in native gate `make test-nuclei-web-installed` includes shipped-preset
conformance against that complete package. Set
`CONTRACTOR_TEST_NUCLEI_TEMPLATES_DIR` to its already provisioned directory;
the gate fails when it is missing and does not download or update rules.

## Passive HTTP/cache evidence review

`findings-review@4` retains the exact collection and optional document contract
of `@3`, selecting `findings_analyst@3` with the additional
`http-boundary-review` Skill. Its two optional references distinguish cache-key,
actor and component-interpretation evidence from unsupported claims. Existing
tools, model policies, budgets, outputs and transitions are unchanged.

This caller interprets retained records and writes the ordinary Markdown report.
It adds no target requests, execution, finding mutation or dispatch capability.
Source code remains optional supporting context. See the
[HTTP boundary review guide](../docs/guides/http-boundary-review.md) and its
synthetic fixture/semantic-assessment limits.

## Passive GraphQL and OAuth/OIDC evidence review

`findings-review@5` / `findings_analyst@4` adds `graphql-policy-review` and
`auth-v3` to the same passive collection/document reviewer. GraphQL references
cover authorization and partial-response interpretation; federation references
cover issuer/client/session bindings and account linking. `auth-v3` preserves
the two `auth-v2` session references and keeps its caller passive. Earlier
identities and all tools, models, budgets and report contracts remain exact.

Supply retained observations as optional exact materials; source stays optional.
See the [GraphQL/OIDC review guide](../docs/guides/graphql-oidc-review.md) for
input examples, private synthetic expectations and process-test limits. This
selection adds no target transport or automatic Finding decision.

## Passive browser and WebSocket/SSE evidence review

`findings-review@6` / `findings_analyst@5` adds two separate Skills:
`browser-evidence-review` for context/capture and client/server effects, and
`websocket-sse-review` for connection/message policy and actual event delivery.
Their four references load only for the selected claim. Tools, models, budgets,
collection/materials, report and transitions remain the exact `@5` contract.

Source remains optional. These methods interpret retained evidence; they add
no browser automation, stream client, target traffic or Finding mutation. See
the [browser/stream guide](../docs/guides/browser-stream-review.md) for inputs,
synthetic controls, private expectations and process-proof limits.

## Evidence-grounded vulnerability and source review

`vuln-scan-v2` and `trace-evidence-v2` distinguish required protection, effective
controls, supported violations and unseen premises. New source checklist/graph,
WSTG, ASVS and Top10 Profile versions select the immutable successors while
preserving all tools, models, standard denominators, material mappings and
native evidence/results. `findings-review@7` adds `vuln-scan-v2` to passive
retained-observation review, with source optional on that path.

No active probe, annotation/status grammar, weighted score or new result format
is introduced. See the [vulnerability evidence guide](../docs/guides/vulnerability-evidence-review.md)
for exact selectors, four optional references and structural verification limits.

## Adopted narrow source cycle

`hypothesis-source-cycle@5` is the recommended selection for new iterative
source-only Audits by user decision on2026-12-11 after the completed R2 pilot.
The comparison with `@4` selects the
same models, policies, tools, Skills, inputs and Audit limits. Checker@10 judges
only its assigned assertion and necessary premises; the Stage carries a short
instruction instead of repeating the full checker contract. Generator@4 uses
selected exact outcomes to justify new work, preserves documentary policy inputs,
and saves empty work when no useful distinguishing check remains. These are
instruction-level methods, not semantic deduplication guarantees or new stop codes.
See [the proposal and adoption decision](../docs/proposals/0064-narrow-audit-cycle-pilot.md)
and [the completed comparison](../docs/research/narrow-audit-budget-repeat-20261211.md).
Profile5 is already published; the UI selects the newest version in its family.
API callers choose its exact name/version. No new identity or mutable default
registry is needed. Earlier Audit/Eval pins stay exact. The small pilot has no
native human score and does not establish universal superiority. Keep the
configured model and local Qwen admission1; use the existing bounded budget
context and pre-save validation. Other profile families are not changed.

## Compare and package exact documents

The following Workflows run on Server without a Runtime or model. Document rebase and apply require a Project.
Each name also selects the corresponding Stage operation. Select exact input
artifacts through ordinary Run creation.

| Workflow | Supply | Receive |
| --- | --- | --- |
| `openapi-diff@1` | `before` and `after` YAML or JSON | JSON operation changes and a Markdown report |
| `source-diff@1` | `before` and `after` source ZIPs | File status and digests, with a unified patch for text files |
| `audit-report-diff@1` | Two exported same-Project `report.json` documents as `before` and `after` | Technical progress comparison in JSON and Markdown |
| `artifact-manifest@1` | `source`, optionally `dependency_report`, `project_report`, `document` | Exact content manifest |
| `artifact-text-diff@1` | `before` and `after` text | Unified patch |
| [`document-merge@1`](../docs/guides/project-workflows.md#merge-independent-document-edits) | Exact common `base`, current `left` and proposed `right` | `merged_document` with the input media type and `merge_patch` against `left`, or a conflict |
| [`document-merge@2`](../docs/guides/project-workflows.md#review-and-apply-run-outputs) | Same inputs as v1 | Merged document, patch and JSON report, or a Run-local conflict report |
| `document-rebase@1` | `current` Project document and an exact contribution from another Run | Rebased document, review patch and report, or a Run-local conflict report |
| `document-apply@1` | `current` Project document and the reviewed exact Run output | Conditional replacement with lineage and an application report |
| `document-compose@1` | Markdown `first`, `second`, optional `third` | One Markdown document with contents and sources |
| `material-set-merge@1` | Exact material sets `left` and `right` | Reusable selection with duplicates collapsed |
| `artifact-archive@1` | `source`, optionally `document`, `report`, `changes` | ZIP with a manifest and files named by slot |
| `workspace-overlay-merge@1` | Exact managed text ZIP `source` and two cumulative states `left`, `right` | Canonical merged state, or failure on conflict |
| `analysis-provenance-check@1` | `source`, `dependency_report`, `project_report`, `manifest` | Confirmation that all three selected contents match the supplied manifest |

The historical workspace and Streamline versions at `@4` produced an
`analysis_manifest` for the analysis-only versions at `@3`. These pins
remain distinct from the direct builders' `document_manifest`. Direct
builders compare the checked output with the selected seed, or record
that no baseline was supplied. OpenAPI produces `openapi_change_diff`
and `openapi_change_report`. LikeC4 produces `likec4_change_patch`.
See [Server operation limits and formats](../docs/spec/execution/server-operations.md).

## Checked document generation

OpenAPI builders declare the optional Stage alias `existing_openapi`.
During allocation Runtime resumes `openapi/openapi`, copies the pinned
input when supplied, or starts an OpenAPI 3.0.3 document. Builders can
edit metadata with `set_openapi_info` immediately. Validators still load
`openapi_candidate` explicitly. See [TLS-R21](../docs/spec/tools/toolsets.md).

The @5 workspace workflows combine building, local verification and repairs
in one Worker after discovery. They select `openapi-documents` or
`likec4-documents` and require a Runtime advertising the corresponding check.
An unfinished batch cannot complete on a previous revision. The Worker can
continue under the configured model budget. Stage retry and the existing
summarized escalation bound further work and preserve Run-scoped revisions.

Review the validation report alongside the output. The OpenAPI check covers
a subset of Python and Go registrations. Look for unresolved mounts,
unsupported frameworks and runtime registration. A clean static check alone
does not measure recall against the whole application. LikeC4 reviews compiled
views and recognizable reply labels. Manually verify architectural intent.
