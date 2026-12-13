# Backlog

Generated from the task files by `make tasks-backlog`; do not edit by hand.
`make lint` fails when this file is stale. New tasks start from
[templates/](templates/); the task policy is in [index.yml](index.yml) and
the epics are in [epics.yml](epics.yml).

112 open tasks: 28 in progress, 65 pending, 1 partial, 18 deferred. 2085 finished: 2061 completed, 24 archived.

## In progress

| Task | Epic | Kind | Priority | Title |
| --- | --- | --- | --- | --- |
| [V261-001](v261-001-stabilize-release-gate-process-tests.yml) | quality | chore | P1 | Restore the deterministic release process gate |
| [V341-001](v341-001-investigate-ci-tolerance-bumps.yml) | quality | chore | P2 | Investigate tolerances raised to unblock CI |
| [V401-007](v401-007-runtime-suite-on-macos.yml) | quality | chore | P3 | Make the Runtime suite pass on macOS: declare the Linux-only Podman tests, make the other tests portable and file the macOS defects |
| [V407-039](v407-039-close-server-runtime-review.yml) | quality | chore | P3 | Close the validated Server and Runtime review with explicit dispositions and verification |
| [V417-004](v417-004-shared-session-context-compaction.yml) | planner-worker | feature | P1 | Preserve compacted context across shared-session invocations |
| [V420-006](v420-006-shipped-planner-compaction.yml) | planner-worker | feature | P1 | Accept shipped Planner compaction and native YAML reuse |
| [V425-034](v425-034-allocation-prepare-rollback.yml) | execution-core | chore | P3 | Accept the implemented Allocation preparation rollback consolidation |
| [V486-001](v486-001-portable-linux-kit.yml) | operations | chore | P3 | Prepare a portable Linux Contractor installation |
| [V508-001](v508-001-investigation-fact-guidance.yml) | workflows | chore | P2 | Accept the shipped exact-source Fact guidance across investigation Workflows |
| [V547-001](v547-001-long-source-cycle-eval.yml) | evals | chore | P1 | Compare long source hypothesis cycles under shared real compaction and accumulating results |
| [V547-002](v547-002-compactor-capacity-repeat.yml) | evals | chore | P1 | Repeat the entire long-cycle comparison with adequate same-model compactor output capacity |
| [V547-007](v547-007-summary-repair-long-cycle-repeat.yml) | evals | chore | P1 | Repeat both long-cycle profiles after bounded compaction summary repair |
| [V549-004](v549-004-state-sizing.yml) | planner-worker | defect | P2 | Bound repeated Worker State JSON sizing |
| [V564-006](v564-006-terminal-summary-capacity.yml) | planner-worker | defect | P1 | Fit terminal Worker history to the effective auxiliary request budget |
| [V564-007](v564-007-worker-checkpoint-capacity.yml) | planner-worker | defect | P1 | Bound the Worker checkpoint prefix by the effective compactor request capacity |
| [V566-010](v566-010-operation-sources.yml) | planner-worker | feature | P1 | Cite exact Worker tool observations from evidence, finding and fact |
| [V568-001](v568-001-evidence.yml) | workflows | defect | P1 | Keep source evidence across incremental OpenAPI edits |
| [V568-002](v568-002-initialize.yml) | workflows | defect | P1 | Prevent accidental reinitialization of OpenAPI documents |
| [V568-003](v568-003-patterns.yml) | workspaces | defect | P1 | Support extension alternatives and literal route folders in model globs |
| [V568-004](v568-004-metadata.yml) | workflows | defect | P2 | Validate OpenAPI info text before publication |
| [V568-005](v568-005-archive.yml) | workflows | defect | P2 | Prepare pinned source trees at allocation time |
| [V568-006](v568-006-pagination.yml) | workspaces | defect | P2 | Avoid empty trailing pages in workspace listings |
| [V568-007](v568-007-destinations.yml) | workspaces | defect | P2 | Explain workspace copy and move destinations |
| [V568-008](v568-008-document-names.yml) | workflows | defect | P2 | Give portable binding guidance for document tools |
| [V568-009](v568-009-history.yml) | planner-worker | defect | P3 | Explain an empty Worker context archive |
| [V568-010](v568-010-workspace-catalog.yml) | workflows | feature | P1 | Declare pinned project workspaces for existing source readers |
| [V568-011](v568-011-optional-workspace.yml) | workspaces | feature | P1 | Preserve optional source input when projecting a read-only workspace |
| [V568-012](v568-012-catalog-removal-fixture.yml) | workflows | defect | P2 | Keep staged catalog removal consistent with all standard consumers |

## Pending

### Run execution core (`execution-core`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V425-016](v425-016-run-event-history-bound.yml) | chore | P3 | — | Bound or detect the per-Run event history and delete it in bounded batches |
| [V469-002](v469-002-opencode-audit-runtime.yml) | feature | P1 | V469-001 | Run OpenCode in one retained Audit environment through existing A2A |
| [V567-002](v567-002-reservation-model-routes.yml) | chore | P2 | — | Derive Planner recovery admission and binding from the same reservation |
| [V567-003](v567-003-planner-model-access.yml) | chore | P2 | V567-004 | Remove the duplicate Planner credential read when admission guarantees permit it |
| [V567-004](v567-004-prepare-stage-roles.yml) | chore | P2 | — | Build the Stage allocation requirements once and preserve each role through preparation |
| [V567-010](v567-010-allocation-cleanup-steps.yml) | chore | P2 | — | Consolidate repeated cleanup mechanics within one Runtime allocation |
| [V567-011](v567-011-scheduler-terminal-recovery.yml) | chore | P2 | V567-004 | Share terminal Stage recovery mechanics and retain outcome-specific commits |
| [V567-012](v567-012-worker-completion-authority.yml) | chore | P2 | V567-004 | Share completion authority checks for Audit Runs and ordinary Finding checks |

### Planners and the Worker model boundary (`planner-worker`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V420-003](v420-003-planner-compaction-fault-scale-conformance.yml) | chore | P1 | — | Verify Planner compaction persistence cancellation and scale boundaries |
| [V420-004](v420-004-planner-compaction-diagnostics.yml) | feature | P1 | — | Expose bounded truthful Planner compaction diagnostics |
| [V469-001](v469-001-opencode-audit-prototype.yml) | chore | P1 | — | Prove two ordinary Runs can reuse one OpenCode Audit container |
| [V529-004](v529-004-bounded-review-response-recovery.yml) | feature | P2 | — | Select existing bounded response recovery for compatible review callers |
| [V567-001](v567-001-planner-tool-dispatch.yml) | chore | P3 | — | Remove obsolete Go adapters from Planner Memory and State dispatch |
| [V567-005](v567-005-stage-result-rules.yml) | chore | P2 | — | Share Stage candidate rules while preserving independent acceptance checks |
| [V567-006](v567-006-batch-planner-artifact-reads.yml) | chore | P2 | V567-005 | Batch exact result metadata reads for Planner candidates |
| [V567-007](v567-007-planner-operation-phases.yml) | chore | P2 | — | Make the legal Planner host transitions explicit |
| [V567-008](v567-008-auxiliary-inference.yml) | chore | P2 | — | Share final request admission and one-shot response handling across auxiliary calls |
| [V567-009](v567-009-capacity-diagnostics.yml) | feature | P2 | V567-008 | Explain auxiliary input-capacity rejections using measured numeric facts |
| [V567-019](v567-019-checkpoint-rpc-evidence.yml) | chore | P3 | V567-007 | Measure the checkpoint confirmation boundary before proposing an RPC change |

### HTTP and Caido tools (`http-tools`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V410-009](v410-009-sitemap-browser-collection.yml) | feature | P2 | V410-007 | Collect managed Playwright network observations into the sitemap |
| [V412-004](v412-004-trusted-pentest-callback-proof.yml) | feature | P2 | V411-016 | Use existing Interactsh tools as bounded HTTP investigation evidence |

### Scanner tool Workers and scan planning (`scan-tools`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V55-009](v55-009-scan-candidate-ranking.yml) | feature | P2 | — | Optionally rank existing scan candidates with an LLM |
| [V410-026](v410-026-sitemap-source-comparison.yml) | chore | P2 | — | Compare transport observations and scanner report projections for sitemap |

### Workflow catalog and document workflows (`workflows`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V410-006](v410-006-sitemap-workflow-composition.yml) | feature | P1 | — | Complete standalone sitemap composition and exact snapshot handoff |
| [V410-025](v410-025-sitemap-audit-composition.yml) | feature | P1 | V410-007 | Compose exact sitemap artifacts through ordinary Audit tasks |
| [V411-014](v411-014-pentest-discovery-surface.yml) | feature | P1 | V410-025 | Discover URL-only targets using HTTP tools and the shared sitemap |
| [V412-003](v412-003-browser-pentest-profiles-and-gate.yml) | feature | P2 | V410-009, V411-020 | Compose optional browser investigation with truthful availability and results |
| [V564-003](v564-003-workflow-result-routing.yml) | feature | P2 | V564-002 | Restore one clipped qualification inside a selected Workflow overview |
| [V567-013](v567-013-workflow-usage-inventory.yml) | chore | P2 | — | Inventory authored Workflow options and live consumers before narrowing the DSL |
| [V567-014](v567-014-auxiliary-policy-defaults.yml) | chore | P3 | V567-013 | Teach Workflow authors when canonical auxiliary policy overrides can be omitted |
| [V567-015](v567-015-validate-workflow-draft.yml) | feature | P2 | — | Check an applied Workflow draft against the installed catalog without publishing |

### Audits (`audits`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V64-005](v64-005-independent-priority-verdicts.yml) | feature | P2 | — | Optionally rank the common Audit ready-task shortlist |
| [V64-011](v64-011-audit-priority-release.yml) | feature | P1 | V425-017 | Gate the basic Audit research scenario and complexity reduction |
| [V64-015](v64-015-audit-research-frontier.yml) | feature | P2 | V64-011 | Measure whether a larger Audit frontier needs incremental indexing |
| [V64-016](v64-016-audit-research-ranking-evaluation.yml) | chore | P2 | V64-005, V64-011 | Evaluate optional Audit ranking against the deterministic baseline |
| [V64-017](v64-017-audit-attack-tree-projection.yml) | feature | P2 | V64-011 | Project optional attack trees over retained research conclusions |
| [V64-018](v64-018-audit-research-pentest-integration.yml) | feature | P2 | V64-011, V411-020 | Compose optional hypothesis generation with ordinary HTTP Audit tasks |
| [V411-016](v411-016-pentest-proof-report.yml) | feature | P1 | V411-014 | Show HTTP engagement context and gaps in ordinary retained Audit reports |
| [V425-017](v425-017-machine-report-ceiling-test.yml) | chore | P3 | — | Drive the cumulative 64 MiB machine report check to its rejection in a test |
| [V469-004](v469-004-opencode-audit-workflow.yml) | feature | P1 | V469-003 | Ship the minimal OpenCode Audit workflow and environment view |
| [V564-001](v564-001-audit-observation-origins.yml) | feature | P2 | — | Isolate Audit continuation strategy and show shared grounds in the selected results |

### Evaluations (`evals`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V411-021](v411-021-pentest-frozen-live-quality-evaluation.yml) | chore | P2 | V411-020 | Evaluate HTTP investigation quality with frozen repeated comparisons |
| [V515-001](v515-001-mechanical-flow-id-eval.yml) | chore | P2 | — | Evaluate deterministic flow IDs without model participation |
| [V524-003](v524-003-full-context-control-study.yml) | chore | P2 | V522-002 | Compare context reduction against ordinary full context within each Planner scheme |
| [V529-006](v529-006-review-followups-demo-proof.yml) | chore | P2 | — | Verify the combined source-review improvements on the existing demo |
| [V539-002](v539-002-large-cross-file-graph-evaluation.yml) | chore | P2 | — | Evaluate graph navigation and fresh annotations on large cross-file source tasks |
| [V564-002](v564-002-research-context-accounting.yml) | feature | P2 | V564-001 | Separate Audit selection loss from clipping and measure publication quality |
| [V567-020](v567-020-eval-cancellation-intent.yml) | chore | P3 | — | Share cancellation intent bookkeeping between native Eval execution adapters |

### Podman sandbox (`sandbox`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V411-013](v411-013-pentest-sandbox-integration.yml) | feature | P1 | — | Compose the existing networked sandbox into HTTP investigations |
| [V469-003](v469-003-opencode-audit-recovery.yml) | chore | P1 | V469-002 | Verify retained environment recovery and deletion across owner failures |

### Web UI (`ui`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V411-018](v411-018-pentest-ui-journey.yml) | feature | P1 | V411-017 | Build the ordinary HTTP Audit setup and evidence UI journey |
| [V567-016](v567-016-studio-validation-ownership.yml) | chore | P2 | V567-015 | Retire duplicate Workflow semantic checks from Studio after server parity |

### Operations, authentication, CLI and deployment (`operations`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V473-003](v473-003-model-recovery-diagnostics.yml) | feature | P1 | — | Explain model recovery costs and verify zero and partial fact extraction |

### Public API and wire contracts (`api-contracts`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V411-017](v411-017-pentest-api-cli.yml) | feature | P1 | V411-016 | Expose HTTP engagement setup and results through existing API and CLI |

### PostgreSQL persistence and schema (`persistence`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V425-005](v425-005-stored-size-bounds-agree.yml) | defect | P2 | — | Make Go validation, stored-size CHECKs and the limits registry agree on every remaining column |
| [V425-015](v425-015-optional-filter-generic-plans.yml) | chore | P3 | — | Measure the generic plans of optional-filter predicates and bound the ones that scan |
| [V518-001](v518-001-fold-audit-request-receipts.yml) | chore | P3 | — | Store one-time Audit request keys on the Audit without weakening replay |

### Quality, CI and process (`quality`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V347-001](v347-001-protect-main-branch.yml) | chore | P1 | — | Protect main with a required check |
| [V410-007](v410-007-sitemap-release-gate.yml) | chore | P1 | V410-006 | Verify the standalone sitemap slice across scale and lifecycle boundaries |
| [V411-020](v411-020-pentest-http-release-gate.yml) | chore | P1 | V64-011, V411-013, V411-014, V411-016, V411-017, V411-018, V410-025 | Gate the composed ordinary HTTP pentest through real processes |
| [V420-005](v420-005-planner-compaction-release-gate.yml) | chore | P1 | V420-006, V420-003, V420-004 | Accept Planner compaction through real-process and integrated release gates |
| [V425-014](v425-014-runtime-tests-fail-on-macos.yml) | chore | P3 | — | Make the Runtime process-liveness assertions able to fail on macOS |
| [V433-005](v433-005-runtime-resource-bounds-gate.yml) | chore | P3 | — | Verify the Runtime resource-bound fixes and reconcile the review dispositions |
| [V469-005](v469-005-opencode-audit-release.yml) | chore | P1 | V469-004 | Accept the minimal OpenCode Audit environment through real release gates |
| [V567-021](v567-021-architecture-consolidation-acceptance.yml) | chore | P2 | V567-001, V567-002, V567-003, V567-004, V567-005, V567-006, V567-007, V567-008, V567-009, V567-010, V567-011, V567-012, V567-013, V567-014 | Verify the consolidated execution paths and document remaining product decisions |

## Partial (non-blocking)

Accepted partial delivery; remaining gaps are recorded in each task.

| Task | Epic | Kind | Priority | Title |
| --- | --- | --- | --- | --- |
| [V411-015](v411-015-http-pentest-workflow-presets.yml) | workflows | feature | P1 | Demonstrate an ordinary HTTP Workflow on the lean Audit path |

## Deferred

| Task | Epic | Since | Reactivate when |
| --- | --- | --- | --- |
| [V40-002](v40-002-agent-instruction-paired-runner.yml) | evals | 2026-12-03 | The user selects a concrete unanswered instruction question and explicitly resumes the series after reviewing a current-contract experiment with new immutable identities, caller mappings, denominator, budgets and gates. |
| [V40-003](v40-003-agent-instruction-eval-decision.yml) | evals | 2026-12-03 | The user selects a concrete unanswered instruction question and explicitly resumes the series after reviewing a current-contract experiment with new immutable identities, caller mappings, denominator, budgets and gates. |
| [V61-001](v61-001-toolset-configuration-contracts.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V61-002](v61-002-toolset-runtime-config-store.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V61-003](v61-003-run-toolset-pinning-allocation.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V61-004](v61-004-allocation-tool-discovery.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V61-005](v61-005-mcp-session-lifecycle.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V61-006](v61-006-mcp-tools-adk.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V61-007](v61-007-toolset-configuration-read-api.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V61-008](v61-008-toolset-connections-ui.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V61-009](v61-009-toolset-configuration-release.yml) | runtime-config | 2026-10-11 | Explicit user decision that external MCP tools are needed (for example for autonomous pentest Audits, proposal 0033); then port the branch onto main rather than reimplementing, renumber its migration and rerun the V61-009 release gate. |
| [V62-008](v62-008-project-analysis-preparation.yml) | audits | 2026-09-20 | Explicit user approval of standalone analysis-report reuse and the additional two-Workflow chain. |
| [V365-016](v365-016-fold-planner-execution-reports.yml) | persistence | 2026-10-04 | Explicit user approval of making Planner reports a mutable slot on stage_metrics. |
| [V410-008](v410-008-sitemap-caido-history.yml) | http-tools | 2026-12-12 | The user explicitly selects incremental Caido history for a concrete consumer. |
| [V425-001](v425-001-apfs-opaque-leaf-normalization.yml) | workspaces | 2026-11-02 | Explicit user decision to require separate macOS filename hardening; first rescope its acceptance and dedicated coverage rather than treating this Linux fixture as a required macOS test. |
| [V425-002](v425-002-trailmark-mirror-path-max.yml) | code-analysis | 2026-11-02 | Explicit user decision to require separate macOS long-path support; first rescope its acceptance and dedicated coverage rather than treating this Linux fixture as a required macOS test. |
| [V522-002](v522-002-deadlock-fixed-demo-comparison.yml) | evals | 2026-12-03 | The user explicitly resumes this comparison. Revalidate deployed source, configuration, model, debug delivery, network and capacity pins, then freeze the exact current closure before any new registration or dispatch. |
| [V534-002](v534-002-controlled-sandbox-bridge-egress.yml) | sandbox | 2026-12-02 | Explicit user request to resume the separately scoped sandbox boundary, followed by the recorded ingress/profile decision and real Linux prerequisites. |

## Epics

All tasks of each epic by kind, and how many later tasks name one of its
tasks in `introduced_by`.

| Epic | Open | Feature | Defect | Chore | Later fixes caused |
| --- | ---: | ---: | ---: | ---: | ---: |
| Run execution core (`execution-core`) | 9 | 55 | 93 | 64 | 134 |
| Planners and the Worker model boundary (`planner-worker`) | 18 | 60 | 82 | 65 | 135 |
| Runtime labels, configuration and credentials (`runtime-config`) | 9 | 26 | 16 | 5 | 48 |
| Shared Memory tools (`memory`) | 0 | 8 | 10 | 3 | 16 |
| Agent Skills (`agent-skills`) | 0 | 23 | 7 | 2 | 7 |
| Run workspaces and project filesystem (`workspaces`) | 5 | 17 | 32 | 8 | 33 |
| Code analysis and taint annotations (`code-analysis`) | 1 | 14 | 19 | 2 | 24 |
| HTTP and Caido tools (`http-tools`) | 3 | 28 | 41 | 19 | 43 |
| Scanner tool Workers and scan planning (`scan-tools`) | 2 | 22 | 16 | 13 | 35 |
| Findings tools and collections (`findings`) | 0 | 30 | 26 | 18 | 47 |
| Workflow catalog and document workflows (`workflows`) | 17 | 46 | 34 | 25 | 52 |
| Projects, artifacts and lifecycle controls (`projects-artifacts`) | 0 | 44 | 51 | 27 | 92 |
| Audits (`audits`) | 11 | 86 | 115 | 49 | 199 |
| Evaluations (`evals`) | 13 | 30 | 72 | 72 | 89 |
| Podman sandbox (`sandbox`) | 3 | 13 | 2 | 5 | 7 |
| Web UI (`ui`) | 2 | 70 | 97 | 50 | 101 |
| Operations, authentication, CLI and deployment (`operations`) | 2 | 23 | 69 | 18 | 47 |
| Public API and wire contracts (`api-contracts`) | 1 | 3 | 44 | 31 | 22 |
| PostgreSQL persistence and schema (`persistence`) | 4 | 0 | 31 | 55 | 24 |
| Quality, CI and process (`quality`) | 12 | 2 | 40 | 169 | 34 |
