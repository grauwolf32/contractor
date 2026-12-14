# Backlog

Generated from the task files by `make tasks-backlog`; do not edit by hand.
`make lint` fails when this file is stale. New tasks start from
[templates/](templates/); the task policy is in [index.yml](index.yml) and
the epics are in [epics.yml](epics.yml).

155 open tasks: 24 in progress, 109 pending, 4 partial, 18 deferred. 2260 finished: 2235 completed, 25 archived.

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
| [V458-021](v458-021-model-token-attribution.yml) | operations | feature | P2 | Preserve token usage by selected model for Runs and Spend |
| [V486-001](v486-001-portable-linux-kit.yml) | operations | chore | P3 | Prepare a portable Linux Contractor installation |
| [V508-001](v508-001-investigation-fact-guidance.yml) | workflows | chore | P2 | Accept the shipped exact-source Fact guidance across investigation Workflows |
| [V547-001](v547-001-long-source-cycle-eval.yml) | evals | chore | P1 | Compare long source hypothesis cycles under shared real compaction and accumulating results |
| [V547-002](v547-002-compactor-capacity-repeat.yml) | evals | chore | P1 | Repeat the entire long-cycle comparison with adequate same-model compactor output capacity |
| [V547-007](v547-007-summary-repair-long-cycle-repeat.yml) | evals | chore | P1 | Repeat both long-cycle profiles after bounded compaction summary repair |
| [V549-004](v549-004-state-sizing.yml) | planner-worker | defect | P2 | Bound repeated Worker State JSON sizing |
| [V563-108](v563-108-retire-catalog-versions.yml) | workflows | chore | P2 | Retire superseded AuditProfile and Workflow versions from the shipped catalog |
| [V564-006](v564-006-terminal-summary-capacity.yml) | planner-worker | defect | P1 | Fit terminal Worker history to the effective auxiliary request budget |
| [V564-007](v564-007-worker-checkpoint-capacity.yml) | planner-worker | defect | P1 | Bound the Worker checkpoint prefix by the effective compactor request capacity |
| [V566-010](v566-010-operation-sources.yml) | planner-worker | feature | P1 | Cite exact Worker tool observations from evidence, finding and fact |
| [V566-011](v566-011-operation-artifacts.yml) | planner-worker | feature | P1 | Keep an immutable record of selected Worker observations |
| [V567-023](v567-023-workspace-lifecycle-fixture.yml) | workflows | chore | P2 | Keep workspace lifecycle process coverage after archive preparation moved |
| [V569-001](v569-001-owner-lock-umask-fixture.yml) | sandbox | chore | P3 | Make the unsafe owner-lock fixture independent of process umask |
| [V569-003](v569-003-evidence-fixture-setup.yml) | ui | chore | P2 | Bound queries in the maximum-evidence UI fixture |
| [V569-004](v569-004-ansible-controller-python.yml) | quality | chore | P2 | Pin the Ansible test controller to the repository Python |
| [V571-001](v571-001-readable-audit-report.yml) | audits | feature | P2 | Include findings and checked hypotheses in aggregate Audit reports |

## Pending

### Run execution core (`execution-core`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V425-016](v425-016-run-event-history-bound.yml) | chore | P3 | — | Bound or detect the per-Run event history and delete it in bounded batches |
| [V469-002](v469-002-opencode-audit-runtime.yml) | feature | P1 | V469-001 | Run OpenCode in one retained Audit environment through existing A2A |
| [V564-126](v564-126-update-research-state.yml) | feature | P2 | — | Apply one verified action result with research-update and carry the full research state |
| [V564-130](v564-130-verify-cycle-reserve-across-actions.yml) | chore | P2 | V564-124, V564-126 | Verify the last affordable check across action selection, dispatch and recovery |
| [V564-131](v564-131-assemble-research-result.yml) | feature | P2 | V564-106, V564-126 | Publish a deterministic research result with a bounded index of the exact history |
| [V564-136](v564-136-validate-research-parent.yml) | defect | P1 | — | Reject a disconnected family while the research author can still correct it |
| [V572-013](v572-013-project-fairness.yml) | feature | P2 | V572-010 | Bound queue starvation across Projects under sustained load |
| [V572-014](v572-014-scheduler-ownership.yml) | chore | P2 | V572-010 | Qualify distributed Run admission with shared profile and lane limits |
| [V572-015](v572-015-control-plane-ownership.yml) | chore | P2 | V572-014 | Prove exclusive Runtime and allocation ownership during Control Plane handover |
| [V577-002](v577-002-profile-admission.yml) | feature | P1 | V577-001 | Admit mixed-model Runs atomically and replace the scalar concurrency setting end to end |
| [V577-003](v577-003-profile-admission-recovery.yml) | chore | P1 | V577-002 | Prove place ownership through cancellation, drain, replay and restart |

### Planners and the Worker model boundary (`planner-worker`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V420-003](v420-003-planner-compaction-fault-scale-conformance.yml) | chore | P1 | — | Verify Planner compaction persistence cancellation and scale boundaries |
| [V420-004](v420-004-planner-compaction-diagnostics.yml) | feature | P1 | — | Expose bounded truthful Planner compaction diagnostics |
| [V469-001](v469-001-opencode-audit-prototype.yml) | chore | P1 | — | Prove two ordinary Runs can reuse one OpenCode Audit container |
| [V529-004](v529-004-bounded-review-response-recovery.yml) | feature | P2 | — | Select existing bounded response recovery for compatible review callers |
| [V564-124](v564-124-enforce-cycle-token-admission.yml) | feature | P2 | — | Enforce the remaining cycle allowance before every paid model attempt |
| [V572-016](v572-016-planner-recovery.yml) | chore | P2 | V572-010 | Measure lost Planner work and prove safe restart at a completed subtask |
| [V577-001](v577-001-model-bootstrap.yml) | defect | P1 | — | Separate first-install model selection from immutable policies and identify every inference route |

### Runtime labels, configuration and credentials (`runtime-config`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V564-032](v564-032-reproduce-offline-worker-admission.yml) | chore | P2 | — | Isolate the pre-admission rejection of the 65536-token math profile |

### Run workspaces and project filesystem (`workspaces`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V572-003](v572-003-workspace-source-reuse.yml) | feature | P1 | V572-002 | Reuse validated source trees across isolated local overlay workspaces |

### Code analysis and taint annotations (`code-analysis`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V572-004](v572-004-workspace-symbol-reuse.yml) | feature | P1 | V572-002 | Reuse bounded symbol data for identical workspace snapshots |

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
| [V576-001](v576-001-align-operation-guidance.yml) | chore | P3 | — | Align Server operation guidance with the installed Workflow contracts |
| [V576-002](v576-002-operation-catalog-studio.yml) | feature | P2 | — | Choose an exact Server operation in Studio from one checked catalog |
| [V576-004](v576-004-review-operation-families.yml) | chore | P2 | V576-001, V576-002 | Verify the operation catalog and review specialized research consumers |
| [V576-006](v576-006-share-publication-bindings.yml) | chore | P3 | — | Share publication bindings when an affected Workflow next changes |
| [V576-008](v576-008-structured-document-operations.yml) | feature | P2 | V576-002 | Apply bounded structural edits only where existing document operations fall short |
| [V577-007](v577-007-simplify-workflow-models.yml) | chore | P1 | V577-001 | Omit redundant auxiliary selectors in new Workflow authoring |

### Projects, artifacts and lifecycle controls (`projects-artifacts`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V572-007](v572-007-filesystem-stream-read.yml) | feature | P1 | V572-002 | Read large filesystem Artifacts with bounded Server buffers |
| [V572-008](v572-008-filesystem-stream-write.yml) | feature | P1 | V572-002 | Stage filesystem uploads incrementally before atomic publication |
| [V572-009](v572-009-transfer-byte-budget.yml) | feature | P1 | V572-007, V572-008 | Bound simultaneous Artifact transfers by bytes and operation count |
| [V572-011](v572-011-object-storage.yml) | feature | P2 | V572-010 | Store and restore large Artifacts in an optional S3-compatible backend |
| [V572-012](v572-012-direct-artifact-reads.yml) | feature | P2 | V572-011 | Fetch authorized workspace archives directly from object storage |
| [V576-005](v576-005-verify-artifacts-and-documents.yml) | feature | P2 | V576-002 | Check selected artifact contents and structured documents before sharing results |
| [V576-007](v576-007-material-selection-operations.yml) | feature | P2 | V576-002 | Select and compare exact materials for a named downstream Workflow |
| [V577-004](v577-004-project-model-choice.yml) | feature | P1 | V577-002 | Choose one Project model and pin it consistently in new Runs and check drafts |
| [V577-005](v577-005-checked-model-preview.yml) | feature | P1 | V577-004 | Preview effective Project models and reject stale Run and Audit submissions |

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
| [V564-011](v564-011-replay-frozen-decision-transcript.yml) | feature | P2 | — | Verify an immutable offline transcript across continuation decisions |
| [V572-005](v572-005-audit-settings-order.yml) | chore | P1 | V572-002 | Allow independent Audit reservations to overlap while ordering settings changes |
| [V572-006](v572-006-audit-claim-refill.yml) | feature | P1 | V572-002 | Keep short Audits progressing while a slow claim drains |

### Evaluations (`evals`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V411-021](v411-021-pentest-frozen-live-quality-evaluation.yml) | chore | P2 | V411-020 | Evaluate HTTP investigation quality with frozen repeated comparisons |
| [V515-001](v515-001-mechanical-flow-id-eval.yml) | chore | P2 | — | Evaluate deterministic flow IDs without model participation |
| [V524-003](v524-003-full-context-control-study.yml) | chore | P2 | V522-002 | Compare context reduction against ordinary full context within each Planner scheme |
| [V529-006](v529-006-review-followups-demo-proof.yml) | chore | P2 | — | Verify the combined source-review improvements on the existing demo |
| [V539-002](v539-002-large-cross-file-graph-evaluation.yml) | chore | P2 | — | Evaluate graph navigation and fresh annotations on large cross-file source tasks |
| [V564-012](v564-012-distinguish-similar-source-choices.yml) | feature | P2 | — | Measure confusion between similar table sources before spending a retry |
| [V564-013](v564-013-bind-table-facts-to-metric.yml) | feature | P2 | — | Test row and metric references before accepting a numerical claim |
| [V564-015](v564-015-compare-prompt-admission-bounds.yml) | feature | P2 | — | Measure how prompt reservation affects the last question in repeated document reading |
| [V564-017](v564-017-test-recovery-after-note-cutoff.yml) | feature | P2 | — | Measure paid recovery after a failed model note on a repeated document series |
| [V564-023](v564-023-check-context-coverage-before-reading.yml) | feature | P2 | — | Test a coverage check before shortening multi-period or aggregate questions |
| [V564-031](v564-031-test-recovery-reserve-after-publication.yml) | feature | P1 | — | Measure when terminal summarization displaces document recovery |
| [V564-033](v564-033-check-math-publication-order.yml) | feature | P2 | — | Measure protocol drift before accepting a verified math report |
| [V564-057](v564-057-compare-confirmed-contradiction-checks.yml) | chore | P2 | — | Test pre-answer validation and recovery when all proposed rules fail |
| [V564-058](v564-058-bound-recovery-on-rule-tasks.yml) | chore | P2 | — | Bound the cost of recovery after model output exhaustion on rule tasks |
| [V564-060](v564-060-verify-worker-completion-path.yml) | chore | P1 | — | Verify which Worker completion path runs before comparing rule generation |
| [V564-061](v564-061-test-local-alternatives-to-advice.yml) | chore | P2 | — | Test whether changing one uncertain condition protects against partial advice errors |
| [V564-063](v564-063-recheck-disputed-question.yml) | chore | P2 | — | Recheck a disputed question without recomputing every sibling prediction |
| [V564-074](v564-074-qualify-when-to-reopen-generation.yml) | chore | P2 | — | Confirm when to reopen generation after switching to verification |
| [V564-102](v564-102-compare-stopping-evidence.yml) | feature | P2 | — | Separate evidence sufficiency from exhaustion of available questions |
| [V564-103](v564-103-recover-missing-hypotheses.yml) | feature | P2 | — | Recover missing hypotheses while protecting a previously correct leader |
| [V564-104](v564-104-reconcile-observation-origins.yml) | feature | P2 | — | Reconcile rereads and common origins before updating research beliefs |
| [V564-105](v564-105-compare-research-actions.yml) | feature | P2 | V564-102, V564-103, V564-104 | Compare the next measurement with a reread and a reserved pool expansion |
| [V564-106](v564-106-apply-research-decision.yml) | feature | P2 | V564-102, V564-103, V564-104, V564-105, V564-126 | Qualify evidence acceptance in the assembled research Workflow |
| [V564-107](v564-107-qualify-research-cycle.yml) | feature | P2 | V564-106 | Compare long research strategies and a compact loop under equal per-Run token caps |
| [V564-109](v564-109-compare-parallel-proposals.yml) | chore | P2 | — | Measure the separate effects of splitting generation, changing roles and overlapping Workers |
| [V564-127](v564-127-compare-calibrated-action-strategies.yml) | feature | P2 | V564-105, V564-126 | Qualify UCB and expected information per token as optional research-next strategies |
| [V564-132](v564-132-verify-research-history.yml) | feature | P2 | V564-131 | Independently verify retained research decisions and evidence history |
| [V564-137](v564-137-check-translation-fidelity.yml) | chore | P2 | — | Measure lost and invented predictions separately from final answer quality |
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

### Operations, authentication, CLI and deployment (`operations`)

| Task | Kind | Priority | Waiting for | Title |
| --- | --- | --- | --- | --- |
| [V473-003](v473-003-model-recovery-diagnostics.yml) | feature | P1 | — | Explain model recovery costs and verify zero and partial fact extraction |
| [V572-002](v572-002-capacity-baseline.yml) | chore | P0 | V572-001 | Measure throughput and queueing at 10, 50, 100 and 200 offered Runs |
| [V572-010](v572-010-single-server-capacity-gate.yml) | chore | P1 | V572-003, V572-004, V572-005, V572-006, V572-009 | Publish the measured capacity envelope for one active Server |
| [V572-017](v572-017-scale-out-gate.yml) | chore | P2 | V572-010, V572-012, V572-013, V572-015, V572-016 | Verify selected scale-out paths and document safe rollback |
| [V576-003](v576-003-operation-usage.yml) | feature | P2 | V576-002 | Show observed Server operation calls and elapsed time by exact ref |
| [V577-006](v577-006-model-occupancy.yml) | feature | P1 | V577-002 | Show observed model occupancy, capacity waits and drain in Operations |
| [V577-008](v577-008-model-settings-transfer.yml) | feature | P1 | V577-002, V577-004 | Validate explicit profile allocation during installation and catalog changes |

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
| [V567-021](v567-021-architecture-consolidation-acceptance.yml) | chore | P2 | — | Verify the consolidated execution paths and document remaining product decisions |
| [V572-001](v572-001-capacity-harness.yml) | chore | P0 | — | Exercise queued Runs through real Scheduler and Runtime processes |
| [V577-009](v577-009-model-settings-gate.yml) | chore | P1 | V577-001, V577-002, V577-003, V577-004, V577-005, V577-006, V577-007, V577-008 | Verify shared model capacity and Project choices across production processes |

## Partial (non-blocking)

Accepted partial delivery; remaining gaps are recorded in each task.

| Task | Epic | Kind | Priority | Title |
| --- | --- | --- | --- | --- |
| [V411-015](v411-015-http-pentest-workflow-presets.yml) | workflows | feature | P1 | Demonstrate an ordinary HTTP Workflow on the lean Audit path |
| [V487-021](v487-021-fix-concurrent-worker-handoff.yml) | execution-core | defect | P1 | Prevent loss of Worker invocations during concurrent allocation startup |
| [V513-011](v513-011-bound-material-set-process-concurrency.yml) | quality | chore | P1 | Run independent material-set process fixtures within the existing shard deadline |
| [V566-025](v566-025-podman-workspace-volumes.yml) | sandbox | feature | P1 | Enforce opt-in limits on Python Podman workspace volumes |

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
| Run execution core (`execution-core`) | 13 | 67 | 98 | 69 | 138 |
| Planners and the Worker model boundary (`planner-worker`) | 14 | 64 | 83 | 67 | 136 |
| Runtime labels, configuration and credentials (`runtime-config`) | 10 | 26 | 16 | 6 | 48 |
| Shared Memory tools (`memory`) | 0 | 8 | 10 | 3 | 16 |
| Agent Skills (`agent-skills`) | 0 | 23 | 7 | 2 | 8 |
| Run workspaces and project filesystem (`workspaces`) | 2 | 18 | 32 | 8 | 33 |
| Code analysis and taint annotations (`code-analysis`) | 2 | 15 | 19 | 3 | 25 |
| HTTP and Caido tools (`http-tools`) | 3 | 28 | 41 | 19 | 43 |
| Scanner tool Workers and scan planning (`scan-tools`) | 2 | 22 | 16 | 13 | 37 |
| Findings tools and collections (`findings`) | 0 | 32 | 26 | 19 | 48 |
| Workflow catalog and document workflows (`workflows`) | 14 | 61 | 42 | 32 | 62 |
| Projects, artifacts and lifecycle controls (`projects-artifacts`) | 9 | 54 | 51 | 28 | 92 |
| Audits (`audits`) | 14 | 94 | 117 | 50 | 207 |
| Evaluations (`evals`) | 35 | 61 | 74 | 109 | 97 |
| Podman sandbox (`sandbox`) | 5 | 16 | 2 | 6 | 7 |
| Web UI (`ui`) | 2 | 83 | 102 | 56 | 110 |
| Operations, authentication, CLI and deployment (`operations`) | 9 | 27 | 72 | 24 | 53 |
| Public API and wire contracts (`api-contracts`) | 1 | 3 | 44 | 31 | 22 |
| PostgreSQL persistence and schema (`persistence`) | 4 | 0 | 31 | 57 | 24 |
| Quality, CI and process (`quality`) | 16 | 2 | 41 | 185 | 35 |
