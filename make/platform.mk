# Platform families: Runtime configuration and labels, project
# workspaces, lifecycle controls, scheduling and performance.

.PHONY: test-toolset-runtime-configuration-release
# This opt-in matrix owns its databases, pinned LiteLLM and local scripted model.
# It is intentionally separate from full component/release verification.
test-toolset-runtime-configuration-release: runtime-venv ui-install ui-browser-install
	uv run --project runtime --frozen python3 scripts/test-toolset-runtime-configuration.py

.PHONY: test-runtime-principals test-runtime-label-placement \
	test-runtime-configuration-matrix test-runtime-configuration-hardening \
	test-runtime-configuration-e2e test-run-metadata-labels-matrix \
	test-run-metadata-labels-hardening test-run-metadata-labels-e2e \
	test-runtime-labels-e2e test-runtime-placement-e2e test-project-workspaces-matrix \
	test-local-direct-workspace test-project-workspaces-hardening \
	test-project-workspaces-e2e test-project-workspaces-release \
	test-lifecycle-controls-matrix test-lifecycle-controls-hardening \
	test-lifecycle-controls-e2e test-lifecycle-controls-browser \
	test-lifecycle-controls-release test-scheduler-concurrency-matrix \
	test-scheduler-concurrency-hardening test-scheduler-concurrency-process \
	test-scheduler-concurrency-browser test-scheduler-concurrency-e2e test-capacity-smoke \
	test-performance-matrix test-performance-go test-performance-runtime \
	test-performance-postgres test-performance-browser \
	test-performance-metrics benchmark-performance test-git-artifacts \
	test-artifact-filesystem test-artifact-blob-backends

test-runtime-principals: require-database
	$(call run-family-test,go test -count=1 ./internal/agentprincipal ./internal/runtimeconfig ./internal/persistence/postgres)

test-runtime-label-placement: require-database
	$(call run-family-test,go test -count=1 ./internal/agentprincipal ./internal/controlplane ./internal/credentials ./internal/runstore ./internal/runtimeconfig)

test-runtime-configuration-matrix: test-hardening-matrices

test-runtime-configuration-hardening: require-database test-runtime-configuration-matrix
	$(call run-family-test,go test -race -count=1 ./internal/agentprincipal/... ./internal/controlplane/... ./internal/credentials/... ./internal/httpapi/... ./internal/mtls/... ./internal/runstore/... ./internal/runtimeconfig/... ./internal/scheduler/... ./internal/telemetry/... ./tests/integration/lease)
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_adapter_host.py tests/test_http_proxy_adapter.py tests/test_lease_watchdog.py tests/test_otlp_adapter.py)

test-runtime-configuration-e2e: require-database test-runtime-configuration-hardening test-runtime-labels-e2e test-ui-stack

test-run-metadata-labels-matrix: test-hardening-matrices

test-run-metadata-labels-hardening: require-database test-run-metadata-labels-matrix
	$(call run-family-test,go test -race -count=1 ./internal/contracts/... ./internal/controlplane/... ./internal/httpapi/public ./internal/persistence/postgres ./internal/runstore ./internal/scheduler/... ./internal/telemetry/...)
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_contracts.py tests/test_app.py tests/test_allocation.py tests/test_adapter_host.py tests/test_otlp_adapter.py)
	$(call run-family-test,cd ui && corepack pnpm test --run src/api/run-metadata-labels.test.ts src/api/workflows.test.ts src/run-drafts/idempotency.test.ts src/routes/workflows/workflows.test.tsx src/routes/runs/runs.test.tsx)

test-run-metadata-labels-e2e: require-database test-run-metadata-labels-hardening runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=5m ./tests/e2e -run '^TestRunMetadataLabelsAcrossProcesses$$')

test-runtime-labels-e2e: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=7m ./tests/e2e -run '^Test(LabelDrivenRuntimeConfigurationAcrossProcesses|RuntimeAdapterSelectionAllowsAdditionalCapabilities)$$')

# The process test uses model-free Workers; the real-store companion covers
# Audit preparation, checks, later rounds and trusted inheritance boundaries.
test-runtime-placement-e2e: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e ./tests/e2e -list '^TestRuntimePlacementAcrossProductionProcesses$$' | grep -Fx 'TestRuntimePlacementAcrossProductionProcesses')
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=7m ./tests/e2e -run '^TestRuntimePlacement(AcrossProductionProcesses|ScannerFixture)$$')
	$(call run-family-test,go test -tags=integration -count=1 ./internal/auditservice ./internal/auditcontroller ./internal/runservice ./internal/controlplane ./internal/runstore ./internal/httpapi/public)

test-project-workspaces-matrix: test-hardening-matrices

test-local-direct-workspace:
	$(call run-family-test,go test -count=1 ./tests/e2e -run ProjectWorkspace)
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_projectfs_local_io.py tests/test_projectfs_operation_guard.py tests/test_projectfs_local_direct.py tests/test_local_direct_tool_consumers.py tests/test_local_direct_faults.py tests/test_projectfs_security.py tests/test_projectfs_concurrency.py tests/test_projectfs_storage.py tests/test_projectfs_zip.py tests/test_workspace_provider.py tests/test_workspace_state.py tests/test_projectfs_overlay.py tests/test_projectfs_edit_parity.py tests/test_projectfs_legacy_parity.py tests/test_workspace_auto_export.py tests/test_workspace_process_e2e.py tests/test_allocation.py tests/test_lease_watchdog.py tests/test_filesystem_toolset.py tests/test_edit_files_toolset.py tests/test_filesystem_observations.py tests/test_code_analysis_shallow.py tests/test_code_analysis_graph.py tests/test_taint_annotations.py tests/test_openapi_toolset.py)

test-project-workspaces-hardening: test-project-workspaces-matrix require-database
	$(call run-family-test,go test -race -count=1 ./internal/projectstore/... ./internal/artifacts/... ./internal/runstore/... ./internal/scheduler/... ./internal/httpapi/public)
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_http_toolset.py -k project_authorization_is_exact_origin_hidden_and_erased)
	$(call run-family-test,cd ui && corepack pnpm test --run src/api/projects.test.ts src/api/project-artifacts.test.ts src/api/queue.test.ts src/routes/projects/projects.test.tsx src/routes/projects/recommendations.test.ts src/routes/queue.test.tsx)

test-project-workspaces-e2e: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=6m ./tests/e2e -run '^TestProjectWorkspaceLifecycleAcrossProductionProcesses$$')
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_workspace_process_e2e.py)

test-project-workspaces-release: test-project-workspaces-hardening test-project-workspaces-e2e test-ui-stack

test-lifecycle-controls-matrix: test-hardening-matrices

test-lifecycle-controls-hardening: test-lifecycle-controls-matrix require-database
	$(call run-family-test,CONTRACTOR_TEST_DATABASE_URL="$$CONTRACTOR_TEST_DATABASE_URL" go test -race -count=1 ./internal/runstore ./internal/scheduler ./internal/artifacts/... ./internal/projectlifecycle ./internal/httpapi/public -run '^(TestPostgresOwnerQueueControlSerializesWithStageAdmission|TestPostgresQueuePauseAllowsTerminalResultCommit|TestSchedulerOwnerQueuePauseDefersInitialAdmissionUntilResume|TestSchedulerOwnerQueuePauseDrainsCurrentStageWithoutAdmittingNext|TestSchedulerOwnerQueuePauseDoesNotBlockCancellation|TestPostgresIntegrationDeletesReleasedTerminalRunWithoutSharedArtifacts|TestPostgresIntegrationRunDeletionParticipatesInCallerTransaction|TestProjectDeletionCancelsDrainsPurgesAndRetainsSharedResources|TestProjectDeleteIsCASDurableIdempotentAndFencesMutations|TestDeleteRunRequiresOwnedReleasedTerminalRun|TestUserArtifactNamespaceExclusionPrecedesPagination)$$')
	$(call run-family-test,cd ui && corepack pnpm test --run src/api/projects.test.ts src/api/project-artifacts.test.ts src/api/queue.test.ts src/routes/projects/projects.test.tsx src/routes/queue.test.tsx src/routes/runs/runs.test.tsx)

test-lifecycle-controls-e2e: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=8m ./tests/e2e -run '^(TestLocalGoToPythonArtifactCopy|TestProjectWorkspaceLifecycleAcrossProductionProcesses)$$')

# test-ui-stack serves the built Node UI independently from the Go API and
# includes ui/e2e/lifecycle-controls.spec.ts in the production browser suite.
test-lifecycle-controls-browser: test-ui-stack

test-lifecycle-controls-release: test-lifecycle-controls-hardening test-lifecycle-controls-e2e test-lifecycle-controls-browser

test-scheduler-concurrency-matrix: test-hardening-matrices

test-scheduler-concurrency-hardening: test-scheduler-concurrency-matrix require-database
	$(call run-family-test,CONTRACTOR_TEST_DATABASE_URL="$$CONTRACTOR_TEST_DATABASE_URL" go test -tags=integration -race -count=1 ./internal/persistence/postgres ./internal/settingsstore ./internal/runstore ./internal/scheduler ./internal/projectlifecycle -run '^(TestPostgresSchemaSeedsOneProtectedSchedulerSetting|TestPostgresSchedulerSettingsSeedCASRestartAndFailClosed|TestPostgresSchedulerSupervisorBoundsRealRunClaims|TestPostgresSchedulerSupervisorResizesAndDrainsDurableLanes|TestPostgresClaimRunnableRunRotatesAfterDeferredRelease|TestPostgresQueuePauseAllowsTerminalResultCommit|TestPostgresCancelAndSuccessRaceSerializesOnRunRow|TestProjectDeletionCancelsDrainsPurgesAndRetainsSharedResources|TestSchedulerLeaseLossInterruptsPlannerAndStartsBoundedAbort|TestTerminalReleaseFailureDoesNotBlockClaimPath|TestSchedulerSupervisorFailsClosedAndShutdownReleasesClaim)$$')

CONTRACTOR_CAPACITY_REPORT_DIR ?= $(RELEASE_REPORTS)/capacity-smoke

test-capacity-smoke: require-database runtime-venv
	CONTRACTOR_CAPACITY_REPORT_DIR="$(CONTRACTOR_CAPACITY_REPORT_DIR)" python3 scripts/release_test_reports.py run --report "$(RELEASE_REPORTS)/go-capacity-smoke.jsonl" --timeout-seconds 660 -- go test -json -tags=e2e -count=1 -timeout=10m ./tests/e2e -run '^TestCapacitySmokeProcess$$'
	python3 scripts/release_test_reports.py verify-capacity-smoke --report "$(RELEASE_REPORTS)/go-capacity-smoke.jsonl"

test-scheduler-concurrency-process: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=8m ./tests/e2e -run '^(TestSchedulerConcurrencyAcrossProductionProcesses|TestModelCapacityMixedStages)$$')

# The browser process builds and serves the Node UI independently from the Go API.
test-scheduler-concurrency-browser: test-ui-stack

test-scheduler-concurrency-e2e: test-scheduler-concurrency-hardening test-scheduler-concurrency-process test-scheduler-concurrency-browser

test-performance-matrix:
	$(call run-family-test,go test -count=1 ./tests/e2e -run '^(TestPerformanceMetricsMatrixIsComplete|TestPerformanceReleaseEvidenceIsComplete)$$')

test-performance-go: test-performance-matrix
	$(call run-family-test,go test -race -count=1 ./internal/performance ./internal/profiling ./internal/app ./internal/controlplane ./internal/httpapi/public ./tools/performancebench -run '^(Test.*Performance.*|Test.*Profiling.*|TestHTTP.*|TestDiagnostics.*|TestDatabaseRates.*|TestDiagnostic.*|TestMinuteValidation.*|TestObserveOwnsFrames|TestRecordBoundsAndHTTPDimensions|TestSampleRejectsUnsafeOrUnboundedRecords|TestHandler.*|TestTimedAndSnapshotCapacityDoesNotQueue|TestCPUAndTraceOutputIsReadableByGoTools|TestListenRejectsUnsafeAddressesAndOccupiedPort|TestServerServesLoopbackAndStopsWithItsContext|TestServerShutdownCancelsAnActiveCapture|TestNewWithListenerRejectsNonLoopbackSocket|TestRuntimeResourcesAreIsolatedFromLifecycleTruth|TestBenchmarkOptionsAndSummaryAreBounded|TestCollectionMeasurementReportsFixedStateAndLogicalIO)$$')

test-performance-runtime: runtime-venv
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_resource_metrics.py tests/test_performance_contracts.py tests/test_allocation.py -k 'resource or performance')
	$(call run-family-test,go test -tags=integration -count=1 ./internal/controlplane -run '^TestCrossLanguageMTLSAllocationLifecycle$$')

test-performance-postgres: require-database
	$(call run-family-test,CONTRACTOR_TEST_DATABASE_URL="$$CONTRACTOR_TEST_DATABASE_URL" go test -race -count=1 ./internal/performance ./internal/telemetry ./internal/controlplane -run '^(TestPostgresDiagnosticsIsolationVisibilityAndOptionalPrivileges|TestPostgresDiagnosticBudgetsAndRecovery|TestPostgresDisabledStatisticsAndIndependentSizeFailure|TestPostgresHistoryIdempotencyTTLBoundsAndPlans|TestAllocationResourceHistoryUsesTerminalIdentityAndPinnedPolicy|TestPlacementPerformanceCollectionPolicyDoesNotFilterCandidates)$$')

# The production browser process proves the current metrics page and the same
# terminal Runtime observation in Run detail and durable post-release history.
test-performance-browser: test-ui-stack

test-performance-metrics: test-performance-go test-performance-runtime test-performance-postgres test-performance-browser

benchmark-performance:
	$(call run-family-test,go test -run '^$$' -bench '^(BenchmarkHTTPInstrumentation|BenchmarkPerformanceCollect|BenchmarkPerformanceMinute)$$' -benchmem -count=5 ./internal/performance)
	go run ./tools/performancebench -repetitions=5 -http-requests=50000 -collection-cycles=240 -profile-seconds=1

.PHONY: test-git-read-only require-git-container-linux
GIT_PROBE_BINARY := $(CURDIR)/.local/git-read-only/probe

# Platform selection and probe compilation belong to this pipeline. The Go
# container fixture is Linux-only and consumes this binary without rebuilding it.
require-git-container-linux:
	@test "$$(uname -s)" = Linux || (echo "Git container checks require Linux; run this target on Linux or inside a Linux VM/container" >&2; exit 1)

test-git-read-only: require-git-container-linux
	@command -v git >/dev/null || (echo "native git is required for fixtures" >&2; exit 1)
	@command -v podman >/dev/null || (echo "local Linux podman is required" >&2; exit 1)
	mkdir -p "$(dir $(GIT_PROBE_BINARY))"
	CGO_ENABLED=0 GOOS=linux GOARCH="$$(go env GOHOSTARCH)" go test -tags=integration -c -o "$(GIT_PROBE_BINARY)" ./internal/gitimport
	CONTRACTOR_TEST_GIT_PROBE_BINARY="$(GIT_PROBE_BINARY)" go test -tags=integration -count=1 -v -timeout=3m ./internal/gitimport

test-git-artifacts: require-git-container-linux require-database runtime-venv test-git-read-only
	@command -v git >/dev/null || (echo "native git is required for fixtures" >&2; exit 1)
	@command -v podman >/dev/null || (echo "podman is required" >&2; exit 1)
	$(call run-family-test,go test -race -tags=integration -count=1 ./internal/credentials ./internal/gitimport ./internal/artifacts/... ./internal/httpapi/public ./internal/app ./internal/persistence/postgres)
	$(call run-family-test,cd runtime && uv run pytest -q tests/test_source_analysis_toolset.py tests/test_workspace_auto_export.py tests/test_projectfs_overlay.py)
	$(MAKE) ui-typecheck ui-lint ui-test verify-public-api
	node ui/server/git-artifacts-gate.mjs
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=12m ./tests/e2e -run '^TestGitArtifactsProductionContainers$$' -v)

# The packages whose tests take their Artifact blob backend from
# CONTRACTOR_TEST_ARTIFACT_BACKEND; the release-graph guard keeps the list
# complete. Their tests use the PostgreSQL backend unless it says filesystem.
ARTIFACT_BACKEND_PACKAGES := ./internal/artifacts/postgres ./internal/findingintake

# Every one of those tests on the filesystem backend, without Podman; a
# release-verify-integration pass. Tests that always use filesystem
# storage, such as the Run, Project and Audit purge tests, run in every pass.
test-artifact-filesystem: require-database
	CONTRACTOR_TEST_ARTIFACT_BACKEND=filesystem go test -tags=integration -count=1 -timeout=15m $(ARTIFACT_BACKEND_PACKAGES)

test-artifact-blob-backends: require-database
	@command -v podman >/dev/null || (echo "podman is required" >&2; exit 1)
	$(call run-family-test,go test -race -tags=integration -count=1 ./internal/artifacts/... ./internal/app ./internal/persistence/postgres ./internal/httpapi/public ./internal/httpapi/privateartifacts ./internal/auditstore/internal/pgstore ./internal/findingintake ./internal/projectlifecycle)
	$(call run-family-test,CONTRACTOR_TEST_ARTIFACT_BACKEND=filesystem go test -race -tags=integration -count=1 $(ARTIFACT_BACKEND_PACKAGES))
	$(call run-family-test,cd runtime && uv run pytest -q tests/test_artifacts.py tests/test_workspace_auto_export.py tests/test_projectfs_overlay.py)
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=8m ./tests/e2e -run '^TestArtifactBlobBackendsContainers$$' -v)
