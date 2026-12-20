# Per-toolset and per-Worker families. Each follows the same four
# phases: matrix, runtime, hardening, then e2e across real processes.

.PHONY: test-code-analysis-matrix test-code-analysis-runtime \
	test-code-analysis-hardening test-code-analysis-e2e \
	test-taint-annotations-matrix test-taint-annotations-runtime \
	test-taint-annotations-hardening test-taint-annotations-e2e \
	test-worker-observations-matrix test-worker-observations-runtime \
	test-worker-observations-hardening test-worker-observations-e2e \
	test-worker-summarizer-matrix test-worker-summarizer-runtime \
	test-worker-summarizer-hardening test-worker-summarizer-e2e \
	test-worker-session-modes-runtime test-worker-session-modes-hardening \
	test-worker-session-modes-e2e test-memory-contracts \
	test-agent-skill-contract test-agent-skills-matrix \
	test-agent-skills-runtime-hardening test-agent-skills-races \
	test-agent-skills-mvp test-agent-skills-hardening \
	test-agent-skills-packaging test-shared-memory-matrix \
	test-shared-memory-faults test-shared-memory-hardening \
	test-http-caido-matrix test-http-caido-runtime test-http-cookie-store \
	test-http-caido-architecture test-http-caido-hardening \
	test-shared-memory-e2e test-production-memory-e2e test-http-caido-e2e \
	test-scan-e2e test-nuclei-web-e2e test-nuclei-web-installed

# These opt-in process tests dispatch real host scanners, so they need the
# binaries in addition to the release gate's usual database and Runtime.
test-scan-e2e: require-database runtime-venv ui-install
	@for tool in nuclei naabu sqlmap ffuf katana; do command -v "$$tool" >/dev/null || { echo "real scanner $$tool is required on PATH" >&2; exit 1; }; done
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=15m ./tests/e2e -run '^(TestKatanaDiscoveryAcrossProductionProcesses|TestScanToolsAcrossProductionProcesses|TestScannerFindingsAcrossProductionProcesses)$$')

test-code-analysis-matrix: test-hardening-matrices

test-code-analysis-runtime:
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_code_analysis_shallow.py tests/test_code_analysis_graph.py tests/test_code_analysis_traversal.py tests/test_trailmark_child.py tests/test_code_analysis_child_lifecycle.py tests/test_trailmark_probe.py tests/test_capabilities.py)

test-code-analysis-hardening: test-code-analysis-matrix
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_code_analysis_concurrency.py tests/test_code_analysis_faults.py tests/test_code_analysis_redaction.py tests/test_allocation.py tests/test_abort.py tests/test_lease_watchdog.py tests/test_code_analysis_child_lifecycle.py)

test-code-analysis-e2e: test-code-analysis-hardening require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=6m ./tests/e2e -run '^TestCodeAnalysisAcrossHeterogeneousRuntimeProcesses$$')

test-taint-annotations-matrix: test-hardening-matrices

test-taint-annotations-runtime:
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_taint_annotations.py tests/test_taint_annotations_regressions.py tests/test_capabilities.py)

test-taint-annotations-hardening: test-taint-annotations-matrix test-taint-annotations-runtime
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_taint_annotations_hardening.py tests/test_allocation.py tests/test_abort.py tests/test_lease_watchdog.py)

test-taint-annotations-e2e: test-taint-annotations-hardening require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=6m ./tests/e2e -run '^TestTaintAnnotationsAcrossRealRuntimeProcess$$')

test-worker-observations-matrix: test-hardening-matrices

test-worker-observations-runtime:
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_adk_runtime.py tests/test_a2a_server.py tests/test_instrumentation.py tests/test_worker_state.py tests/test_metrics.py tests/test_agent_state_endpoint.py tests/test_observations.py tests/test_filesystem_observations.py tests/test_allocation.py)

test-worker-observations-hardening: test-worker-observations-matrix test-worker-observations-runtime
	$(call run-family-test,go test -race -count=1 ./internal/config/... ./internal/contracts/... ./internal/controlplane/... ./internal/planner/...)

test-worker-observations-e2e: test-worker-observations-hardening require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=8m ./tests/e2e -run '^TestRoutingAndEscalationProductionBoundaries$$')

test-worker-summarizer-matrix: test-hardening-matrices

test-worker-summarizer-runtime:
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_adk_runtime.py tests/test_worker_summarizer.py tests/test_token_usage.py tests/test_instrumentation.py tests/test_worker_state.py tests/test_metrics.py)

test-worker-summarizer-hardening: test-worker-summarizer-matrix test-worker-summarizer-runtime
	$(call run-family-test,go test -race -count=1 ./internal/config/... ./internal/contracts/... ./internal/controlplane/... ./internal/telemetry/...)

test-worker-summarizer-e2e: test-worker-summarizer-hardening require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=8m ./tests/e2e -run '^TestWorkerSummarizerProductionBoundaries$$')

test-worker-session-modes-runtime:
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_session_lifecycle.py tests/test_contracts.py tests/test_a2a_server.py tests/test_adk_runtime.py tests/test_allocation.py)

test-worker-session-modes-hardening: test-wire-cross-language test-worker-session-modes-runtime
	$(call run-family-test,go test -race -count=1 ./internal/config/... ./internal/contracts/... ./internal/controlplane/... ./internal/scheduler/... ./internal/httpapi/public/...)

test-worker-session-modes-e2e: test-worker-session-modes-hardening require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=8m ./tests/e2e -run '^TestWorkerSessionModesAcrossProductionProcesses$$')

test-memory-contracts:
	$(call run-family-test,go test ./internal/memory/...)
	$(call run-family-test,cd runtime && uv run pytest tests/test_memory.py)

test-agent-skill-contract:
	$(call run-family-test,go test -race ./internal/agentskills/... ./cmd/contractor-skill/...)
	$(call run-family-test,cd runtime && uv run pytest tests/test_agent_skill_package.py)

test-agent-skills-matrix: test-hardening-matrices

test-agent-skills-runtime-hardening:
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_agent_skill_package.py tests/test_agent_skill_toolset.py tests/test_agent_skill_lifecycle.py tests/test_run_artifacts_toolset.py)

test-agent-skills-races: require-database
	$(call run-family-test,go test -race -count=1 -timeout=4m ./internal/agentskills/... ./internal/artifacts/... ./internal/app/... ./internal/httpapi/privateartifacts/... ./internal/httpapi/public/... ./internal/runstore/... ./internal/scheduler/...)

test-agent-skills-mvp: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=5m ./tests/e2e -run '^TestAgentSkillsMVPProcesses$$')

test-agent-skills-hardening: test-agent-skills-matrix test-agent-skill-contract test-agent-skills-packaging test-agent-skills-runtime-hardening test-agent-skills-races test-agent-skills-mvp

# Packaging fixtures are independent of the mutable shipped catalog. The
# former migration-only test names were removed when those fixtures moved.
test-agent-skills-packaging:
	$(call run-family-test,go test -count=1 ./internal/agentskills/... -run '^(TestPseudoSkill|TestBundledDiscoveryPackagesEveryPseudoSkill)')
	$(call run-family-test,go test -count=1 ./internal/config/... ./internal/configload/... -run '^(TestLoadValidatesBundledSkills|TestAgentTemplateSkill|TestSharedAgentTemplateSkill|TestWorkflowSkillUnion)')

test-shared-memory-matrix: test-hardening-matrices

test-shared-memory-faults: require-database
	$(call run-family-test,CONTRACTOR_TEST_DATABASE_URL="$$CONTRACTOR_TEST_DATABASE_URL" go test -race -count=1 ./internal/artifacts/policy/... ./internal/config/... ./internal/memory/... ./internal/httpapi/privateartifacts/... ./internal/scheduler/...)
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_memory_toolset.py -k 'response_loss or changed or serialized or unexpected_tool_failure or reconciliation or purpose_reserved')

test-shared-memory-hardening: test-shared-memory-matrix test-memory-contracts test-shared-memory-faults test-shared-memory-e2e test-production-memory-e2e

test-http-caido-matrix: test-hardening-matrices

.PHONY: test-engagement-http-process
test-engagement-http-process: require-database runtime-venv
	$(call run-family-test,python3 scripts/test-engagement-http-process.py)

test-http-caido-runtime:
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_audit_http_credentials.py tests/test_http_caido_security.py tests/test_http_caido_concurrency.py tests/test_http_caido_redaction.py tests/test_http_toolset.py tests/test_http_toolset_lifecycle.py tests/test_http_cookie_session.py tests/test_http_caido_process_e2e.py tests/test_http_proxy_adapter.py tests/test_caido_adapter.py tests/test_caido_graphql_fixtures.py tests/test_caido_read_tools.py tests/test_caido_action_tools.py tests/test_adapter_host.py tests/test_telemetry_redaction.py)

test-http-caido-architecture: verify-architecture

test-http-cookie-store: require-database runtime-venv
	$(call run-family-test,go test -tags=integration -count=1 ./internal/httpapi/privateartifacts)

test-http-caido-hardening: test-http-cookie-store test-http-caido-matrix test-http-caido-runtime test-http-caido-architecture test-http-caido-e2e

test-shared-memory-e2e: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=5m ./tests/e2e -run '^(TestMemoryMVPProcesses|TestRepeatMemoryAcrossProcesses)$$')

test-production-memory-e2e: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=6m ./tests/e2e -run '^TestProductionMemoryTemplatesAcrossProcesses$$')

test-http-caido-e2e: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=6m ./tests/e2e -run '^TestHTTPAndCaidoAcrossHeterogeneousRuntimeProcesses$$')

# Deterministic production-process coverage is part of release-verify. The
# installed-engine smoke remains explicit and independently requires Nuclei.
test-nuclei-web-e2e: require-database runtime-venv
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=6m ./tests/e2e -run '^TestNucleiWebWithDeterministicScannerAcrossProcesses$$')

test-nuclei-web-installed: require-database runtime-venv
	@command -v nuclei >/dev/null || { echo "real nuclei is required on PATH" >&2; exit 1; }
	$(call run-family-test,go test -tags=e2e -count=1 -timeout=6m ./tests/e2e -run '^TestNucleiWebAcrossProductionProcesses$$')

.PHONY: test-project-sitemap-tools-e2e
test-project-sitemap-tools-e2e: require-database runtime-venv
	$(call run-family-test,python3 scripts/test-project-sitemap-tools-e2e.py)

.PHONY: test-nuclei-engagement
test-nuclei-engagement: require-database runtime-venv
	@command -v nuclei >/dev/null || { echo "real nuclei is required on PATH" >&2; exit 1; }
	go test -tags=e2e -count=1 -timeout=6m ./tests/e2e -run '^TestNucleiEngagementAcrossProductionProcesses$$'
	cd runtime && uv run pytest -W error tests/test_http_proxy_bridge.py tests/test_nuclei_engagement.py

.PHONY: test-pentest-scanner-e2e
test-pentest-scanner-e2e: require-database runtime-venv
	python3 scripts/test-pentest-scanner-e2e.py

# Focused compaction proof; consolidated release reuses its canonical reports.
WORKER_COMPACTION_PROCESS_TESTS := $(shell python3 scripts/release_test_reports.py compaction-pattern)
.PHONY: test-worker-compaction-e2e
test-worker-compaction-e2e: require-database runtime-venv test-release-reports
	$(call run-family-test,python3 scripts/release_test_reports.py run --report "$(RELEASE_REPORTS)/worker-compaction-go.jsonl" --timeout-seconds 900 -- go test -json -count=1 ./internal/config ./internal/contracts ./internal/contracts/reporting ./internal/controlplane ./internal/telemetry)
	$(call run-family-test,python3 scripts/release_test_reports.py verify-compaction-go --report "$(RELEASE_REPORTS)/worker-compaction-go.jsonl")
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_worker_compaction.py tests/test_adk_compaction_contracts.py tests/test_audit_compaction.py tests/test_contracts.py tests/test_worker_state.py tests/test_instrumentation.py tests/test_metrics.py --junitxml="$(RELEASE_REPORTS)/worker-compaction-runtime.xml")
	$(call run-family-test,python3 scripts/release_test_reports.py verify-compaction-runtime --report "$(RELEASE_REPORTS)/worker-compaction-runtime.xml")
	$(call run-family-test,python3 scripts/release_test_reports.py run --report "$(RELEASE_REPORTS)/worker-compaction-process.jsonl" --timeout-seconds 900 -- go test -json -tags=e2e -count=1 -timeout=12m ./tests/e2e -run '^($(WORKER_COMPACTION_PROCESS_TESTS))$$')
	$(call run-family-test,python3 scripts/release_test_reports.py verify-compaction-process --report "$(RELEASE_REPORTS)/worker-compaction-process.jsonl")

.PHONY: test-semgrep-e2e
# Requires the reviewed external Semgrep executable; never substitutes a fake.
test-semgrep-e2e: require-database runtime-venv
	@go test -tags=e2e ./tests/e2e -list '^TestSemgrepFindingsAcrossProductionProcesses$$' | awk '$$0 == "TestSemgrepFindingsAcrossProductionProcesses" { found++ } END { exit found != 1 }'
	go test -tags=e2e -count=1 -timeout=5m ./tests/e2e -run '^TestSemgrepFindingsAcrossProductionProcesses$$'

.PHONY: test-pentest-browser-adapter-e2e
test-pentest-browser-adapter-e2e: runtime-venv
	$(call run-family-test,cd runtime && uv run pytest -W error tests/test_browser_tools.py)
