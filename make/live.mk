# Suites that need something outside this repository: a live LLM
# Gateway, or the production Node UI served next to the Go API.

.PHONY: test-project-workflows-live test-live-routing \
	test-ui-stack test-ui-stack-operations test-web-scan-ui-stack

test-project-workflows-live: require-database runtime-venv
	@test -n "$$CONTRACTOR_WORKFLOWS_LIVE_GATEWAY_URL" || (echo "CONTRACTOR_WORKFLOWS_LIVE_GATEWAY_URL is required" >&2; exit 1)
	@test -n "$$CONTRACTOR_WORKFLOWS_LIVE_MODEL" || (echo "CONTRACTOR_WORKFLOWS_LIVE_MODEL is required" >&2; exit 1)
	go test -count=1 -timeout=65m ./tests/eval/project_workflows -run '^TestLiveProjectWorkflows$$'

test-live-routing: runtime-venv
	@test -n "$$CONTRACTOR_LIVE_LLM_GATEWAY_TOKEN" || (echo "CONTRACTOR_LIVE_LLM_GATEWAY_TOKEN is required" >&2; exit 1)
	@test -n "$$CONTRACTOR_LIVE_LLM_GATEWAY_URL" || (echo "CONTRACTOR_LIVE_LLM_GATEWAY_URL is required" >&2; exit 1)
	@test -n "$$CONTRACTOR_LIVE_LLM_MODEL" || (echo "CONTRACTOR_LIVE_LLM_MODEL is required" >&2; exit 1)
	cd runtime && uv run pytest -q tests/test_live_gateway.py -k live_router_uses_runtime_loop_and_named_workers

UI_STACK_TEST_FLAGS := go test -json -tags=e2e -count=1 -timeout=26m
# Container-backed MCP has its own opt-in target. Select every ordinary stack
# root through the same declared union as the canonical browser shards.
UI_STACK_TEST = $(UI_STACK_TEST_FLAGS) ./tests/ui-stack -run '^($(RELEASE_UI_STACK_TESTS_A)|TestManagedEvalsExternalStack)$$'

test-ui-stack: ui-install ui-browser-install require-database runtime-venv
	$(call run-family-test,$(UI_STACK_TEST))

# Focused PR check for the operations browser journey. The full release gate
# continues to run every browser stack test through its two shards.
test-ui-stack-operations: ui-install ui-browser-install require-database runtime-venv
	$(UI_STACK_TEST_FLAGS) ./tests/ui-stack -run '^TestBrowserOperationsStack$$'

# Focused project Web scan Audit form; same real Server/Runtime/browser harness.
test-web-scan-ui-stack: ui-install ui-browser-install require-database runtime-venv
	$(UI_STACK_TEST_FLAGS) ./tests/ui-stack -run '^TestBrowserScanWidgetsStack$$'

# Common Audit research journey through the production browser and real API.
.PHONY: test-audit-research-ui
test-audit-research-ui: ui-install ui-browser-install require-database runtime-venv
	python3 scripts/release_test_reports.py run --report "$(RELEASE_REPORTS)/audit-research-ui.jsonl" --timeout-seconds 720 -- go test -json -tags=e2e -count=1 -timeout=10m ./tests/e2e -run '^TestAuditResearchUIAcrossProductionProcesses$$'

# Explicit external Eval consumer. Setup/publishing is a separate operator step.
.PHONY: eval-context-compaction-live
eval-context-compaction-live:
	@test -n "$$CONTRACTOR_CONTEXT_EVAL_MANIFEST" || (echo "CONTRACTOR_CONTEXT_EVAL_MANIFEST is required" >&2; exit 1)
	@test -n "$$CONTRACTOR_CONTEXT_EVAL_OBSERVER" || (echo "CONTRACTOR_CONTEXT_EVAL_OBSERVER is required" >&2; exit 1)
	@test -n "$$CONTRACTOR_CONTEXT_EVAL_API" || (echo "CONTRACTOR_CONTEXT_EVAL_API is required" >&2; exit 1)
	@test -n "$$CONTRACTOR_CONTEXT_EVAL_OUTPUT" || (echo "CONTRACTOR_CONTEXT_EVAL_OUTPUT is required" >&2; exit 1)
	cd runtime && uv run --locked --no-sync python ../tests/eval/context_compaction/harness.py --manifest "$$CONTRACTOR_CONTEXT_EVAL_MANIFEST" --observer "$$CONTRACTOR_CONTEXT_EVAL_OBSERVER" --api "$$CONTRACTOR_CONTEXT_EVAL_API" --output "$$CONTRACTOR_CONTEXT_EVAL_OUTPUT"
