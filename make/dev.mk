# Formatting, linting, code generation and the checks that hold the
# public API and the architecture model to the specifications.

.PHONY: fmt lint ui-gates generate-public-client generate-public-client-check verify-architecture docs-erd verify-erd-schema \
	docs-error-registry verify-public-api verify-public-api-postgres run-local tasks-backlog test-ansible test-hybrid

fmt:
	gofmt -w cmd internal tests tools
	cd runtime && uv run ruff format .

# tools/testonlyexports is its own module (it pins golang.org/x/tools), so the
# root go vet does not reach it; it fails on an exported identifier that only
# tests reference, beyond the entries of its baseline (AGENTS.md 3.7).
lint: runtime-wire-check shared-config-check generate-public-client-check docs-dependencies-check model-config-check ui-gates
	test -z "$$(gofmt -l cmd internal tests tools)"
	go vet ./...
	go run honnef.co/go/tools/cmd/staticcheck@v0.8.1 -checks U1000 -tests -tags=e2e,integration ./...
	go -C tools/testonlyexports vet ./...
	go -C tools/testonlyexports test -count=1 ./...
	go -C tools/testonlyexports run . -tags=integration,e2e -baseline tools/testonlyexports/baseline.txt "$(CURDIR)"
	cd runtime && uv run python -m unittest discover -s ../scripts -p 'test_*.py'
	sh deploy/litellm/test-run-argv.sh
	sh deploy/phoenix/test-run.sh
	sh deploy/ansible/tests/run.sh
	sh deploy/hybrid/test.sh
	python3 scripts/check_release_verify_graph.py
	cd runtime && uv run python ../scripts/check_tasks.py
	python3 scripts/check_spec.py
	cd runtime && uv run python ../scripts/check_agent_instructions.py --root ../configs
	python3 scripts/shared_fixture_gate.py --sources-only
	python3 scripts/check_database_erd.py
	CONTRACTOR_ERD_USAGE_OUT= go test -count=1 -run '^(TestERDUsageMatchesTheSQLScan|TestRoutineInspectionsUseTheSharedBodyReader|TestRoutineSourceGuardRejectsDirectReaders)$$' ./internal/persistence
	go test -count=1 ./internal/helpers/exactinteger
	cd runtime && uv run ruff check .
	cd runtime && uv run ruff format --check .
	cd runtime && uv run lint-imports --no-cache --no-logo

# The Runtime host role (V402-001): syntax, ansible-lint and resolution tests.
# make lint runs the same script.
test-ansible:
	sh deploy/ansible/tests/run.sh

test-hybrid:
	sh deploy/hybrid/test.sh

# The UI's dead-code and building-block gates (V385-001; ui/src/ui/README.md,
# "Gates"). They need the UI dependencies (make ui-install): the probes of the
# gates themselves, unreferenced CSS classes and stray breakpoints, exports
# without a production importer, and ESLint, whose building-blocks rule
# rejects hand-written ui-btn buttons, alert dialogs and SVG icons in pages.
ui-gates:
	cd ui && node --test scripts/*.test.mjs
	cd ui && node scripts/check-css.mjs
	cd ui && node scripts/check-exports.mjs
	cd ui && corepack pnpm exec eslint .

# Use the locked Runtime environment for the project-local Taskline skill.
TASK_PYTHON ?= $(if $(wildcard runtime/.venv/bin/python),runtime/.venv/bin/python,uv run --locked --project runtime python)
TASKCTL = $(TASK_PYTHON) -B .agents/skills/manage-project-tasks/scripts/taskctl.py

.PHONY: tasks-check tasks-active tasks-ready tasks-next tasks-blocked tasks-stats tasks-critical-path tasks-explain tasks-resume
tasks-backlog:
	$(TASK_PYTHON) -B scripts/check_tasks.py --write-backlog

tasks-check:
	$(TASK_PYTHON) -B scripts/check_tasks.py

tasks-active:
	$(TASKCTL) active --all-worktrees

tasks-ready tasks-next tasks-blocked tasks-stats tasks-critical-path:
	$(TASKCTL) $(@:tasks-%=%)

tasks-explain tasks-resume:
	$(TASKCTL) $(@:tasks-%=%) "$(ID)"

# Explicit developer maintenance; never run database deletion from a test gate.
.PHONY: test-storage-report test-cache-prune test-podman-storage-report
test-storage-report:
	python3 scripts/test_storage.py report

test-cache-prune:
	python3 scripts/test_storage.py prune-cache $(if $(filter 1,$(APPLY)),--apply,)

test-podman-storage-report:
	python3 scripts/test_storage.py podman-report

# The Go public client used by the CLI is generated from the committed OpenAPI
# document. oapi-codegen is pinned in its own tool modfile, so it builds offline
# from the module cache with the dependency versions it was released with and
# without changing the Server's go.mod.
public_client = go tool -modfile=tools/oapi-codegen.mod oapi-codegen \
	-config internal/publicclient/generated/oapi-codegen.yaml -o $(1) \
	api/openapi/contractor-public-v1.yaml

generate-public-client:
	$(call public_client,internal/publicclient/generated/public.gen.go)

# Regenerates the client into a temporary file and fails when it differs from
# the committed one, like ui-generate-check for the UI client.
generate-public-client-check: operation-catalog-check
	@tmp=$$(mktemp -d) && trap 'rm -rf "$$tmp"' EXIT && \
	$(call public_client,"$$tmp/public.gen.go") && \
	if ! cmp -s "$$tmp/public.gen.go" internal/publicclient/generated/public.gen.go; then \
		echo 'internal/publicclient/generated/public.gen.go is stale; run make generate-public-client' >&2; \
		exit 1; \
	fi

verify-architecture:
	npx --yes likec4@1.61.1 validate docs/spec

# Regenerates docs/spec/database-erd.html from a scratch database migrated to
# the current schema; see scripts/erd/README.md. make lint fails while the page
# lags the migrations (scripts/check_database_erd.py) or the packages that use
# each table (TestERDUsageMatchesTheSQLScan).
verify-erd-schema:
	python3 scripts/erd/build_erd.py --check

docs-erd:
	npm ci --prefix scripts/erd --no-audit --no-fund
	python3 scripts/erd/build_erd.py

.PHONY: docs-dependencies docs-dependencies-check

# Offline Audit/Workflow architecture and exact shipped catalog dependencies.
docs-dependencies:
	cd runtime && uv run python ../scripts/dependencies/build_graph.py

docs-dependencies-check:
	cd runtime && uv run python ../scripts/dependencies/build_graph.py --check

# Regenerates the public error code table of docs/spec/platform/errors.md and
# the browser test retryability fixture from internal/apierror; its tests fail
# while either generated document lags the registry.
docs-error-registry:
	go test -count=1 ./internal/apierror -run '^TestRegistryTableIsCurrent$$' -update

# verify-public-api checks the error registry against errors.md, the public
# contracts and the browser client, and validates a response of every public
# operation without a database: the selected tests must cover each operation,
# or TestMain fails.
verify-public-api:
	go test -count=1 ./internal/apierror
	CONTRACTOR_TEST_DATABASE_URL= CONTRACTOR_REQUIRE_OPERATION_COVERAGE=1 go test -count=1 ./internal/httpapi/public -run '^(TestPublicWorkflowDraftValidation|TestPublicWorkflowPublication|TestPublicWorkflowPublicationValidationMessages|TestPublicLLMCostContracts|TestPublicEvalCostContract|TestPublicSharedConfigContract|TestPublicProjectSitemapContract|TestErrorEnvelopesComeFromTheRegistry|TestPublicOpenAPIContractIsValidAndPolicySafe|TestPublicEventSchemaIsClosedAndExamplesValidate|TestRouteTableMatchesOpenAPI|TestImplementedPublicHandlersConformToOpenAPI|TestProjectRunHandlersConformToOpenAPI|TestPublicOperationsConformToOpenAPI|TestPublicOpenAPIPathsAreRepositoryRelative|TestPerformancePublicContracts|TestPublicAuditReportStatusesRejectApprovals|TestAuditApprovalRoutesAreRemoved|TestAuditTaskOperationsConformAndBindCursors|TestAuditHypothesisOperationsConformAndBindCursors|TestSharedPublicAuditTaskSchemasMatchCommonContract|TestAuditProfileHandlersExposeCommonProgramAndBoundedSummary|TestPublicConfigurationProjectionContracts|TestPublicServerOperationProjectionContracts|TestPublicServerOperationFailOnSuccessContracts|TestSharedPublicWorkerSessionModeContract|TestPublicRuntimeConfigAuthorAndReadContracts|TestPublicRuntimeConfigPublicationResolvesGatewayAndPreservesClears|TestSharedPublicRequestAndHistoryContracts|TestAgentInstructionsAuthenticatedExactCatalogRead|TestArtifactArchiveScopesAndExactRevision|TestTransactionConflictResponsesConformToOpenAPI|TestRunCreateKeepsWorkflowCredentialLookupClass|TestRunRepeatDraftDoesNotReportLookupOutageAsUnavailableSelection|TestCreateRunRejectsRemovedOverrideAndAcceptsSnapshotAtBound|TestSharedIdempotencyKeyCasesMatchPublicHeaderParameters|TestSharedIdempotencyKeyCasesGateProjectCreation|TestSharedIdempotencyKeyCasesGateEvalMutations|TestPublicRequestBodyBoundsMatchHandlers|TestSharedUTF8ByteBoundsAreDeclared|TestUTF8ByteBoundCheckFindsProbes|TestSharedCancellationReasonCountsUTF8Bytes|TestSharedAuditArtifactKeyCountsUTF8Bytes|TestOperationsSettingsKeepUnsupportedMediaType|TestAllocationHistoryKeepsItsPageMaximum|TestSharedIdempotencyKeyCasesGateOptionalKeys|TestSharedIdempotencyKeyCasesGateEveryKeyedOperation|TestSharedMutationHeadersAreRejectedBeforeTheBodyAndStores|TestJSONRequestBodyReadFailuresAreClientErrors|TestRuntimeConfigPublishBodyReadFailurePublishesNothing|TestProjectArtifactPutValidatesMetadataBeforeTheProject|TestMutationPrecedenceTable|TestSharedRevisionIfMatchCasesGateEveryCounterPrecondition|TestJSONMutationsCheckTheMediaTypeBeforeHeadersAndBody|TestArtifactPayloadInterruptionIsRetryableAndStoresNothing|TestRuntimeDiagnosticOperationHasAnExplicitUnavailableResponse|TestToolDiagnosticOperationHasAnExplicitUnavailableResponse|TestToolDiagnosticStorageConflictPreservesRetryPolicy|TestDiagnosticCursorScopeFramingCannotCollide|TestSharedArtifactStorageTimestamps|TestSharedAuditMaterialPublicContract|TestSharedPublicAuditMaterialPublicationContract)$$'

verify-public-api-postgres: require-database
	$(call run-family-test,go test -race -count=1 ./internal/httpapi/public -run '^(TestAuditPostgresPublicCreateStartAndQuery|TestPublicProjectFindingPagesAndDirectCanonicalEdit|TestPostgresPublicProjectSitemap|TestPublicRuntimeDiagnosticsReadsExactOwnedRetainedFacts|TestPublicToolDiagnosticsReadsExactOwnedRetainedFacts|TestPostgresPublicArtifactStorageTimestamps|TestSharedEvalPostgresRejectsUnusedPrivateSchemaBeforeEffects|TestSharedEvalPostgresHumanReviewParametersRejectedBeforeEffects|TestSharedEvalPostgresRetainedHumanParametersRejectReviewAndAssessment)$$')

run-local:
	go run ./cmd/contractor-server migrate
	go run ./cmd/contractor-server serve --operator-config-root ./configs/e2e

.PHONY: model-config model-config-check

# Compile model selection once into both existing consumer contracts.
model-config:
	cd runtime && uv run python ../scripts/generate_model_config.py

model-config-check:
	cd runtime && uv run python ../scripts/generate_model_config.py --check

# Runtime policy has one editable Server definition; wire/schema/test/SQL copies
# are generated. Public client generation is needed only when policy changes.
.PHONY: shared-config-generate shared-config-check
shared-config-generate:
	cd runtime && uv run python ../scripts/generate_shared_config.py
	cd runtime && uv run python ../scripts/generate_sitemap_schema.py
	cd runtime && uv run python ../scripts/generate_audit_runtime_schema.py
	cd runtime && uv run --locked python ../scripts/generate_audit_public_schema.py
	$(MAKE) generate-public-client ui-generate

shared-config-check:
	cd runtime && uv run python ../scripts/generate_shared_config.py --check
	cd runtime && uv run python ../scripts/generate_sitemap_schema.py --check
	cd runtime && uv run python ../scripts/generate_audit_runtime_schema.py --check
	cd runtime && uv run --locked python ../scripts/generate_audit_public_schema.py --check
	$(MAKE) ui-generate-check

.PHONY: generate-runtime-wire runtime-wire-check
generate-runtime-wire: runtime-venv
	cd runtime && uv run --locked python ../scripts/generate_runtime_wire.py

runtime-wire-check: runtime-venv
	cd runtime && uv run --locked python ../scripts/generate_runtime_wire.py --check

.PHONY: operation-catalog operation-catalog-check
operation-catalog:
	go run ./tools/operationcatalog

operation-catalog-check:
	go run ./tools/operationcatalog -check
