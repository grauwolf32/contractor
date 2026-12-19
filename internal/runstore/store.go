package runstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/engagementcontract"
	"github.com/grauwolf32/contractor/internal/contracts/llmgateway"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/runtimeconfig"
	"github.com/grauwolf32/contractor/internal/settingsstore"
	"github.com/jackc/pgx/v5"
)

// ListNonTerminalRunIDsByCredential returns a bounded deterministic set of
// immutable Run snapshots that pin the exact non-secret credential ID.
func (s *PostgresStore) ListNonTerminalRunIDsByCredential(
	ctx context.Context,
	credentialID string,
	limit int,
) ([]string, error) {
	if err := (llmgateway.LLMCredentialRef{CredentialID: credentialID}).Validate(); err != nil {
		return nil, invalidf("credential ID is invalid")
	}
	if limit < 1 || limit > 128 {
		return nil, invalidf("credential Run-reference limit must be between 1 and 128")
	}
	rows, err := s.db.Query(ctx, listNonTerminalRunIDsByCredentialSQL, credentialID, limit)
	if err != nil {
		return nil, persistencepostgres.WrapError("list non-terminal Runs by credential", err)
	}
	defer rows.Close()
	result := make([]string, 0)
	for rows.Next() {
		var runID string
		if err := rows.Scan(&runID); err != nil {
			return nil, persistencepostgres.WrapError("read non-terminal Run credential reference", err)
		}
		if !contracts.ValidResourceID(runID) {
			return nil, errors.New("stored credential Run reference is not publicly safe")
		}
		result = append(result, runID)
	}
	if err := rows.Err(); err != nil {
		return nil, persistencepostgres.WrapError("iterate non-terminal Run credential references", err)
	}
	return result, nil
}

// PostgresStore runs most operations on its supplied DBTX. When backed by a
// pool, ResumeFailedRun and StartPlanner start their own retrying
// transactions; with a pgx.Tx they join the caller's transaction, and any
// other DBTX refuses them. Run deletion locks exist only on
// PostgresTxStore (see internal/rundeletion). Runtime label pinning
// additionally requires NewRunCreationPostgresStore.
type PostgresStore struct {
	inputCipher InputCipher
	storage     *artifactpostgres.Storage

	db persistencepostgres.DBTX
}

func NewPostgresStore(db persistencepostgres.DBTX, storage *artifactpostgres.Storage) *PostgresStore {
	return &PostgresStore{storage: storage, db: db}
}

// PostgresTxStore is a PostgresStore bound to the caller's transaction. Its
// own methods take row locks that must last until the caller commits, so they
// exist only on a store that cannot be backed by a pool.
type PostgresTxStore struct {
	*PostgresStore
	tx                    pgx.Tx
	runLLMCredentials     runtimeconfig.TransactionLLMCredentialLookup
	runRuntimeCredentials runtimeconfig.RuntimeCredentialValidator
}

// NewPostgresTxStore binds a PostgresStore to the caller's transaction tx.
func NewPostgresTxStore(tx pgx.Tx, storage *artifactpostgres.Storage) *PostgresTxStore {
	return &PostgresTxStore{PostgresStore: NewPostgresStore(tx, storage), tx: tx}
}

// NewRunCreationPostgresStore is the only constructor which enables Runtime
// label pinning. The concrete transaction-bound lookup prevents a global
// pool-backed credential provider from being used inside the owning tx, and
// runtimeCredentials must validate through the same tx; production passes
// RuntimeCredentialService.ForRuntimeTransaction(tx), including MCP scope.
func NewRunCreationPostgresStore(
	tx pgx.Tx,
	llmCredentials runtimeconfig.TransactionLLMCredentialLookup,
	runtimeCredentials runtimeconfig.RuntimeCredentialValidator,
	storage *artifactpostgres.Storage,
) *PostgresTxStore {
	store := NewPostgresTxStore(tx, storage)
	store.runLLMCredentials = llmCredentials
	store.runRuntimeCredentials = runtimeCredentials
	return store
}

func (s *PostgresTxStore) PinRuntimeLabels(
	ctx context.Context, labels []string, requirements resolved.RuntimeRequirements,
) (runtimeconfig.RunSnapshot, error) {
	if s == nil || s.tx == nil || s.runRuntimeCredentials == nil {
		return runtimeconfig.RunSnapshot{}, errors.New("Runtime label pinning requires a Run-creation transaction store")
	}
	return runtimeconfig.PinRunSnapshot(
		ctx, s.tx, labels, s.runRuntimeCredentials, s.runLLMCredentials, requirements,
	)
}

// runRecord is everything one new initializing WorkflowRun row stores: the
// common creation parameters and, on the paths that have them, the public
// create-Run key with its request digest or the trusted Audit association.
// insertRun is its only encoder and createRunSQL its only statement.
type runRecord struct {
	CreateRunParams
	idempotencyKey     *string
	requestDigest      *string
	auditExecutionID   *string
	auditSubmissionKey *string
}

// runProjectOwnerConstraint is the foreign key that requires a Run's Project
// to exist under the Run's owner. Its rejection is the one reference
// violation of Run creation that means a parent the caller named is missing:
// the Project is unknown, or it belongs to another owner (PRJ-R5).
const runProjectOwnerConstraint = "workflow_runs_project_owner_fkey"

// insertRun stores record after its caller validated it. A unique conflict
// stores nothing and reports inserted false; each caller resolves that for
// its own path. A deleting Project is ErrProjectDeleting and an unknown or
// foreign Project is ErrNotFound; every other rejection, including the
// reference violation of the trusted Audit association, keeps its cause.
func (s *PostgresStore) insertRun(
	ctx context.Context, operation string, record runRecord,
) (WorkflowRun, bool, error) {
	metadataLabels, _ := NormalizeRunMetadataLabels(record.MetadataLabels)
	parameters := record.Parameters
	if parameters == nil {
		parameters = map[string]string{}
	}
	budget, err := record.initialTokenBudget()
	if err != nil {
		return WorkflowRun{}, false, err
	}
	encodedParameters, err := json.Marshal(parameters)
	if err != nil {
		return WorkflowRun{}, false, fmt.Errorf("%s: encode parameters: %w", operation, err)
	}
	encodedRuntimeConfig, err := json.Marshal(record.RuntimeConfig)
	if err != nil {
		return WorkflowRun{}, false, fmt.Errorf("%s: encode RuntimeConfig snapshot: %w", operation, err)
	}
	encodedProjectHTTPTarget, err := encodeProjectHTTPTarget(record.ProjectHTTPTarget)
	if err != nil {
		return WorkflowRun{}, false, err
	}
	encodedMetadataLabels, err := json.Marshal(metadataLabels)
	if err != nil {
		return WorkflowRun{}, false, fmt.Errorf("%s: encode metadata labels: %w", operation, err)
	}
	publicationMode := PublicationOrdinary
	if record.auditExecutionID != nil {
		publicationMode = PublicationAuditManaged
	}
	result, err := scanWorkflowRun(s.db.QueryRow(ctx, createRunSQL+prefixedWorkflowRunColumns("inserted_run")+`
FROM inserted_run`,
		record.RunID, record.OwnerID, record.ProjectID, record.WorkflowName, record.WorkflowVersion,
		record.WorkflowSchemaVersion, []byte(record.WorkflowSnapshot), encodedParameters,
		record.RuntimeConfig.ExplicitLabels(), encodedRuntimeConfig, encodedProjectHTTPTarget, encodedMetadataLabels,
		record.idempotencyKey, record.requestDigest,
		string(publicationMode), record.auditExecutionID, record.auditSubmissionKey, string(record.LaneClass),
		append([]string{}, record.RequiredPlacementLabels...),
		append([]string{}, record.EngagementCredentialIDs...), budget,
	))
	if err == nil {
		return result, true, nil
	}
	if errors.Is(err, pgx.ErrNoRows) {
		return WorkflowRun{}, false, nil
	}
	switch persistencepostgres.Classify(err) {
	case persistencepostgres.ClassDeleting:
		return WorkflowRun{}, false, fmt.Errorf("%s %q: %w", operation, record.RunID, ErrProjectDeleting)
	case persistencepostgres.ClassReferenceViolation:
		if persistencepostgres.ConstraintName(err) == runProjectOwnerConstraint {
			return WorkflowRun{}, false, fmt.Errorf("%s %q: Project: %w", operation, record.RunID, ErrNotFound)
		}
	}
	return WorkflowRun{}, false, fmt.Errorf("%s %q: %w", operation, record.RunID, err)
}

// CreateRunIdempotent atomically claims one public create-Run key. The bool is
// true only for the transaction that inserted the Run. A concurrent or later
// retry with the same owner, key, and request digest receives the existing Run;
// reuse of the key for another request fails closed.
func (s *PostgresStore) CreateRunIdempotent(
	ctx context.Context,
	params CreateRunIdempotentParams,
) (WorkflowRun, bool, error) {
	if err := validateCreateRun(params.CreateRunParams); err != nil {
		return WorkflowRun{}, false, err
	}
	if err := validateIdempotencyKey(params.IdempotencyKey); err != nil {
		return WorkflowRun{}, false, err
	}
	if !contentdigest.Valid(params.RequestDigest) {
		return WorkflowRun{}, false, invalidf("request digest is invalid")
	}
	result, inserted, err := s.insertRun(ctx, "create idempotent WorkflowRun", runRecord{
		CreateRunParams: params.CreateRunParams,
		idempotencyKey:  &params.IdempotencyKey, requestDigest: &params.RequestDigest,
	})
	if err != nil {
		return WorkflowRun{}, false, err
	}
	if inserted {
		return result, true, nil
	}
	var existingRunID, existingDigest string
	err = s.db.QueryRow(ctx, `
SELECT run_id, request_digest
FROM workflow_runs
WHERE owner_id = $1 AND request_idempotency_key = $2`,
		params.OwnerID, params.IdempotencyKey,
	).Scan(&existingRunID, &existingDigest)
	if errors.Is(err, pgx.ErrNoRows) {
		// Another unique identity, normally run_id, caused the conflict.
		return WorkflowRun{}, false, fmt.Errorf("create idempotent WorkflowRun %q: %w", params.RunID, ErrConflict)
	}
	if err != nil {
		return WorkflowRun{}, false, fmt.Errorf("read idempotent WorkflowRun: %w", err)
	}
	if existingDigest != params.RequestDigest {
		return WorkflowRun{}, false, fmt.Errorf("reuse public idempotency key: %w", contracts.ErrIdempotencyConflict)
	}
	existing, err := s.GetRun(ctx, existingRunID)
	if err != nil {
		return WorkflowRun{}, false, err
	}
	return existing, false, nil
}

// LookupRunIdempotency resolves an already committed public create-Run claim
// without consulting mutable Workflow dependencies such as managed
// credentials. A digest mismatch is the same permanent
// contracts.ErrIdempotencyConflict as in CreateRunIdempotent.
func (s *PostgresStore) LookupRunIdempotency(
	ctx context.Context,
	ownerID string,
	idempotencyKey string,
	requestDigest string,
) (WorkflowRun, bool, error) {
	if err := validateOpaque("ownerID", ownerID); err != nil {
		return WorkflowRun{}, false, err
	}
	if err := validateIdempotencyKey(idempotencyKey); err != nil {
		return WorkflowRun{}, false, err
	}
	if !contentdigest.Valid(requestDigest) {
		return WorkflowRun{}, false, invalidf("request digest is invalid")
	}
	var runID, storedDigest string
	err := s.db.QueryRow(ctx, `
SELECT run_id, request_digest
FROM workflow_runs
WHERE owner_id = $1 AND request_idempotency_key = $2`, ownerID, idempotencyKey,
	).Scan(&runID, &storedDigest)
	if errors.Is(err, pgx.ErrNoRows) {
		return WorkflowRun{}, false, nil
	}
	if err != nil {
		return WorkflowRun{}, false, fmt.Errorf("lookup idempotent WorkflowRun: %w", err)
	}
	if storedDigest != requestDigest {
		return WorkflowRun{}, false, fmt.Errorf("reuse public idempotency key: %w", contracts.ErrIdempotencyConflict)
	}
	run, err := s.GetRun(ctx, runID)
	if err != nil {
		return WorkflowRun{}, false, err
	}
	return run, true, nil
}

func (s *PostgresStore) GetRun(ctx context.Context, runID string) (WorkflowRun, error) {
	if err := validateOpaque("runID", runID); err != nil {
		return WorkflowRun{}, err
	}
	result, err := scanWorkflowRun(s.db.QueryRow(ctx,
		`SELECT `+workflowRunColumns+` FROM workflow_runs WHERE run_id = $1`, runID,
	))
	if errors.Is(err, pgx.ErrNoRows) {
		return WorkflowRun{}, fmt.Errorf("get WorkflowRun %q: %w", runID, ErrNotFound)
	}
	if err != nil {
		return WorkflowRun{}, fmt.Errorf("get WorkflowRun %q: %w", runID, err)
	}
	return result, nil
}

// GetRunState reads only the lifecycle state of Run runID. Callers that
// decide on the state alone use it instead of GetRun, which reads, decodes
// and validates every snapshot of the Run.
func (s *PostgresStore) GetRunState(ctx context.Context, runID string) (WorkflowRunState, error) {
	if err := validateOpaque("runID", runID); err != nil {
		return "", err
	}
	var state WorkflowRunState
	err := s.db.QueryRow(ctx, `SELECT state FROM workflow_runs WHERE run_id = $1`, runID).Scan(&state)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", fmt.Errorf("get WorkflowRun %q state: %w", runID, ErrNotFound)
	}
	if err != nil {
		return "", fmt.Errorf("get WorkflowRun %q state: %w", runID, err)
	}
	if !state.Valid() {
		return "", fmt.Errorf("get WorkflowRun %q state: stored state %q is not a WorkflowRun state", runID, state)
	}
	return state, nil
}

// ListRuns returns at most Limit Runs in deterministic newest-first order.
// Callers request one extra row when they need to construct a continuation
// cursor; the repository does not attach transport pagination semantics.
func (s *PostgresStore) ListRuns(ctx context.Context, params ListRunsParams) ([]WorkflowRunSummary, error) {
	if err := validateOpaque("ownerID", params.OwnerID); err != nil {
		return nil, err
	}
	if params.ProjectID != nil {
		if err := validateOpaque("projectID", *params.ProjectID); err != nil {
			return nil, err
		}
	}
	selectors, err := NormalizeRunMetadataLabelSelectors(params.MetadataLabelSelectors)
	if err != nil {
		return nil, err
	}
	selectorKeys := make([]string, len(selectors))
	selectorValues := make([]string, len(selectors))
	for index, selector := range selectors {
		selectorKeys[index] = selector.Key
		selectorValues[index] = selector.Value
	}
	if !pagelimit.ValidFetch(params.Limit) {
		return nil, invalidf("Run page limit must be between 1 and %d", pagelimit.MaxFetchRows)
	}
	if (params.BeforeCreatedAt == nil) != (params.BeforeRunID == "") {
		return nil, invalidf("Run page keyset is incomplete")
	}
	if params.BeforeCreatedAt != nil {
		if params.BeforeCreatedAt.IsZero() {
			return nil, invalidf("Run page timestamp is invalid")
		}
		if err := validateOpaque("beforeRunID", params.BeforeRunID); err != nil {
			return nil, err
		}
	}
	var state *string
	if params.State != nil {
		if !params.State.Valid() {
			return nil, invalidf("unknown WorkflowRun state %q", *params.State)
		}
		value := string(*params.State)
		state = &value
	}
	var lifecycle *string
	if params.Lifecycle != nil {
		if !params.Lifecycle.Valid() {
			return nil, invalidf("unknown WorkflowRun lifecycle %q", *params.Lifecycle)
		}
		value := string(*params.Lifecycle)
		lifecycle = &value
	}
	query := listRunsSQL
	if params.ProjectID != nil {
		query = listProjectRunsSQL
	}
	args := []any{params.OwnerID, state, params.BeforeCreatedAt, params.BeforeRunID, params.Limit,
		selectorKeys, selectorValues, params.ProjectID, lifecycle}
	if params.EvalScope != nil {
		if params.ProjectID != nil {
			return nil, invalidf("scope is only valid on the owner Run list")
		}
		query = listScopedRunsSQL
		args = append(args, *params.EvalScope)
	}
	rows, err := s.db.Query(ctx, query, args...)
	if err != nil {
		return nil, fmt.Errorf("list WorkflowRuns for owner: %w", err)
	}
	defer rows.Close()
	result := make([]WorkflowRunSummary, 0, params.Limit)
	for rows.Next() {
		var run WorkflowRunSummary
		var state string
		var encodedLabels []byte
		if scanErr := rows.Scan(
			&run.RunID, &run.ProjectID, &run.WorkflowName, &run.WorkflowVersion, &state,
			&run.CreatedAt, &run.UpdatedAt, &run.FinishedAt, &encodedLabels, &run.AwaitingInput,
		); scanErr != nil {
			return nil, fmt.Errorf("scan WorkflowRun summary page: %w", scanErr)
		}
		run.State = WorkflowRunState(state)
		if decodeErr := strictjson.Decode(encodedLabels, &run.MetadataLabels); decodeErr != nil {
			return nil, fmt.Errorf("decode WorkflowRun summary metadata labels: %w", decodeErr)
		}
		if validateErr := run.MetadataLabels.Validate(); validateErr != nil {
			return nil, fmt.Errorf("validate WorkflowRun summary metadata labels: %w", validateErr)
		}
		result = append(result, run)
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate WorkflowRun page: %w", err)
	}
	return result, nil
}

func (s *PostgresStore) TransitionRun(
	ctx context.Context,
	runID string,
	expected WorkflowRunState,
	next WorkflowRunState,
	reason Reason,
) (WorkflowRun, error) {
	if err := validateOpaque("runID", runID); err != nil {
		return WorkflowRun{}, err
	}
	if err := ValidateRunTransition(expected, next); err != nil {
		return WorkflowRun{}, err
	}
	if err := validateReason(reason); err != nil {
		return WorkflowRun{}, err
	}
	result, err := scanWorkflowRun(s.db.QueryRow(ctx, transitionRunSQL+workflowRunColumns,
		runID, expected, next, reason.Code, reason.Message,
	))
	if errors.Is(err, pgx.ErrNoRows) {
		return WorkflowRun{}, &StateConflictError{Resource: "WorkflowRun", ID: runID, Expected: string(expected)}
	}
	if err != nil {
		return WorkflowRun{}, fmt.Errorf("transition WorkflowRun %q from %s to %s: %w", runID, expected, next, err)
	}
	return result, nil
}

func (s *PostgresStore) RequestRunCancellation(
	ctx context.Context,
	runID string,
	cancellation WorkflowRunCancellation,
) (WorkflowRun, error) {
	if err := validateOpaque("runID", runID); err != nil {
		return WorkflowRun{}, err
	}
	if err := cancellation.Validate(); err != nil {
		return WorkflowRun{}, err
	}
	cancellation.RequestedAt = cancellation.RequestedAt.UTC().Round(0)
	encoded, err := json.Marshal(cancellation)
	if err != nil {
		return WorkflowRun{}, fmt.Errorf("request WorkflowRun cancellation: encode payload: %w", err)
	}
	result, err := scanWorkflowRun(s.db.QueryRow(ctx, requestRunCancellationSQL+workflowRunColumns,
		runID, contracts.APIVersion, encoded, cancellation.Reason,
	))
	if err == nil {
		return result, nil
	}
	if !errors.Is(err, pgx.ErrNoRows) {
		return WorkflowRun{}, fmt.Errorf("request WorkflowRun %q cancellation: %w", runID, err)
	}
	// A repeated cancellation or terminal-state race is an idempotent read of
	// the committed winner. This second statement gets a fresh READ COMMITTED
	// snapshot after any conflicting UPDATE finished.
	return s.GetRun(ctx, runID)
}

// ClaimRunnableRun leases the first runnable Run of lane class laneClass in
// claim order; each Scheduler lane pool claims only its own class.
func (s *PostgresStore) ClaimRunnableRun(
	ctx context.Context,
	claimID string,
	duration time.Duration,
	excludedRunIDs []string,
	laneClass resolved.LaneClass,
) (WorkflowRun, error) {
	if err := validateOpaque("claimID", claimID); err != nil {
		return WorkflowRun{}, err
	}
	if !laneClass.Valid() {
		return WorkflowRun{}, invalidf("Scheduler lane class is invalid")
	}
	if duration <= 0 {
		return WorkflowRun{}, invalidf("claim duration must be positive")
	}
	microseconds := duration.Microseconds()
	if microseconds <= 0 {
		return WorkflowRun{}, invalidf("claim duration must be at least one microsecond")
	}
	result, err := scanWorkflowRun(s.db.QueryRow(ctx, claimRunnableRunSQL+prefixedWorkflowRunColumns("run"), claimID, microseconds, DeferredClaimYield.Microseconds(), excludedRunIDs, string(laneClass)))
	if errors.Is(err, pgx.ErrNoRows) {
		return WorkflowRun{}, ErrNoWork
	}
	if err != nil {
		return WorkflowRun{}, fmt.Errorf("claim runnable WorkflowRun: %w", err)
	}
	return result, nil
}

func (s *PostgresStore) ReleaseRunClaim(ctx context.Context, runID, claimID string) error {
	return s.releaseRunClaim(ctx, runID, claimID, false)
}

// DeferredClaimYield is how long a deferred Run ranks behind pending work.
// After it, the Run competes in its own state's tier again, so a Run that stays
// blocked takes at most one claim per window and never starves behind newer
// Runs.
const DeferredClaimYield = 30 * time.Second

// DeferRunClaim releases the lease while moving this Run behind pending work
// for DeferredClaimYield. A later successful attempt clears the marker
// through ReleaseRunClaim.
func (s *PostgresStore) DeferRunClaim(ctx context.Context, runID, claimID string) error {
	return s.releaseRunClaim(ctx, runID, claimID, true)
}

func (s *PostgresStore) releaseRunClaim(ctx context.Context, runID, claimID string, deferred bool) error {
	if err := validateOpaque("runID", runID); err != nil {
		return err
	}
	if err := validateOpaque("claimID", claimID); err != nil {
		return err
	}
	tag, err := s.db.Exec(ctx, `
UPDATE workflow_runs
SET scheduler_claim_id = NULL,
    scheduler_claimed_at = NULL,
    scheduler_claim_expires_at = NULL,
    scheduler_deferred = $3,
    updated_at = clock_timestamp()
WHERE run_id = $1 AND scheduler_claim_id = $2`, runID, claimID, deferred)
	if err != nil {
		return fmt.Errorf("release WorkflowRun %q claim: %w", runID, err)
	}
	if tag.RowsAffected() != 1 {
		return &StateConflictError{Resource: "WorkflowRun claim", ID: runID, Expected: claimID}
	}
	return nil
}

// RenewRunClaim extends claim claimID on an active Run to duration from now
// and returns the Run's state, from which the claim's lane notices a
// cancellation. It writes only the lease expiry: updated_at, which orders
// claims and is the Run's public updatedAt, stays as it is, and no index
// covers the expiry, so a renewal is a heap-only update (SCH-R166).
func (s *PostgresStore) RenewRunClaim(
	ctx context.Context,
	runID string,
	claimID string,
	duration time.Duration,
) (WorkflowRunState, error) {
	if err := validateOpaque("runID", runID); err != nil {
		return "", err
	}
	if err := validateOpaque("claimID", claimID); err != nil {
		return "", err
	}
	if duration <= 0 || duration.Microseconds() <= 0 {
		return "", invalidf("claim duration must be at least one microsecond")
	}
	var state WorkflowRunState
	err := s.db.QueryRow(ctx, `
UPDATE workflow_runs
SET scheduler_claim_expires_at = clock_timestamp() + ($3::bigint * interval '1 microsecond')
WHERE run_id = $1 AND state IN ('initializing', 'pending', 'running', 'waiting', 'cancelling') AND scheduler_claim_id = $2
RETURNING state`,
		runID, claimID, duration.Microseconds()).Scan(&state)
	if errors.Is(err, pgx.ErrNoRows) {
		return "", &StateConflictError{Resource: "WorkflowRun claim", ID: runID, Expected: claimID}
	}
	if err != nil {
		return "", fmt.Errorf("renew WorkflowRun %q claim: %w", runID, err)
	}
	return state, nil
}

func validateCreateRun(params CreateRunParams) error {
	if err := validateResourceID("runID", params.RunID); err != nil {
		return err
	}
	if !params.LaneClass.Valid() {
		return invalidf("laneClass is invalid")
	}
	for field, value := range map[string]string{
		"ownerID":      params.OwnerID,
		"workflowName": params.WorkflowName, "workflowVersion": params.WorkflowVersion,
		"workflowSchemaVersion": params.WorkflowSchemaVersion,
	} {
		if err := validateOpaque(field, value); err != nil {
			return err
		}
	}
	if params.ProjectID != nil {
		if err := validateResourceID("projectID", *params.ProjectID); err != nil {
			return err
		}
	}
	// Callers store config.EncodeResolvedWorkflowSnapshot's encoding, the
	// measure of the snapshot bound (LIM-CAT-4, CAT-R76).
	if len(params.WorkflowSnapshot) > resolved.MaxWorkflowSnapshotBytes {
		return invalidf("workflowSnapshot exceeds %d bytes", resolved.MaxWorkflowSnapshotBytes)
	}
	if err := validateJSONObject("workflowSnapshot", params.WorkflowSnapshot); err != nil {
		return err
	}
	for name := range params.Parameters {
		if strings.TrimSpace(name) == "" {
			return invalidf("parameter name is required")
		}
	}
	if _, err := NormalizeRunMetadataLabels(params.MetadataLabels); err != nil {
		return err
	}
	if err := contracts.ValidatePlacementLabels(params.RequiredPlacementLabels); err != nil {
		return invalidf("required placement labels are invalid: %v", err)
	}
	derived, err := params.MetadataLabels.PlacementRequirements()
	if err != nil || !slices.Equal(derived, params.RequiredPlacementLabels) {
		return invalidf("placement requirements differ from Run labels")
	}
	if err := params.RuntimeConfig.Validate(); err != nil {
		return invalidf("RuntimeConfig snapshot is invalid: %v", err)
	}
	if err := validateEngagementCredentialIDs(params.EngagementCredentialIDs); err != nil {
		return err
	}
	if params.ProjectHTTPTarget != nil {
		if params.ProjectID == nil {
			return invalidf("Project HTTP target requires Project membership")
		}
		if err := params.ProjectHTTPTarget.Validate(); err != nil {
			return invalidf("Project HTTP target snapshot is invalid: %v", err)
		}
	}
	return nil
}

func encodeProjectHTTPTarget(target *runtimesettings.HTTPOriginTargetRef) ([]byte, error) {
	if target == nil {
		return nil, nil
	}
	encoded, err := json.Marshal(target)
	if err != nil {
		return nil, fmt.Errorf("create WorkflowRun: encode Project HTTP target snapshot: %w", err)
	}
	return encoded, nil
}

func validateIdempotencyKey(value string) error {
	if !contracts.ValidIdempotencyKey(value) {
		return invalidf("idempotency key is not in the Idempotency-Key grammar")
	}
	return nil
}

// runTransitionOperation names the store operation that performs an edge of
// the WorkflowRun lifecycle.
type runTransitionOperation string

const (
	// TransitionRun performs the edges that record only a reason.
	transitionByTransitionRun runTransitionOperation = "TransitionRun"
	// RequestRunCancellation records the WorkflowRunCancellation that
	// cancelling and cancelled require (RUN-R40, RUN-R41).
	transitionByCancellation runTransitionOperation = "RequestRunCancellation"
	// ResumeFailedRun records the continuation receipt and the new attempt
	// with the one transition out of failed (RUN-R46).
	transitionByContinuation runTransitionOperation = "ResumeFailedRun"
	// EnterWaiting and LeaveWaiting move an admitted Run between running and
	// waiting for model-availability recovery (RUN-R30).
	transitionByGatewayWait runTransitionOperation = "EnterWaiting and LeaveWaiting"
)

// runLifecycle is the WorkflowRun lifecycle of docs/spec/execution/runs.md,
// edge by edge, with the operation that performs each edge;
// TestRunLifecycleMatchesSpecification holds it to the specification's state
// diagram. Initialization commits pending and only admission sets running
// (RUN-R26, RUN-R28), and success is committed from running (RUN-R35).
var runLifecycle = map[[2]WorkflowRunState]runTransitionOperation{
	{RunInitializing, RunPending}:    transitionByTransitionRun,
	{RunPending, RunRunning}:         transitionByTransitionRun,
	{RunRunning, RunWaiting}:         transitionByGatewayWait,
	{RunWaiting, RunRunning}:         transitionByGatewayWait,
	{RunRunning, RunSucceeded}:       transitionByTransitionRun,
	{RunInitializing, RunFailed}:     transitionByTransitionRun,
	{RunPending, RunFailed}:          transitionByTransitionRun,
	{RunRunning, RunFailed}:          transitionByTransitionRun,
	{RunWaiting, RunFailed}:          transitionByTransitionRun,
	{RunCancelling, RunCancelled}:    transitionByTransitionRun,
	{RunInitializing, RunCancelling}: transitionByCancellation,
	{RunPending, RunCancelling}:      transitionByCancellation,
	{RunRunning, RunCancelling}:      transitionByCancellation,
	{RunWaiting, RunCancelling}:      transitionByCancellation,
	{RunFailed, RunPending}:          transitionByContinuation,
}

// ValidateRunTransition is the transition rule TransitionRun applies before
// its compare-and-set: it returns ErrInvalid for an edge TransitionRun must
// not perform, either because the lifecycle has no such edge or because
// cancellation, manual continuation or the waiting operations own it. Test
// doubles of TransitionRun apply it too, so they reject what the store
// rejects.
func ValidateRunTransition(expected, next WorkflowRunState) error {
	if runLifecycle[[2]WorkflowRunState{expected, next}] != transitionByTransitionRun {
		return invalidf("illegal WorkflowRun transition %s -> %s", expected, next)
	}
	return nil
}

// validateEngagementCredentialIDs matches the bounded database dependency set.
func validateEngagementCredentialIDs(ids []string) error {
	if len(ids) > engagementcontract.MaxIdentities {
		return invalidf("engagement credential set exceeds identity limit")
	}
	previous := ""
	for _, id := range ids {
		ref := runtimesettings.RuntimeCredentialRef{CredentialID: id, Kind: runtimesettings.RuntimeCredentialTargetBearer}
		if ref.Validate() != nil || id <= previous {
			return invalidf("engagement credential set is invalid")
		}
		previous = id
	}
	return nil
}

// CheckModelSelection takes shared locks in creation order. The Run and its
// input forks are written in this transaction only after both revisions match.
func (s *PostgresTxStore) CheckModelSelection(ctx context.Context, owner string, id *string, pin settingsstore.ModelSelectionPin) error {
	if pin.ProjectRevision != 0 {
		if id == nil {
			return ErrInvalid
		}
		var revision uint64
		err := s.tx.QueryRow(ctx, "SELECT revision FROM projects WHERE project_id=$1 AND owner_id=$2 FOR SHARE", *id, owner).Scan(&revision)
		if errors.Is(err, pgx.ErrNoRows) {
			return ErrNotFound
		}
		if err != nil {
			return persistencepostgres.WrapError("lock Project selection", err)
		}
		if revision != pin.ProjectRevision {
			return settingsstore.ErrPrecondition
		}
	}
	return pin.CheckServerSelection(ctx, s.tx)
}
