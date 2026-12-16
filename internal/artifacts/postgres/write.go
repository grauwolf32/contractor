package postgres

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/helpers/clone"
	persistencepostgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/jackc/pgx/v5"
)

func (r *Repository) Write(
	ctx context.Context,
	scope artifacts.Scope,
	target artifacts.ArtifactRef,
	payload artifacts.Payload,
	expectedRevision *string,
) (artifacts.WriteResult, error) {
	return r.write(ctx, scope, target, payload, expectedRevision, mutableBinding)
}

func (r *Repository) CreateFrozen(
	ctx context.Context, scope artifacts.Scope, target artifacts.ArtifactRef, payload artifacts.Payload,
) (artifacts.WriteResult, error) {
	return r.write(ctx, scope, target, payload, nil, frozenBinding)
}

type bindingPolicy uint8

const (
	mutableBinding bindingPolicy = iota
	frozenBinding
	temporaryBinding
)

// CreateTemporary requires the transaction that creates the first holder.
// The domain owns idempotent replay and authorization. A closed generation
// cannot be published again, even with identical bytes.
func (r *TxRepository) CreateTemporary(ctx context.Context, scope artifacts.Scope, target artifacts.ArtifactRef, payload artifacts.Payload) (artifacts.WriteResult, error) {
	if err := artifacts.ValidateCreate(scope, target, payload); err != nil {
		return artifacts.WriteResult{}, err
	}
	if scope.Kind() != artifacts.ScopeRun || !artifactpolicy.IsPrivateRunNamespace(target.Namespace) {
		return artifacts.WriteResult{}, artifacts.ErrReservedNamespace
	}
	return r.write(ctx, scope, target, payload, nil, temporaryBinding)
}

// write stores payload as a new revision of target. With expectedRevision nil
// it creates the binding, frozen for both immutable policies; otherwise it advances the
// unfrozen binding whose current revision is expectedRevision.
func (r *Repository) write(
	ctx context.Context,
	scope artifacts.Scope,
	target artifacts.ArtifactRef,
	payload artifacts.Payload,
	expectedRevision *string,
	policy bindingPolicy,
) (artifacts.WriteResult, error) {
	revision, err := r.newID("rev_")
	if err != nil {
		return artifacts.WriteResult{}, err
	}
	versionID, err := r.newID("version_")
	if err != nil {
		return artifacts.WriteResult{}, err
	}
	ctx, releaseTransfer, err := r.AcquireTransfer(ctx)
	if err != nil {
		return artifacts.WriteResult{}, err
	}
	defer releaseTransfer()
	candidate, err := r.prepareBlob(ctx, payload)
	if err != nil {
		return artifacts.WriteResult{}, err
	}
	discardFreshCandidate := func() {
		// A preprepared file may have been published by an earlier use of the
		// same Payload; only this write's fresh candidate is ours to remove.
		if payload.Prepared == nil {
			r.discardUnpublishedBlob(ctx, candidate)
		}
	}
	var reusableKey *string
	if payload.Prepared != nil {
		reusableKey = payload.Prepared.ReusableKey()
		if candidate.Backend == blob.Filesystem {
			err = r.runtime.Store.Check(ctx, candidate)
		}
	} else {
		reusableKey, err = r.reusableBlobKey(ctx, r.db, candidate)
	}
	if err != nil {
		discardFreshCandidate()
		return artifacts.WriteResult{}, err
	}
	if err := r.ensureScope(ctx, scope); err != nil {
		discardFreshCandidate()
		return artifacts.WriteResult{}, err
	}
	var origin []byte
	if payload.ExecutionOrigin != nil {
		source := *payload.ExecutionOrigin
		source.Artifact = artifactExactRef(target.Namespace, target.Name, revision)
		origin, err = json.Marshal(source)
		if err != nil {
			return artifacts.WriteResult{}, err
		}
	}
	write := writeStatement{
		origin: origin, temporary: policy == temporaryBinding,
		arguments: []any{
			scope.Kind(), scope.ID(), target.Namespace, target.Name, revision, expectedRevision,
			versionID, candidate.Digest, candidate.Inline, candidate.Size, payload.MediaType, string(candidate.Backend),
			nullableBlobKey(candidate.Key), reusableKey, policy != mutableBinding,
		},
		size:   candidate.Size,
		policy: r.history,
	}
	stored, err := write.exec(ctx, r.db, 0, 0)
	if errors.Is(err, pgx.ErrNoRows) {
		if expectedRevision == nil {
			discardFreshCandidate()
			return artifacts.WriteResult{}, r.writeConflict(ctx, scope, target, expectedRevision)
		}
		// The binding is missing, moved or frozen, or this write would leave
		// it over its retained-history limit; admission decides under the
		// binding lock (ART-R124).
		stored, err = r.advanceWithHistory(ctx, scope, target, *expectedRevision, write)
	}
	if err != nil {
		if !definiteRejection(err) {
			err = storeError(fmt.Sprintf("write artifact %s/%s", target.Namespace, target.Name), err,
				&artifacts.ConflictError{Ref: target, ExpectedRevision: clone.Pointer(expectedRevision)})
		}
		// A definite rejection never published the fresh candidate; an
		// unclassified statement failure may have.
		if definiteRejection(err) {
			discardFreshCandidate()
		}
		return artifacts.WriteResult{}, err
	}
	if candidate.Backend == blob.Filesystem && (stored.objectKey == nil || *stored.objectKey != candidate.Key) {
		r.discardUnusedBlob(ctx, r.db, candidate)
	}
	return artifacts.WriteResult{
		Ref:               artifactExactRef(target.Namespace, target.Name, stored.revision),
		MediaType:         stored.mediaType,
		Size:              stored.size,
		BindingCreatedAt:  stored.bindingCreatedAt,
		RevisionCreatedAt: stored.revisionCreatedAt,
	}, nil
}

// writeStatement is one execution of writeSQL with its arguments.
type writeStatement struct {
	temporary bool
	origin    []byte
	arguments []any
	size      int64
	policy    HistoryPolicy
	reuse     func(context.Context, persistencepostgres.DBTX, int64, int64) (writeRow, error)
}

// writeRow is what writeSQL returns for a stored revision.
type writeRow struct {
	revision          string
	mediaType         string
	size              int64
	bindingCreatedAt  time.Time
	revisionCreatedAt time.Time
	objectKey         *string
}

// exec runs writeSQL on db, crediting removedRevisions and removedBytes that
// the same transaction removes from the binding's retained history. No row
// is pgx.ErrNoRows.
func (w writeStatement) exec(
	ctx context.Context, db persistencepostgres.DBTX, removedRevisions, removedBytes int64,
) (writeRow, error) {
	if w.reuse != nil {
		return w.reuse(ctx, db, removedRevisions, removedBytes)
	}
	var row writeRow
	arguments := append(append([]any(nil), w.arguments...),
		w.policy.MaxRevisions(), w.policy.MaxBytes(), removedRevisions, removedBytes, w.origin, w.temporary)
	err := db.QueryRow(ctx, writeSQL, arguments...).Scan(
		&row.revision, &row.mediaType, &row.size, &row.bindingCreatedAt, &row.revisionCreatedAt, &row.objectKey)
	return row, err
}

// definiteRejection reports a write refusal that storeError classified, after
// which the statement wrote nothing.
func definiteRejection(err error) bool {
	return errors.Is(err, artifacts.ErrArtifactConflict) || errors.Is(err, artifacts.ErrRunRevisionLimit) ||
		errors.Is(err, artifacts.ErrScopeDeleting) || errors.Is(err, artifacts.ErrInvalidScope) ||
		errors.Is(err, artifacts.ErrArtifactFrozen) || errors.Is(err, artifacts.ErrHistoryProtected) ||
		errors.Is(err, artifacts.ErrHistoryMaintenancePending)
}

func (r *Repository) writeConflict(
	ctx context.Context,
	scope artifacts.Scope,
	target artifacts.ArtifactRef,
	expectedRevision *string,
) error {
	var revision string
	current := &artifacts.Metadata{Ref: artifacts.ArtifactRef{Namespace: target.Namespace, Name: target.Name, Revision: &revision}}
	err := r.db.QueryRow(ctx, `
SELECT current_revision, frozen
FROM artifact_bindings
WHERE scope_kind = $1 AND scope_id = $2 AND namespace = $3 AND name = $4`,
		scope.Kind(), scope.ID(), target.Namespace, target.Name,
	).Scan(&revision, &current.Frozen)
	if errors.Is(err, pgx.ErrNoRows) {
		current = nil
	} else if err != nil {
		return fmt.Errorf("inspect artifact write conflict: %w", err)
	}
	if refusal := artifacts.WritePrecondition(target, current, expectedRevision); refusal != nil {
		return refusal
	}
	// The binding moved after the write was refused; the write still lost.
	return &artifacts.ConflictError{Ref: target, ExpectedRevision: clone.Pointer(expectedRevision)}
}
