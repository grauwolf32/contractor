package postgres

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/jackc/pgx/v5"
)

// MaxExactReadBatchSize bounds the number of references in one metadata query
// (LIM-ART-8). The combined payload of ReadExactBatch is independently
// bounded by MaxPayloadSize; DescribeExact reads no payload.

// ExactReadRequest carries a scope selected by the trusted caller, independently
// of the artifact reference. Authorization remains with that caller.
type ExactReadRequest struct {
	Scope artifacts.Scope
	Ref   artifacts.ArtifactRef
}

// ReadExactBatch reads immutable revisions in request order through the same
// blob adapter and transfer admission used by Read. It returns no partial result
// when a reference is missing or any payload fails integrity validation.
func (r *Repository) ReadExactBatch(ctx context.Context, requests []ExactReadRequest) ([]artifacts.ReadResult, error) {
	if len(requests) > artifacts.MaxExactReadBatchSize {
		return nil, blob.ErrTooLarge
	}
	if len(requests) == 0 {
		return []artifacts.ReadResult{}, nil
	}
	kinds, ids := make([]string, len(requests)), make([]string, len(requests))
	namespaces, names, revisions := make([]string, len(requests)), make([]string, len(requests)), make([]string, len(requests))
	for index, request := range requests {
		if err := artifacts.ValidateScope(request.Scope); err != nil {
			return nil, err
		}
		if err := artifacts.ValidateRef(request.Ref); err != nil {
			return nil, err
		}
		if request.Ref.Revision == nil {
			return nil, artifacts.ErrExactRevisionRequired
		}
		kinds[index], ids[index] = string(request.Scope.Kind()), request.Scope.ID()
		namespaces[index], names[index], revisions[index] = request.Ref.Namespace, request.Ref.Name, *request.Ref.Revision
	}
	ctx, releaseTransfer, err := r.AcquireTransfer(ctx)
	if err != nil {
		return nil, err
	}
	defer releaseTransfer()
	rows, err := r.db.Query(ctx, readExactBatchSQL, kinds, ids, namespaces, names, revisions, artifacts.MaxPayloadSize)
	if err != nil {
		return nil, fmt.Errorf("read exact artifact batch: %w", err)
	}
	results, objects, err := scanExactReadBatch(rows, requests)
	if err != nil {
		return nil, err
	}
	for index, object := range objects {
		data, err := r.runtime.Store.Read(ctx, object)
		if errors.Is(err, blob.ErrMissing) {
			removed, recheckErr := r.revisionRemoved(ctx, requests[index].Scope, requests[index].Ref, *results[index].Ref.Revision)
			if recheckErr != nil {
				return nil, recheckErr
			}
			if removed {
				return nil, artifacts.ErrArtifactNotFound
			}
		}
		if err != nil {
			return nil, err
		}
		results[index].Payload.Data = data
	}
	return results, nil
}

// Release the database connection before resolving filesystem payloads.
func scanExactReadBatch(rows pgx.Rows, requests []ExactReadRequest) ([]artifacts.ReadResult, []blob.Object, error) {
	defer rows.Close()
	results := make([]artifacts.ReadResult, 0, len(requests))
	objects := make([]blob.Object, 0, len(requests))
	for rows.Next() {
		var result artifacts.ReadResult
		var object blob.Object
		var objectKey *string
		var ordinal, totalBytes int64
		var revision string
		if err := rows.Scan(&ordinal, &revision, &result.Payload.MediaType,
			&object.Backend, &objectKey, &object.Inline, &object.Digest, &object.Size,
			&result.BindingCreatedAt, &result.RevisionCreatedAt, &totalBytes, &result.GitSource); err != nil {
			return nil, nil, fmt.Errorf("scan exact artifact batch: %w", err)
		}
		if totalBytes > artifacts.MaxPayloadSize {
			return nil, nil, blob.ErrTooLarge
		}
		if ordinal != int64(len(results)+1) {
			return nil, nil, artifacts.ErrArtifactNotFound
		}
		if ordinal > int64(len(requests)) || artifacts.ValidateMediaType(result.Payload.MediaType) != nil {
			return nil, nil, blob.ErrIntegrity
		}
		if objectKey != nil {
			object.Key = *objectKey
		}
		ref := requests[len(results)].Ref
		result.Ref = artifacts.ArtifactRef{Namespace: ref.Namespace, Name: ref.Name, Revision: &revision}
		results = append(results, result)
		objects = append(objects, object)
	}
	if err := rows.Err(); err != nil {
		return nil, nil, fmt.Errorf("iterate exact artifact batch: %w", err)
	}
	if len(results) != len(requests) {
		return nil, nil, artifacts.ErrArtifactNotFound
	}
	return results, objects, nil
}

// DescribeExact returns the exact descriptor of each of refs, at most
// MaxExactReadBatchSize exact revisions of scope (ErrPayloadTooLarge
// otherwise, as for ReadExactBatch), in request order, from one statement
// that reads no payload. A missing reference is ErrArtifactNotFound
// for the whole batch, and a stored descriptor that fails exact-artifact
// validation (media type or size) is ErrArtifactIntegrity.
func (r *Repository) DescribeExact(
	ctx context.Context, scope artifacts.Scope, refs []artifacts.ArtifactRef,
) ([]contracts.ExactArtifact, error) {
	return r.describeBindings(ctx, scope, refs, true)
}

func (r *Repository) ResolveBindings(ctx context.Context, scope artifacts.Scope, refs []artifacts.ArtifactRef) ([]contracts.ExactArtifact, error) {
	return r.describeBindings(ctx, scope, refs, false)
}

func (r *Repository) describeBindings(ctx context.Context, scope artifacts.Scope, refs []artifacts.ArtifactRef, exact bool) ([]contracts.ExactArtifact, error) {
	if len(refs) > artifacts.MaxExactReadBatchSize {
		return nil, blob.ErrTooLarge
	}
	if len(refs) == 0 {
		return []contracts.ExactArtifact{}, nil
	}
	if err := artifacts.ValidateScope(scope); err != nil {
		return nil, err
	}
	namespaces, names, revisions, err := bindingArguments(refs, exact)
	if err != nil {
		return nil, err
	}
	rows, err := r.db.Query(ctx, describeBindingsSQL, scope.Kind(), scope.ID(), namespaces, names, revisions)
	if err != nil {
		return nil, fmt.Errorf("describe artifact batch: %w", err)
	}
	defer rows.Close()
	result := make([]contracts.ExactArtifact, len(refs))
	var previous int64
	for rows.Next() {
		var ordinal int64
		var revision string
		var described contracts.ExactArtifact
		if err := rows.Scan(&ordinal, &revision, &described.MediaType, &described.SizeBytes, &described.Digest); err != nil {
			return nil, fmt.Errorf("scan artifact description: %w", err)
		}
		if ordinal <= previous || ordinal > int64(len(refs)) {
			return nil, blob.ErrIntegrity
		}
		if exact && ordinal != previous+1 {
			return nil, artifacts.ErrArtifactNotFound
		}
		ref := refs[ordinal-1]
		described.Ref = artifactExactRef(ref.Namespace, ref.Name, revision)
		if described.Validate() != nil || (ref.Revision != nil && !ref.SameExact(described.Ref)) {
			return nil, blob.ErrIntegrity
		}
		result[ordinal-1] = described
		previous = ordinal
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate artifact descriptions: %w", err)
	}
	if exact && previous != int64(len(refs)) {
		return nil, artifacts.ErrArtifactNotFound
	}
	return result, nil
}

func bindingArguments(refs []artifacts.ArtifactRef, exact bool) ([]string, []string, []*string, error) {
	namespaces, names, revisions := make([]string, len(refs)), make([]string, len(refs)), make([]*string, len(refs))
	for i, ref := range refs {
		if err := artifacts.ValidateRef(ref); err != nil {
			return nil, nil, nil, err
		}
		if exact && ref.Revision == nil {
			return nil, nil, nil, artifacts.ErrExactRevisionRequired
		}
		namespaces[i], names[i], revisions[i] = ref.Namespace, ref.Name, ref.Revision
	}
	return namespaces, names, revisions, nil
}

// RequireRevisions holds exact revisions through the caller's transaction.
// The returned prefix length locates a missing alias in the ordered input.
func (r *TxRepository) RequireRevisions(ctx context.Context, scope artifacts.Scope, refs []artifacts.ArtifactRef) (int, error) {
	if err := artifacts.ValidateScope(scope); err != nil {
		return 0, err
	}
	locked := 0
	for batch := range slices.Chunk(refs, artifacts.MaxExactReadBatchSize) {
		ns, names, revisions, err := bindingArguments(batch, true)
		if err != nil {
			return locked, err
		}
		rows, err := r.tx.Query(ctx, lockRevisionsSQL, scope.Kind(), scope.ID(), ns, names, revisions)
		if err != nil {
			return locked, fmt.Errorf("lock artifact revisions: %w", err)
		}
		ordinals, err := pgx.CollectRows(rows, pgx.RowTo[int64])
		if err != nil {
			return locked, fmt.Errorf("read locked revisions: %w", err)
		}
		for i := range batch {
			if i >= len(ordinals) || ordinals[i] != int64(i+1) {
				return locked, artifacts.ErrArtifactNotFound
			}
			locked++
		}
	}
	return locked, nil
}

// AnyBinding tests for orphaned members of a bounded publication without
// resolving a revision or reading content from an uncommitted group.
func (r *Repository) AnyBinding(ctx context.Context, scope artifacts.Scope, namespace string, names []string) (bool, error) {
	if err := artifacts.ValidateScope(scope); err != nil {
		return false, err
	}
	if err := artifacts.ValidateComponent(namespace); err != nil {
		return false, err
	}
	if len(names) > artifacts.MaxExactReadBatchSize {
		return false, blob.ErrTooLarge
	}
	for _, name := range names {
		if err := artifacts.ValidateComponent(name); err != nil {
			return false, err
		}
	}
	var found bool
	err := r.db.QueryRow(ctx, `SELECT EXISTS (SELECT FROM artifact_bindings
 WHERE scope_kind=$1 AND scope_id=$2 AND namespace=$3 AND name=ANY($4::text[]))`, scope.Kind(), scope.ID(), namespace, names).Scan(&found)
	return found, err
}
