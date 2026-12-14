package findingintake

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/grauwolf32/contractor/internal/findingexport"
	"github.com/grauwolf32/contractor/internal/findingexport/sarif"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/jackc/pgx/v5"
)

// readExportPublication verifies the exact group before any part is returned.
// The normalized request and response data live in the captured documents.
func (p *CollectionPublisher) readExportPublication(ctx context.Context, tx pgx.Tx, scope artifacts.Scope, auditID, id, requestDigest string) (PublishedExport, map[string]artifacts.ReadResult, bool, error) {
	fail := func(err error) (PublishedExport, map[string]artifacts.ReadResult, bool, error) {
		return PublishedExport{}, nil, false, err
	}
	repository := p.storage.Repository(tx)
	links := querystore.New(tx, p.storage)
	parts := [3]string{"export-snapshot", "export", "export-diagnostics"}
	var descriptors [3]ExactArtifact
	requests := make([]artifactpostgres.ExactReadRequest, 0, len(parts))
	for i, part := range parts {
		expected := exportRef(auditID, id, part)
		link, err := links.GetArtifactLink(ctx, auditID, auditstore.FindingExportPrefix+expected.Name)
		if errors.Is(err, auditstore.ErrNotFound) {
			continue
		}
		if err != nil {
			return fail(err)
		}
		exact := link.Artifact
		maximum := int64(findingexport.MaxBytes)
		if part == "export-diagnostics" {
			maximum = findingexport.MaxDiagnosticsBytes
		}
		if link.Scope != artifacts.ScopeAudit || exact.Ref.Namespace != expected.Namespace || exact.Ref.Name != expected.Name || exact.Ref.ValidateExact() != nil || exact.MediaType != "application/json" || exact.SizeBytes <= 0 || exact.SizeBytes > maximum || !contentdigest.Valid(exact.Digest) {
			return fail(blob.ErrIntegrity)
		}
		metadata, err := repository.Metadata(ctx, scope, exact.Ref)
		if errors.Is(err, artifacts.ErrArtifactNotFound) {
			return fail(blob.ErrIntegrity)
		}
		if err != nil {
			return fail(err)
		}
		if !metadata.Frozen || !metadata.Current || exact.Verify(metadata.Exact()) != nil {
			return fail(blob.ErrIntegrity)
		}
		descriptors[i] = exact
		requests = append(requests, artifactpostgres.ExactReadRequest{Scope: scope, Ref: exact.Ref})
	}
	if len(requests) == 0 {
		// Probe presence only. Orphan files may never seed a replacement
		// publication, even when their bytes happen to match today's output.
		names := make([]string, len(parts))
		for i, part := range parts {
			names[i] = exportRef(auditID, id, part).Name
		}
		orphan, err := repository.AnyBinding(ctx, scope, exportRef(auditID, id, parts[0]).Namespace, names)
		if err != nil {
			return fail(err)
		}
		if orphan {
			return fail(blob.ErrIntegrity)
		}
		return PublishedExport{}, nil, false, nil
	}
	if len(requests) != len(parts) {
		return fail(blob.ErrIntegrity)
	}
	reads, err := repository.ReadExactBatch(ctx, requests)
	if err != nil {
		return fail(err)
	}
	contents := make(map[string]artifacts.ReadResult, len(parts))
	for i, value := range reads {
		exact := descriptors[i]
		if int64(len(value.Payload.Data)) != exact.SizeBytes || value.Payload.MediaType != exact.MediaType || contentdigest.Bytes(value.Payload.Data) != exact.Digest {
			return fail(blob.ErrIntegrity)
		}
		contents[parts[i]] = value
	}
	snapshot, err := findingexport.DecodeSnapshot(contents["export-snapshot"].Payload.Data)
	if err != nil || snapshot.AuditID != auditID || exportID(auditID, snapshot.Request.ClientKey) != id {
		return fail(blob.ErrIntegrity)
	}
	count, err := sarif.ResultCount(contents["export"].Payload.Data, snapshot, descriptors[0].Digest)
	if err != nil {
		return fail(blob.ErrIntegrity)
	}
	diagnostics, err := findingexport.DecodeDiagnostics(contents["export-diagnostics"].Payload.Data)
	if err != nil || diagnostics.AuditID != auditID {
		return fail(blob.ErrIntegrity)
	}
	selected := make(map[string]bool, len(snapshot.Results))
	for _, r := range snapshot.Results {
		selected[r.FindingID] = true
	}
	for _, d := range diagnostics.Items {
		if !selected[d.FindingID] {
			return fail(blob.ErrIntegrity)
		}
	}
	if requestDigest != "" && requestDigest != snapshot.RequestDigest {
		return fail(ErrCollectionKeyConflict)
	}
	result := PublishedExport{ExportID: id, Snapshot: descriptors[0], Artifact: descriptors[1], Diagnostics: descriptors[2], SnapshotAt: snapshot.SnapshotAt,
		SelectedCount: len(snapshot.Results), ResultCount: count, WarningCount: len(diagnostics.Items), Replayed: true}
	return result, contents, true, nil
}
