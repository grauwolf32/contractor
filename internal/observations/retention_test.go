package observations

import (
	"context"
	"errors"
	"fmt"
	"testing"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
)

type inputLineage struct {
	artifacts.Repository
	calls         int
	metadataCalls int
	mutable       string
	edges         map[string]artifacts.LineageEdge
}

func (r *inputLineage) DescribeForkSources(ctx context.Context, scope artifacts.Scope, ns string, names []string, kind string, optional bool) ([]artifacts.LineageEdge, error) {
	r.calls++
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if err := artifacts.ValidateForkRevisionSelection(scope, ns, names, kind); err != nil {
		return nil, err
	}
	if scope.Kind() != artifacts.ScopeRun || ns != "inputs" || kind != artifacts.LineageInputFork || !optional {
		return nil, artifacts.ErrInvalidScope
	}
	var result []artifacts.LineageEdge
	for _, name := range names {
		if edge, ok := r.edges[name]; ok {
			result = append(result, edge)
		}
	}
	return result, nil
}

func (r *inputLineage) ExactMetadata(ctx context.Context, scope artifacts.Scope, refs []contracts.ArtifactRef) ([]*artifacts.Metadata, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if scope.Kind() != artifacts.ScopeRun || len(refs) > artifacts.MaxExactReadBatchSize {
		return nil, artifacts.ErrInvalidScope
	}
	r.metadataCalls++
	out := make([]*artifacts.Metadata, len(refs))
	for i, ref := range refs {
		out[i] = &artifacts.Metadata{Ref: ref, Frozen: ref.Name != r.mutable, Current: true}
	}
	return out, nil
}

func TestOriginalRefsBoundAndVerifyLocalLineage(t *testing.T) {
	repo := &inputLineage{edges: make(map[string]artifacts.LineageEdge)}
	run, _ := artifacts.NewService(repo).Run("run")
	originalRevision, aliasRevision := "original", "alias"
	m := make([]contracts.ExactArtifact, auditdomain.MaximumEvidencePerItem)
	for i := range m {
		name := fmt.Sprintf("selected-%064x", i)
		m[i] = contracts.ExactArtifact{Ref: contracts.ArtifactRef{Namespace: "inputs", Name: name, Revision: &aliasRevision}, MediaType: "text/plain", Digest: auditdomain.DigestBytes(nil)}
		edge := artifacts.LineageEdge{Kind: artifacts.LineageInputFork, SourceScope: artifacts.ScopeRun, SourceScopeID: "run", Source: contracts.ArtifactRef{Namespace: "worker", Name: fmt.Sprintf("document-%d", i), Revision: &originalRevision}, Target: m[i].Ref, TargetScope: artifacts.ScopeRun, TargetScopeID: "run"}
		switch i {
		case 0:
			continue // A matching name alone cannot make an alias.
		case 1:
			edge.SourceScopeID = "other"
		case 2:
			edge.SourceScope = artifacts.ScopeProject
		case 3:
			edge.Target.Revision = &originalRevision
		case 4:
			repo.mutable = name
		}
		repo.edges[name] = edge
	}
	refs, err := originalRefs(t.Context(), run, m)
	if err != nil || len(refs) != len(m) || repo.metadataCalls != repo.calls || repo.calls != (len(m)+artifacts.MaxExactReadBatchSize-1)/artifacts.MaxExactReadBatchSize {
		t.Fatalf("refs=%d reads=%d err=%v", len(refs), repo.calls, err)
	}
	for i, item := range m {
		expected := item.Ref
		if i >= 5 {
			expected = repo.edges[item.Ref.Name].Source
		}
		if !refs[i].SameExact(expected) {
			t.Fatalf("unexpected source %d: %+v", i, refs[i])
		}
	}
	before := repo.calls
	if _, err := originalRefs(t.Context(), run, append(m, m[0])); !errors.Is(err, artifacts.ErrInvalidName) || repo.calls != before {
		t.Fatalf("over-limit selection read storage: %v", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := originalRefs(ctx, run, m); !errors.Is(err, context.Canceled) {
		t.Fatalf("lost cancellation: %v", err)
	}
}
