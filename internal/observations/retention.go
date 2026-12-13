// Package observations retains exact Run materials for check and Project claims.
// The claim owner supplies authorized metadata and the transaction. It keeps
// its own receipts, interpretation, limits and correlation rules.
package observations

import (
	"context"
	"errors"
	"slices"
	"strings"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// ErrDuplicate indicates multiple selections of the same original revision.
var ErrDuplicate = errors.New("duplicate observation")

// Name identifies one exact Run revision, including when another revision
// has identical bytes. A Finding's content fingerprint has a different job.
func Name(runID string, ref contracts.ArtifactRef) string {
	return auditdomain.DeterministicID("source", runID, ref.Namespace, ref.Name, *ref.Revision)
}

// Retain returns frozen owner materials and original Run refs in selection
// order. Each owner gets an independent binding to the same immutable version.
// Only exact matching lineage may replay a binding.
func Retain(ctx context.Context, service *artifacts.Service, runID string, target artifacts.Scope, selected []contracts.ExactArtifact) ([]contracts.ExactArtifact, []contracts.ArtifactRef, error) {
	runScope, err := artifacts.RunScope(runID)
	if err != nil {
		return nil, nil, err
	}
	var namespace, kind string
	switch target.Kind() {
	case artifacts.ScopeProject:
		namespace, kind = artifactpolicy.FindingMaterialsNamespace, artifacts.LineageAuditImport
	case artifacts.ScopeAudit:
		namespace, kind = auditdomain.ArtifactNamespace(target.ID()), artifacts.LineageAuditOutput
	default:
		return nil, nil, artifacts.ErrInvalidScope
	}
	run, err := service.Scoped(runScope)
	if err != nil {
		return nil, nil, err
	}
	originals, err := originalRefs(ctx, run, selected)
	if err != nil {
		return nil, nil, err
	}
	saved := slices.Clone(selected)
	for i, ref := range originals {
		result, err := service.Fork(ctx, artifacts.Fork{
			Source: runScope, SourceRef: ref, Target: target,
			TargetRef: contracts.ArtifactRef{Namespace: namespace, Name: Name(runID, ref)},
			Kind:      kind, Frozen: true, Replay: true,
		})
		if err != nil {
			return nil, nil, err
		}
		if result.Size != selected[i].SizeBytes || result.MediaType != selected[i].MediaType {
			return nil, nil, blob.ErrIntegrity
		}
		saved[i].Ref = result.TargetRef
	}
	return saved, originals, nil
}

// Frozen selection aliases always point directly to the original within the
// same Run. A similarly named upload or Workflow input has no such authority.
func originalRefs(ctx context.Context, run artifacts.ScopedStore, selected []contracts.ExactArtifact) ([]contracts.ArtifactRef, error) {
	// An imported proposal can have no materials. New fact and check
	// submissions enforce their own nonempty selections before retention.
	if len(selected) > auditdomain.MaximumEvidencePerItem {
		return nil, artifacts.ErrInvalidName
	}
	refs := make([]contracts.ArtifactRef, len(selected))
	var names []string
	byName := map[string][]int{}
	for i, m := range selected {
		if m.Validate() != nil || !m.HasMetadata() {
			return nil, artifacts.ErrInvalidName
		}
		ref := m.Ref
		refs[i] = ref
		if ref.Namespace != "inputs" || !strings.HasPrefix(ref.Name, "selected-") {
			continue
		}
		if len(byName[ref.Name]) == 0 {
			names = append(names, ref.Name)
		}
		byName[ref.Name] = append(byName[ref.Name], i)
	}
	for batch := range slices.Chunk(names, artifacts.MaxExactReadBatchSize) {
		edges, err := run.LocalInputForks(ctx, batch)
		if err != nil {
			return nil, err
		}
		for _, edge := range edges {
			for _, i := range byName[edge.Target.Name] {
				if selected[i].Ref.SameExact(edge.Target) {
					refs[i] = edge.Source
				}
			}
		}
	}
	seen := make(map[[3]string]bool, len(refs))
	for _, ref := range refs {
		key := [3]string{ref.Namespace, ref.Name, *ref.Revision}
		if seen[key] {
			return nil, ErrDuplicate
		}
		seen[key] = true
	}
	return refs, nil
}
