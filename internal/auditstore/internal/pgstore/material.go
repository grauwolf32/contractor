package pgstore

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/jackc/pgx/v5"
)

// Resolve only when an ordinary accepted output occurs, once per page or
// mutation. Missing authority keeps the bytes readable but never publishable.
type materialPolicy struct {
	audit    auditstore.Audit
	resolved bool
	pinned   auditprofile.PinnedProgram
}

type materialOrigin struct{ role, logical, slot string }

func (p *materialPolicy) permits(o materialOrigin, media string) bool {
	if o.role == "" || o.logical == "" || o.slot == "" {
		return false
	}
	if !p.resolved {
		p.resolved = true
		program, err := auditprofile.DecodePinnedProgram(p.audit.ProfileSnapshot)
		if err != nil || program.Ref.Name != p.audit.Profile.Name || program.Ref.Version != p.audit.Profile.Version || program.Ref.Digest != p.audit.Profile.Digest {
			return false
		}
		p.pinned = program
	}
	output := p.pinned.Workflows[o.role].Outputs[o.slot]
	return p.pinned.Program.Workflows[o.role].Outputs[o.logical] == o.slot && output.IsProjectMaterial() && contracts.AcceptsMediaType(output.MediaTypes, media)
}

// Material returns only an accepted, eligible source under the locked Audit.
func (s *QueryStore) Material(ctx context.Context, audit auditstore.Audit, key string, ref contracts.ArtifactRef) (auditstore.ExactArtifact, error) {
	if validateID("auditID", audit.AuditID) != nil || ref.ValidateExact() != nil || key == "" || len(key) > auditstore.MaxArtifactLogicalKeyBytes {
		return auditstore.ExactArtifact{}, auditstore.ErrInvalid
	}
	result := auditstore.ExactArtifact{Ref: ref.Clone()}
	var origin materialOrigin
	err := s.db.QueryRow(ctx, materialSQL, audit.AuditID, key, ref.Namespace, ref.Name, *ref.Revision).Scan(&result.Digest, &result.MediaType, &result.SizeBytes, &origin.role, &origin.logical, &origin.slot)
	policy := materialPolicy{audit: audit}
	if errors.Is(err, pgx.ErrNoRows) || err == nil && !policy.permits(origin, result.MediaType) {
		return auditstore.ExactArtifact{}, auditstore.ErrNotFound
	}
	if err != nil {
		return auditstore.ExactArtifact{}, err
	}
	if result.Validate() != nil {
		return auditstore.ExactArtifact{}, auditstore.ErrInvalid
	}
	return result, nil
}
