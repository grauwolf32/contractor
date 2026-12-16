package postgres

import (
	"context"
	"slices"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
)

// Material categories follow contractor_material_rank, checked with the UI fixture.
var directoryKinds = []string{"source", "api", "engagement", "architecture", "docs", "diffs", "other"}

type MaterialEntry struct{ Namespace, Name, Revision, Category string }

func (r *Repository) MaterialDirectory(ctx context.Context, project, query, kind, revision string, limit int) ([]MaterialEntry, error) {
	rank := slices.Index(directoryKinds, kind)
	if project == "" || (kind != "" && rank < 0) || limit < 1 || limit > 100 {
		return nil, artifacts.ErrInvalidScope
	}
	hidden := append(artifactpolicy.ModelHiddenNamespaces(), artifactpolicy.FindingHistoryNamespace, artifactpolicy.FindingMaterialsNamespace, artifactpolicy.FindingProposalNamespace, artifactpolicy.HTTPExchangeNamespace)
	rows, err := r.db.Query(ctx, materialDirectorySQL, project, hidden, artifactpolicy.ModelNamePrefixExemptNamespaces(), artifactpolicy.ModelHiddenNamePrefixes(), query, rank, revision, limit)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var result []MaterialEntry
	for rows.Next() {
		var m MaterialEntry
		var n int
		if err := rows.Scan(&m.Namespace, &m.Name, &m.Revision, &n); err != nil {
			return nil, err
		}
		if n < 0 || n >= len(directoryKinds) || artifactpolicy.IsModelHiddenBinding(m.Namespace, m.Name) {
			return nil, artifacts.ErrInvalidScope
		}
		m.Category = directoryKinds[n]
		result = append(result, m)
	}
	return result, rows.Err()
}
