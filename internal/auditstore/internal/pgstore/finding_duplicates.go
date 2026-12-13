package pgstore

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// DuplicateReviewInputs retrieves only explicitly selected, owner-authorized rows.
func (s *QueryStore) DuplicateReviewInputs(ctx context.Context, owner, project string, selection []auditdomain.DuplicateReviewInput) ([]auditdomain.DuplicateReviewInput, error) {
	if len(selection) < 2 || len(selection) > auditdomain.MaximumDuplicateReviewFindings {
		return nil, auditstore.ErrInvalid
	}
	ids := make([]string, len(selection))
	expected := make(map[string]uint64, len(selection))
	for i, value := range selection {
		ids[i] = value.FindingID
		expected[value.FindingID] = value.Revision
	}
	rows, err := s.db.Query(ctx, duplicateReviewInputsSQL, owner, project, ids)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	result := make([]auditdomain.DuplicateReviewInput, 0, len(selection))
	for rows.Next() {
		var id string
		var revision uint64
		var raw []byte
		if err := rows.Scan(&id, &revision, &raw); err != nil {
			return nil, err
		}
		if revision != expected[id] {
			return nil, auditstore.ErrConflict
		}
		var value auditdomain.DuplicateReviewInput
		if err := strictjson.Decode(raw, &value); err != nil {
			return nil, err
		}
		if value.Validate() != nil || value.FindingID != id || value.Revision != revision {
			return nil, errors.New("invalid stored duplicate review input")
		}
		result = append(result, value)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	if len(result) != len(selection) {
		return nil, auditstore.ErrNotFound
	}
	return result, nil
}
