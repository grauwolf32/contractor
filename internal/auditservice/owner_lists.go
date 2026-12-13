package auditservice

import (
	"context"

	"github.com/grauwolf32/contractor/internal/auditstore"
)

// ListOwnerFindings examines one owner-scoped window of canonical Project
// summaries. It never hydrates source history or depends on Audit execution.
func (s *Service) ListOwnerFindings(ctx context.Context, params auditstore.OwnerFindingListParams) (auditstore.FindingWindow, error) {
	rows, err := s.reads().ListOwnerFindings(ctx, params)
	if err != nil {
		return auditstore.FindingWindow{}, err
	}
	return rows, nil
}

func (s *Service) CheckEfficiency(ctx context.Context, p auditstore.AnalyticsQuery) (auditstore.CheckEfficiency, error) {
	return s.reads().CheckEfficiency(ctx, p)
}

func (s *Service) ReviewAnalytics(ctx context.Context, p auditstore.AnalyticsQuery) (auditstore.ReviewAnalytics, error) {
	return s.reads().ReviewAnalytics(ctx, p)
}
