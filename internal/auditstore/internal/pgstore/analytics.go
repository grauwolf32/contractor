package pgstore

import (
	"context"
	"encoding/json"
	"time"

	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/helpers/pagelimit"
)

func (s *QueryStore) ReviewAnalytics(ctx context.Context, p auditstore.AnalyticsQuery) (auditstore.ReviewAnalytics, error) {
	var v auditstore.ReviewAnalytics
	err := s.readAnalytics(ctx, reviewAnalyticsSQL, p, &v, &v.Continuation)
	return v, err
}

func (s *QueryStore) CheckEfficiency(ctx context.Context, p auditstore.AnalyticsQuery) (auditstore.CheckEfficiency, error) {
	var v auditstore.CheckEfficiency
	err := s.readAnalytics(ctx, checkEfficiencySQL, p, &v, &v.Continuation)
	return v, err
}

func (s *QueryStore) readAnalytics(ctx context.Context, sql string, p auditstore.AnalyticsQuery, dest any, next *auditstore.AnalyticsPosition) error {
	if p.OwnerID == "" || p.AsOf.IsZero() || (p.Days != 7 && p.Days != 30) || !pagelimit.ValidFetch(p.Limit) || p.Limit < 2 {
		return auditstore.ErrInvalid
	}
	ctx, cancel := context.WithTimeout(ctx, 10*time.Second)
	defer cancel()
	var raw []byte
	// The row immediately before the lookahead is the continuation boundary.
	err := s.db.QueryRow(ctx, sql, p.OwnerID, p.ProjectID, p.AsOf, p.Days, p.Group, p.Order, p.Facet, p.Value, p.BeforeScore, p.BeforeTie, p.Limit).Scan(&raw, &next.Score, &next.Tie)
	if err != nil {
		return err
	}
	return json.Unmarshal(raw, dest)
}
