package telemetry

import (
	"context"
	"fmt"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// AttemptMetrics retains only the public fields of one validated record.
type AttemptMetrics struct {
	Summary     Summary
	Diagnostics AttemptDiagnostics
}

// GetStageMetricsBatch loads optional read-model diagnostics in one query.
// Each record is decoded as strictly as it was validated on write; a missing
// record, or one that fails that decoding, is omitted individually, so Run
// detail stays best-effort without suppressing healthy siblings (RUN-R90).
func (r *Repository) GetStageMetricsBatch(ctx context.Context, ids []string) (map[string]AttemptMetrics, error) {
	result := make(map[string]AttemptMetrics, len(ids))
	for _, id := range ids {
		if err := requireText("stageExecutionID", id); err != nil {
			return nil, err
		}
	}
	if len(ids) == 0 {
		return result, nil
	}
	rows, err := r.db.Query(ctx, `SELECT stage_execution_id, metrics, summary
FROM stage_metrics WHERE stage_execution_id = ANY($1::text[])`, ids)
	if err != nil {
		return nil, fmt.Errorf("list StageMetrics: %w", err)
	}
	defer rows.Close()
	for rows.Next() {
		var id string
		var metrics, summary []byte
		if err := rows.Scan(&id, &metrics, &summary); err != nil {
			return nil, fmt.Errorf("scan StageMetrics: %w", err)
		}
		totals, err := decodeStoredSummary(summary)
		if err != nil {
			continue
		}
		stage, err := reporting.DecodeStoredStageMetrics(metrics)
		if err != nil {
			continue
		}
		result[id] = AttemptMetrics{Summary: totals, Diagnostics: ProjectAttemptDiagnostics(stage)}
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("iterate StageMetrics: %w", err)
	}
	return result, nil
}

// decodeStoredSummary decodes a stored Stage summary strictly: every member
// Summarize writes is present and every counter is non-negative (OBS-R112).
func decodeStoredSummary(data []byte) (Summary, error) {
	var summary Summary
	if err := strictjson.DecodeNonNull(data, &summary); err != nil {
		return Summary{}, err
	}
	if err := summary.Validate(); err != nil {
		return Summary{}, err
	}
	return summary, nil
}
