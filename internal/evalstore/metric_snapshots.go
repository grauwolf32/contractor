package evalstore

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/grauwolf32/contractor/internal/contracts/reporting"
	"github.com/grauwolf32/contractor/internal/evaldomain"
)

// MetricSnapshot projects only counters/completeness. It excludes prompts,
// tool arguments, errors and physical artifact locations.
type MetricSnapshot struct {
	RunID            string
	StageExecutionID string
	Document         json.RawMessage
	ExpectedWorkers  int
	PlannerStarted   bool
}

// MetricReport is one report of the stage metrics projection that
// MetricSnapshots reads (metricSnapshotsQuery): the report's completeness
// flags and its metrics, whose optional counters stay absent instead of
// becoming telemetry's display-summary zeros.
type MetricReport struct {
	Complete  bool                       `json:"complete" strictjson:"required"`
	Truncated bool                       `json:"truncated" strictjson:"required"`
	Metrics   reporting.ExecutionMetrics `json:"metrics" strictjson:"required"`
}

// MetricProjection is the whole projection of one StageMetrics document. Every
// member it names is always written; the Planner is null for a Stage without
// a Planner report.
type MetricProjection struct {
	Planner *MetricReport            `json:"planner" strictjson:"required,nullable"`
	Workers map[string]MetricReport  `json:"workers" strictjson:"required"`
	Runtime map[string]runtimeStatus `json:"runtime" strictjson:"required"`
}

type runtimeStatus = struct {
	Complete bool `json:"complete" strictjson:"required"`
}

// ErrStoredMetrics marks a stored StageMetrics document that fails the
// rules its reports were validated against on write (OBS-R110, OBS-R111): a
// data-integrity failure of the member's collection, never a missing counter.
var ErrStoredMetrics = errors.New("stored StageMetrics violate their contract")

func projectMetrics(stage reporting.StageMetrics) ([]byte, error) {
	project := func(report reporting.ExecutionReport) MetricReport {
		return MetricReport{Complete: report.Complete, Truncated: report.Truncated, Metrics: report.Metrics}
	}
	out := MetricProjection{Workers: make(map[string]MetricReport, len(stage.Workers)), Runtime: make(map[string]runtimeStatus, len(stage.Runtime))}
	if stage.Planner != nil {
		planner := project(*stage.Planner)
		out.Planner = &planner
	}
	for name, report := range stage.Workers {
		out.Workers[name] = project(report)
	}
	for name, report := range stage.Runtime {
		out.Runtime[name] = runtimeStatus{Complete: report.Complete}
	}
	return json.Marshal(out)
}

// The caller supplies the Run IDs from its authoritative member inventory.
// Ownership is checked again here. One extra row exposes truncation explicitly.
func (s *Store) MetricSnapshots(ctx context.Context, owner string, runs []string) ([]MetricSnapshot, error) {
	if len(runs) > evaldomain.MaxInventoryExecutions {
		return nil, evaldomain.Failure("eval_limit_exceeded")
	}
	rows, err := s.db.Query(ctx, metricSnapshotsQuery, runs, owner, evaldomain.MaxMetricSnapshots+1)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	snapshots := []MetricSnapshot{}
	remaining := evaldomain.MaxCollectionBytes
	for rows.Next() {
		var item MetricSnapshot
		var raw []byte
		if err = rows.Scan(&item.RunID, &item.StageExecutionID, &raw, &item.PlannerStarted, &item.ExpectedWorkers); err != nil {
			return nil, err
		}
		if raw != nil && len(snapshots) < evaldomain.MaxMetricSnapshots && remaining > 0 {
			stage, err := reporting.DecodeStoredStageMetrics(raw)
			if err != nil {
				return nil, fmt.Errorf("%w: Stage execution %s: %w", ErrStoredMetrics, item.StageExecutionID, err)
			}
			document, err := projectMetrics(stage)
			if err != nil {
				return nil, err
			}
			remaining -= len(document)
			if remaining >= 0 && len(document) <= evaldomain.MaxDocumentBytes {
				item.Document = document
			}
		}
		snapshots = append(snapshots, item)
	}
	return snapshots, rows.Err()
}
