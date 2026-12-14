package pgstore

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/json"

	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/jackc/pgx/v5"
)

type reportPage struct {
	Kind    string            `json:"kind" strictjson:"required"`
	Entries []json.RawMessage `json:"entries" strictjson:"required"`
}

func (s *ClaimStore) prepareReportPage(ctx context.Context, audit auditstore.Audit, p *reportProgress) error {
	if p.Pages >= reportPages {
		return errReportInvalid
	}
	page := reportPage{Kind: p.Phase, Entries: []json.RawMessage{}}
	switch p.Phase {
	case "tasks":
		tasks, err := NewQueryStore(s.db, s.storage).ListTasks(ctx, auditstore.ListTasksParams{OwnerID: audit.OwnerID, AuditID: audit.AuditID, AfterOrdinal: p.AfterTask, Limit: reportPageEntries})
		if err != nil {
			return err
		}
		for _, task := range tasks.Tasks {
			raw, err := json.Marshal(reportTask(task))
			if err != nil {
				return err
			}
			page.Entries = append(page.Entries, raw)
			p.AfterTask = task.Ordinal
		}
		if tasks.NextOrdinal == nil {
			p.Phase = "executions"
			p.AfterID = ""
		}
	case "executions":
		rows, err := s.db.Query(ctx, reportExecutionsSQL, audit.AuditID, p.AfterID)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var id string
			var raw json.RawMessage
			if err := rows.Scan(&id, &raw); err != nil {
				return err
			}
			if !contracts.ValidResourceID(id) || !json.Valid(raw) {
				return errReportInvalid
			}
			page.Entries = append(page.Entries, raw)
			p.AfterID = id
		}
		if err := rows.Err(); err != nil {
			return err
		}
		if len(page.Entries) < reportPageEntries {
			p.Phase = "findings"
			p.AfterID = ""
		}
	case "findings":
		rows, err := s.db.Query(ctx, reportFindingCandidatesSQL, audit.AuditID, p.AfterID)
		if err != nil {
			return err
		}
		defer rows.Close()
		for rows.Next() {
			var projection, retainedEvidence json.RawMessage
			finding, err := scanProjectFinding(rows, &projection, &retainedEvidence)
			if err != nil {
				return err
			}
			finding.Claim = &auditdomain.FindingReportProjection{}
			evidence := []contracts.ExactArtifact{}
			if len(projection) > auditdomain.MaximumDocumentBytes || strictjson.Decode(projection, finding.Claim) != nil ||
				strictjson.Decode(retainedEvidence, &evidence) != nil || auditstore.ValidateReportFindingEvidence(evidence) != nil {
				return errReportInvalid
			}
			raw, err := json.Marshal(auditstore.ReportFindingEntry{ProjectFinding: finding, Evidence: evidence})
			if err != nil {
				return err
			}
			page.Entries = append(page.Entries, raw)
			p.AfterID = finding.FindingID
			p.Findings++
		}
		if err := rows.Err(); err != nil {
			return err
		}
		// A byte-limited prefix can be shorter than 200. Only an empty probe
		// proves that the full membership was read.
		if len(page.Entries) == 0 {
			p.Phase = "publish"
		}
	default:
		return errReportInvalid
	}
	raw, err := json.Marshal(page)
	if err != nil {
		return err
	}
	if len(raw) > reportPageBytes || p.Bytes+len(raw) > reportMachineBytes || p.Findings > reportFindings {
		return errReportInvalid
	}
	if p.TotalPages == reportPages || len(raw) > reportMachineBytes-p.TotalBytes {
		return errReportBudget
	}
	var saved bool
	if err := s.db.QueryRow(ctx, saveReportPageSQL, audit.AuditID, p.AuditRevision, p.ProjectRevision, p.Pages, raw).Scan(&saved); err != nil {
		return err
	}
	if !saved {
		return errReportInvalid
	}
	p.Pages++
	p.Bytes += len(raw)
	p.TotalPages++
	p.TotalBytes += len(raw)
	return nil
}

func reportTask(task auditstore.Task) auditstore.ReportTaskEntry {
	return auditstore.ReportTaskEntry{Task: task.Document, Ordinal: task.Ordinal, Iteration: task.Iteration,
		Source: task.Source, State: task.State, Attempts: task.Attempts, LastExecution: task.LastExecution,
		Hypothesis: task.Hypothesis, Result: task.Result, Findings: task.Findings, Stop: task.Stop, Gap: task.GapCode}
}

// readReportPages verifies the complete build before loading evidence. It
// releases each result before issuing another query on the same connection.
func (s *ClaimStore) readReportPages(ctx context.Context, auditID string, p reportProgress) ([]reportPage, error) {
	const batch = 32
	pages := make([]reportPage, 0, p.Pages)
	remaining := p.Bytes
	phase := "tasks"
	for {
		limit := min(batch, p.Pages-len(pages)+1)
		rows, err := s.db.Query(ctx, reportPageBatchSQL, auditID, p.AuditRevision, p.ProjectRevision, len(pages), limit)
		if err != nil {
			return nil, err
		}
		var ordinal, size int
		var raw, digest []byte
		tag, err := pgx.ForEachRow(rows, []any{&ordinal, &raw, &size, &digest}, func() error {
			if ordinal != len(pages) || ordinal >= p.Pages || size != len(raw) || size > reportPageBytes || size > remaining {
				return errReportInvalid
			}
			sum := sha256.Sum256(raw)
			var page reportPage
			if !bytes.Equal(sum[:], digest) || strictjson.Decode(raw, &page) != nil || len(page.Entries) > reportPageEntries {
				return errReportInvalid
			}
			if page.Kind != phase {
				if len(pages) == 0 || !(phase == "tasks" && page.Kind == "executions" || phase == "executions" && page.Kind == "findings") {
					return errReportInvalid
				}
				phase = page.Kind
			}
			remaining -= size
			pages = append(pages, page)
			return nil
		})
		if err != nil {
			return nil, err
		}
		if tag.RowsAffected() < int64(limit) {
			break
		}
	}
	if len(pages) != p.Pages || remaining != 0 || phase != "findings" || len(pages[len(pages)-1].Entries) != 0 {
		return nil, errReportInvalid
	}
	return pages, nil
}
