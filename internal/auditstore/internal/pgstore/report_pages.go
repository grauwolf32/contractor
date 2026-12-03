package pgstore

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type reportPage struct {
	Kind    string            `json:"kind" strictjson:"required"`
	Entries []json.RawMessage `json:"entries" strictjson:"required"`
}

func (s *ClaimStore) prepareReportPage(ctx context.Context, audit auditstore.Audit, p *reportProgress, service *artifacts.Service) error {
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
			var projection json.RawMessage
			finding, err := scanProjectFinding(rows, &projection)
			if err != nil {
				return err
			}
			finding.Claim = &auditdomain.FindingReportProjection{}
			if len(projection) > auditdomain.MaximumDocumentBytes || strictjson.Decode(projection, finding.Claim) != nil {
				return errReportInvalid
			}
			raw, err := json.Marshal(finding)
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
	scope, err := artifacts.ProjectScope(audit.ProjectID)
	if err != nil {
		return err
	}
	_, err = service.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: auditdomain.ArtifactNamespace(audit.AuditID), Name: reportName(*p, fmt.Sprintf("page-%06d.json", p.Pages))}, artifacts.Payload{MediaType: "application/json", Data: raw})
	if err != nil {
		return err
	}
	p.Pages++
	p.Bytes += len(raw)
	p.TotalPages++
	p.TotalBytes += len(raw)
	return nil
}

// reportTask projects the existing retained Task contract. It does not derive
// a security verdict from technical completion or interpret provider payloads.
type reportTaskEntry struct {
	Task          auditcontract.Task                 `json:"task" strictjson:"required"`
	Ordinal       int                                `json:"ordinal" strictjson:"required"`
	Iteration     int                                `json:"iteration" strictjson:"required"`
	Source        auditstore.TaskSource              `json:"source" strictjson:"required"`
	State         auditstore.TaskState               `json:"state" strictjson:"required"`
	Attempts      int                                `json:"attempts" strictjson:"required"`
	LastExecution *string                            `json:"lastExecutionId" strictjson:"required,nullable"`
	Hypothesis    *auditcontract.Hypothesis          `json:"hypothesis" strictjson:"required,nullable"`
	Result        *auditcontract.Material            `json:"result" strictjson:"required,nullable"`
	Findings      *auditstore.CanonicalFindingResult `json:"findings" strictjson:"required,nullable"`
	Stop          *auditcontract.TaskStop            `json:"stop" strictjson:"required,nullable"`
	Gap           *string                            `json:"gapCode" strictjson:"required,nullable"`
}

func reportTask(task auditstore.Task) reportTaskEntry {
	return reportTaskEntry{Task: task.Document, Ordinal: task.Ordinal, Iteration: task.Iteration,
		Source: task.Source, State: task.State, Attempts: task.Attempts, LastExecution: task.LastExecution,
		Hypothesis: task.Hypothesis, Result: task.Result, Findings: task.Findings, Stop: task.Stop, Gap: task.GapCode}
}
