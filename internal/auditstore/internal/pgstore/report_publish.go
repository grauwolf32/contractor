package pgstore

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

func (s *ClaimStore) publishReport(ctx context.Context, claim auditstore.ControllerClaim, audit auditstore.Audit, p reportProgress, service *artifacts.Service) error {
	project, err := service.Project(audit.ProjectID)
	if err != nil {
		return err
	}
	tasks, executions := []json.RawMessage{}, []json.RawMessage{}
	findings := map[string][]json.RawMessage{}
	for _, state := range []string{"unreviewed", "confirmed", "proposed", "rejected", "duplicate", "needs-evidence"} {
		findings[state] = []json.RawMessage{}
	}
	used, gaps, attempts := 0, 0, 0
	for index := 0; index < p.Pages; index++ {
		ref := contracts.ArtifactRef{Namespace: auditdomain.ArtifactNamespace(audit.AuditID), Name: reportName(p, fmt.Sprintf("page-%06d.json", index))}
		metadata, err := project.Metadata(ctx, ref)
		if err != nil {
			return err
		}
		if !metadata.Frozen || metadata.MediaType != "application/json" || metadata.Exact().SizeBytes > reportPageBytes {
			return errReportInvalid
		}
		read, err := project.ReadExact(ctx, metadata.Exact())
		if err != nil {
			return err
		}
		used += len(read.Payload.Data)
		if used > reportMachineBytes {
			return errReportInvalid
		}
		var page reportPage
		if strictjson.Decode(read.Payload.Data, &page) != nil || len(page.Entries) > reportPageEntries {
			return errReportInvalid
		}
		switch page.Kind {
		case "tasks":
			for _, entry := range page.Entries {
				var task reportTaskEntry
				if strictjson.Decode(entry, &task) != nil || task.Task.AuditID != audit.AuditID || task.State != auditstore.TaskSettled {
					return errReportInvalid
				}
				if task.Gap != nil {
					gaps++
				}
				attempts += task.Attempts
			}
			tasks = append(tasks, page.Entries...)
		case "executions":
			executions = append(executions, page.Entries...)
		case "findings":
			for _, entry := range page.Entries {
				var finding auditstore.ProjectFinding
				if strictjson.Decode(entry, &finding) != nil || finding.Validate() != nil || finding.Claim == nil {
					return errReportInvalid
				}
				state := "unreviewed"
				if finding.State != nil {
					state = string(*finding.State)
				}
				if _, ok := findings[state]; !ok {
					return errReportInvalid
				}
				findings[state] = append(findings[state], entry)
			}
		default:
			return errReportInvalid
		}
	}
	if used != p.Bytes || len(tasks) != audit.TaskCount {
		return errReportInvalid
	}
	count := 0
	for _, items := range findings {
		count += len(items)
	}
	if count != p.Findings {
		return errReportInvalid
	}
	machine, err := json.Marshal(map[string]any{
		"schema": auditstore.ReportSchema, "auditId": audit.AuditID, "projectId": audit.ProjectID,
		"generatedFrom": map[string]any{"auditRevision": p.AuditRevision, "projectFindingRevision": p.ProjectRevision, "auditUpdatedAt": audit.UpdatedAt},
		"baseline":      audit.BaselineSnapshot, "profile": audit.Profile, "limits": audit.Limits, "stopReason": audit.StopReason,
		"progress": map[string]int{"tasks": len(tasks), "tasksWithTechnicalGap": gaps, "attempts": attempts, "findings": count},
		"tasks":    tasks, "executions": executions, "findings": findings,
		"limitations": []string{"Technical completion is not a security verdict or a compliance claim.", "Task results retain their exact evidence and semantic limitations; unresolved evidence does not become a successful check.", "Findings are the captured Project assessment and first accepted proposal; later edits do not change this report."},
	})
	if err != nil {
		return err
	}
	summary := []byte(fmt.Sprintf("# Audit report\n\nAudit `%s` in Project `%s`.\n\n## Work\n\n| Measure | Count |\n| --- | ---: |\n| Settled Tasks | %d |\n| Tasks with a technical gap | %d |\n| Attempts | %d |\n\n## Findings\n\n| Assessment | Count |\n| --- | ---: |\n| Unreviewed | %d |\n| Confirmed | %d |\n| Proposed | %d |\n| Rejected | %d |\n| Duplicate | %d |\n| Needs evidence | %d |\n\n## Limits and provenance\n\nThis report captures Audit revision %d and Project Finding revision %d. The JSON report contains the pinned baseline, limits, Task result references, attempt provenance and Finding projections. Technical completion is not a security verdict or a compliance claim. Unresolved evidence and later owner edits do not change these exact bytes.\n", audit.AuditID, audit.ProjectID, len(tasks), gaps, attempts, len(findings["unreviewed"]), len(findings["confirmed"]), len(findings["proposed"]), len(findings["rejected"]), len(findings["duplicate"]), len(findings["needs-evidence"]), p.AuditRevision, p.ProjectRevision))
	if len(machine) > reportMachineBytes || len(summary) > auditstore.MaxSummaryBytes {
		return errReportInvalid
	}
	scope, err := artifacts.ProjectScope(audit.ProjectID)
	if err != nil {
		return err
	}
	provenance, _ := json.Marshal(map[string]any{"auditRevision": p.AuditRevision, "projectFindingRevision": p.ProjectRevision})
	for _, part := range []struct {
		key, name, media string
		data             []byte
	}{
		{auditstore.ReportMachineLogicalKey, "report.json", "application/json", machine},
		{auditstore.ReportSummaryLogicalKey, "report.md", "text/markdown", summary},
	} {
		written, err := service.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: auditdomain.ArtifactNamespace(audit.AuditID), Name: reportName(p, part.name)}, artifacts.Payload{MediaType: part.media, Data: part.data})
		if err != nil {
			return err
		}
		exact := contracts.ExactContent(written.Ref, written.MediaType, part.data)
		raw, _ := json.Marshal(exact.Ref)
		if _, err = s.db.Exec(ctx, reportLinkSQL, audit.AuditID, part.key, raw, exact.Digest, exact.MediaType, exact.SizeBytes, provenance); err != nil {
			return err
		}
	}
	_, err = s.TransitionClaimed(ctx, auditstore.ClaimedTransitionParams{Claim: claim, ExpectedRevision: audit.Revision, ExpectedState: auditstore.AuditFinalizing, TargetState: auditstore.AuditCompleted, Reason: audit.StopReason})
	return err
}
