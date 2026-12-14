package auditstore

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// ReportSections is the ordered set of assessment sections in report.v3.
func ReportSections() [6]string {
	return [6]string{"unreviewed", "confirmed", "proposed", "rejected", "duplicate", "needs-evidence"}
}

type progressCounts struct {
	Tasks    int `json:"tasks" strictjson:"required"`
	Gaps     int `json:"tasksWithTechnicalGap" strictjson:"required"`
	Attempts int `json:"attempts" strictjson:"required"`
	Findings int `json:"findings" strictjson:"required"`
}

type exportedReport struct {
	Schema    string `json:"schema" strictjson:"required"`
	AuditID   string `json:"auditId" strictjson:"required"`
	ProjectID string `json:"projectId" strictjson:"required"`
	Generated struct {
		Revision        uint64    `json:"auditRevision" strictjson:"required"`
		FindingRevision uint64    `json:"projectFindingRevision" strictjson:"required"`
		Updated         time.Time `json:"auditUpdatedAt" strictjson:"required"`
	} `json:"generatedFrom" strictjson:"required"`
	Baseline    map[string]json.RawMessage   `json:"baseline" strictjson:"required"`
	Profile     ProfileIdentity              `json:"profile" strictjson:"required"`
	Limits      Limits                       `json:"limits" strictjson:"required"`
	Stop        *StopReason                  `json:"stopReason" strictjson:"required,nullable"`
	Progress    progressCounts               `json:"progress" strictjson:"required"`
	Tasks       []json.RawMessage            `json:"tasks" strictjson:"required"`
	Executions  []json.RawMessage            `json:"executions" strictjson:"required"`
	Findings    map[string][]json.RawMessage `json:"findings" strictjson:"required"`
	Limitations []string                     `json:"limitations" strictjson:"required"`
}

type reportSummary struct {
	GapCodes    map[string]int  `json:"technicalGaps"`
	Limits      Limits          `json:"limits"`
	ID          string          `json:"auditId"`
	Project     string          `json:"projectId"`
	Profile     ProfileIdentity `json:"profile"`
	Baseline    string          `json:"baselineDigest"`
	Counts      progressCounts  `json:"progress"`
	States      map[string]int  `json:"states"`
	Stop        *StopReason     `json:"stopReason"`
	Limitations []string        `json:"limitations"`
}

func summarizeExport(ctx context.Context, data []byte) (reportSummary, error) {
	var r exportedReport
	var result reportSummary
	bad := contracts.Invalidf("invalid Audit report export")
	if len(data) > MaxReportMachineBytes || strictjson.Decode(data, &r) != nil || r.Schema != ReportSchema ||
		!contracts.ValidResourceID(r.AuditID) || !contracts.ValidResourceID(r.ProjectID) ||
		r.Generated.Revision == 0 || r.Generated.Updated.IsZero() || len(r.Baseline) == 0 ||
		r.Profile.Name == "" || r.Profile.Version == "" || !contentdigest.Valid(r.Profile.Digest) ||
		r.Limits.Validate() != nil || len(r.Findings) != len(ReportSections()) {
		return result, bad
	}
	gaps := map[string]int{}
	counts := progressCounts{Tasks: len(r.Tasks)}
	for _, raw := range r.Tasks {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		var task ReportTaskEntry
		if strictjson.Decode(raw, &task) != nil || task.Task.AuditID != r.AuditID || task.State != TaskSettled || task.Attempts < 0 || task.Attempts > r.Limits.MaxItemRunAttempts {
			return result, bad
		}
		if task.Gap != nil {
			counts.Gaps++
			gaps[*task.Gap]++
		}
		counts.Attempts += task.Attempts
	}
	for _, exec := range r.Executions {
		if !ValidReportExecution(exec) {
			return result, bad
		}
	}
	states := map[string]int{}
	ids := map[string]bool{}
	for _, state := range ReportSections() {
		rows := r.Findings[state]
		if rows == nil {
			return result, bad
		}
		states[state] = len(rows)
		counts.Findings += len(rows)
		for _, raw := range rows {
			if err := ctx.Err(); err != nil {
				return result, err
			}
			var f ReportFindingEntry
			if strictjson.Decode(raw, &f) != nil || f.Validate() != nil || f.Claim == nil || f.ProjectID != r.ProjectID || ids[f.FindingID] {
				return result, bad
			}
			actual := "unreviewed"
			if f.State != nil {
				actual = string(*f.State)
			}
			if state != actual {
				return result, bad
			}
			ids[f.FindingID] = true
		}
	}
	if counts != r.Progress {
		return result, bad
	}
	digest, err := contentdigest.CanonicalJSON(r.Baseline)
	if err != nil {
		return result, bad
	}
	return reportSummary{ID: r.AuditID, Project: r.ProjectID, Profile: r.Profile, Baseline: digest, Counts: counts, States: states, Stop: r.Stop, Limitations: r.Limitations, Limits: r.Limits, GapCodes: gaps}, nil
}

// CompareReports only reads supplied exports. Neither the claimed identity nor
// any embedded artifact reference authorizes a live lookup.
func CompareReports(ctx context.Context, before, after []byte) ([]byte, []byte, error) {
	a, err := summarizeExport(ctx, before)
	if err != nil {
		return nil, nil, err
	}
	b, err := summarizeExport(ctx, after)
	if err != nil {
		return nil, nil, err
	}
	if a.Project != b.Project {
		return nil, nil, contracts.Invalidf("different report projects")
	}
	same := a.Profile == b.Profile && a.Baseline == b.Baseline
	delta := map[string]int{}
	var md strings.Builder
	fmt.Fprintf(&md, "# Audit report comparison\n\n%s → %s\n\nSame baseline and profile: %t. Counts describe technical progress only.\n\n| Measure | Before | After | Change |\n|---|---:|---:|---:|\n", a.ID, b.ID, same)
	metric := func(name string, x, y int) {
		delta[name] = y - x
		fmt.Fprintf(&md, "| %s | %d | %d | %+d |\n", name, x, y, y-x)
	}
	metric("tasks", a.Counts.Tasks, b.Counts.Tasks)
	metric("tasksWithTechnicalGap", a.Counts.Gaps, b.Counts.Gaps)
	metric("attempts", a.Counts.Attempts, b.Counts.Attempts)
	metric("findings", a.Counts.Findings, b.Counts.Findings)
	for _, key := range ReportSections() {
		metric(key, a.States[key], b.States[key])
	}
	metric("limitations", len(a.Limitations), len(b.Limitations))
	data, err := json.Marshal(map[string]any{
		"before": a, "after": b, "sameBaselineAndProfile": same, "delta": delta,
		"limitsChanged": a.Limits != b.Limits, "limitationsChanged": !slices.Equal(a.Limitations, b.Limitations),
	})
	return data, []byte(md.String()), err
}

// ReportFindingEntry adds the first receipt's exact retained evidence to the
// canonical Finding snapshot. The descriptors make Markdown evidence hydration
// independent of source Run lifetime; they do not become current assessment.
type ReportFindingEntry struct {
	ProjectFinding
	Evidence []ExactArtifact `json:"evidence" strictjson:"required"`
}

func (f ReportFindingEntry) Validate() error {
	if f.ProjectFinding.Validate() != nil {
		return ErrInvalid
	}
	return ValidateReportFindingEvidence(f.Evidence)
}

// ValidateReportFindingEvidence checks the exact Project-retained evidence
// selected by the first accepted proposal receipt.
func ValidateReportFindingEvidence(evidence []ExactArtifact) error {
	if len(evidence) == 0 || len(evidence) > auditdomain.MaximumEvidencePerItem {
		return ErrInvalid
	}
	for _, exact := range evidence {
		if !exact.HasMetadata() || exact.Validate() != nil {
			return ErrInvalid
		}
	}
	return nil
}

// ReportTaskEntry projects the existing retained Task contract. It does not derive
// a security verdict from technical completion or interpret provider payloads.
type ReportTaskEntry struct {
	Task          auditcontract.Task        `json:"task" strictjson:"required"`
	Ordinal       int                       `json:"ordinal" strictjson:"required"`
	Iteration     int                       `json:"iteration" strictjson:"required"`
	Source        TaskSource                `json:"source" strictjson:"required"`
	State         TaskState                 `json:"state" strictjson:"required"`
	Attempts      int                       `json:"attempts" strictjson:"required"`
	LastExecution *string                   `json:"lastExecutionId" strictjson:"required,nullable"`
	Hypothesis    *auditcontract.Hypothesis `json:"hypothesis" strictjson:"required,nullable"`
	Result        *auditcontract.Material   `json:"result" strictjson:"required,nullable"`
	Findings      *CanonicalFindingResult   `json:"findings" strictjson:"required,nullable"`
	Stop          *auditcontract.TaskStop   `json:"stop" strictjson:"required,nullable"`
	Gap           *string                   `json:"gapCode" strictjson:"required,nullable"`
}

// ValidReportExecution checks the exact report.v3 execution shape on both
// checkpoint assembly and import. Optional values are present as JSON null.
func ValidReportExecution(raw json.RawMessage) bool {
	var exec map[string]json.RawMessage
	var id string
	if strictjson.Decode(raw, &exec) != nil || len(exec) != 9 || strictjson.Decode(exec["executionId"], &id) != nil || !contracts.ValidResourceID(id) {
		return false
	}
	for _, key := range []string{"runId", "workflowRole", "terminalOutcome", "receiptId", "disposition", "sourceOutput", "sourceDigest", "provenance"} {
		if exec[key] == nil {
			return false
		}
	}
	return true
}
