package auditstore

import (
	"encoding/json"

	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// ReportSections is the ordered set of assessment sections in report.v3.
func ReportSections() [6]string {
	return [6]string{"unreviewed", "confirmed", "proposed", "rejected", "duplicate", "needs-evidence"}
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

// ValidReportExecution checks the exact report.v3 execution shape during
// checkpoint assembly. Optional values are present as JSON null.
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
