// Package findinghistory owns immutable source facts retained independently
// of their producing Run and Audit. The caller owns authorization, the
// Project fence and the transaction that creates any referenced materials.
package findinghistory

import (
	"encoding/json"
	"strconv"
	"strings"
	"time"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// Limits apply to the selected operation versions at intake and on each read.
const (
	OperationMediaType       = "application/vnd.contractor.operation+json"
	MaxOperationBytes        = 256 << 10
	MaxOperationHistoryBytes = 4 << 20
)

// Record is the public projection. Neither the executable snapshot nor the
// private normalized submission provenance is returned on a history page.
type Record struct {
	ID         string                     `json:"id"`
	Kind       string                     `json:"kind"`
	ReceiptID  string                     `json:"receiptId"`
	RunID      string                     `json:"runId,omitempty"`
	AuditID    string                     `json:"auditId,omitempty"`
	CreatedAt  time.Time                  `json:"createdAt"`
	Launch     *Launch                    `json:"launch,omitempty"`
	Execution  *Execution                 `json:"execution,omitempty"`
	Artifact   *contracts.ExactArtifact   `json:"artifact,omitempty"`
	Operations []contracts.ExactArtifact  `json:"operations,omitempty"`
	Imported   *Materials                 `json:"imported,omitempty"`
	Direct     *Direct                    `json:"direct,omitempty"`
	Edit       *auditstore.ProjectFinding `json:"edit,omitempty"`
}

type Materials struct {
	Proposal contracts.ExactArtifact   `json:"proposal" strictjson:"required"`
	Evidence []contracts.ExactArtifact `json:"evidence" strictjson:"required"`
}

type Launch struct {
	Workflow string                               `json:"workflow" strictjson:"required"`
	Finding  *contracts.FindingCheck              `json:"finding,omitempty"`
	Target   *runtimesettings.HTTPOriginTargetRef `json:"target,omitempty"`
	Inputs   Materials                            `json:"inputs" strictjson:"required"`
	Source   *contracts.ExactArtifact             `json:"source,omitempty"`
	Baseline *contracts.ExactArtifact             `json:"baseline,omitempty"`
}

type Execution struct {
	Finding    contracts.FindingCheck    `json:"finding" strictjson:"required"`
	State      runstore.WorkflowRunState `json:"state" strictjson:"required"`
	ReasonCode string                    `json:"reasonCode" strictjson:"required"`
	FinishedAt time.Time                 `json:"finishedAt" strictjson:"required"`
}

type Direct struct {
	RecordID string                  `json:"recordId" strictjson:"required"`
	Semantic string                  `json:"semanticAssessment" strictjson:"required"`
	Result   contracts.ExactArtifact `json:"result" strictjson:"required"`
	Contract contracts.ExactArtifact `json:"contract" strictjson:"required"`
}

// Result ties a scoped submission identity and its charged source footprint
// directly to the accepted immutable document, including prior generations.
type Result struct {
	Kind        string
	Link        auditstore.ArtifactLink
	SourceCount int
	SourceBytes int64
}

func exact(a contracts.ExactArtifact) bool {
	return a.Validate() == nil && a.HasMetadata()
}

func (m Materials) valid() bool {
	if !exact(m.Proposal) || m.Evidence == nil || len(m.Evidence) > 256 {
		return false
	}
	for _, a := range m.Evidence {
		if !exact(a) {
			return false
		}
	}
	return true
}

func (r Record) validLaunch() bool {
	l := r.Launch
	if l == nil || l.Workflow == "" || !l.Inputs.valid() {
		return false
	}
	if r.Kind == "source-discovery" {
		return l.Finding == nil && l.Baseline == nil && l.Source == nil && l.Target == nil
	}
	c := l.Finding
	if c == nil || c.Validate() != nil || c.ReceiptID != r.ReceiptID || (c.Baseline != nil) != (r.Kind == "retest") ||
		(c.Baseline != nil) != (l.Baseline != nil) || (c.Source != nil) != (l.Source != nil) {
		return false
	}
	if l.Baseline != nil && (!exact(*l.Baseline) || !l.Baseline.Ref.SameExact(*c.Baseline)) {
		return false
	}
	if l.Source != nil {
		return exact(*l.Source) && l.Source.MediaType == "application/zip" && l.Target == nil
	}
	return l.Target != nil && l.Target.Validate() == nil
}

func (r Record) identity(project, key string) (string, error) {
	if !contracts.ValidResourceID(project) || !contracts.ValidResourceID(r.ReceiptID) {
		return "", blob.ErrIntegrity
	}
	if (r.AuditID != "" && !contracts.ValidResourceID(r.AuditID)) || (r.RunID != "" && !contracts.ValidResourceID(r.RunID)) {
		return "", blob.ErrIntegrity
	}
	if (r.Kind != "analyst-edit" && r.Kind != "direct-verification") != contracts.ValidResourceID(r.RunID) ||
		(r.Kind == "audit-import" || r.Kind == "direct-verification") != contracts.ValidResourceID(r.AuditID) {
		return "", blob.ErrIntegrity
	}
	id, kind := r.RunID, r.Kind
	switch r.Kind {
	case "validation", "retest", "source-discovery":
		if !r.validLaunch() {
			return "", blob.ErrIntegrity
		}
		if r.Kind != "source-discovery" {
			kind = "check-launch"
		}
	case "execution":
		e := r.Execution
		if e == nil || e.Finding.Validate() != nil || e.Finding.ReceiptID != r.ReceiptID || !runstore.RunLifecycleTerminal.Includes(e.State) || e.FinishedAt.IsZero() || e.ReasonCode == "" {
			return "", blob.ErrIntegrity
		}
		kind = "check-execution"
	case "operations":
		if len(r.Operations) == 0 || len(r.Operations) > 256 {
			return "", blob.ErrIntegrity
		}
		var size int64
		seen := map[string]bool{}
		for _, o := range r.Operations {
			size += o.SizeBytes
			if !exact(o) || o.Ref.Namespace != artifactpolicy.FindingMaterialsNamespace || o.MediaType != OperationMediaType || o.SizeBytes < 1 || o.SizeBytes > MaxOperationBytes || size > MaxOperationHistoryBytes || seen[o.Ref.Name] {
				return "", blob.ErrIntegrity
			}
			seen[o.Ref.Name] = true
		}
	case "audit-import":
		if r.Imported == nil || !r.Imported.valid() {
			return "", blob.ErrIntegrity
		}
		id = r.AuditID
	case "analyst-edit":
		if r.Edit == nil || r.Edit.Validate() != nil || r.Edit.ProjectID != project || r.Edit.FirstReceiptID != r.ReceiptID || r.Edit.Revision < 2 {
			return "", blob.ErrIntegrity
		}
		id = r.Edit.FindingID + ":" + strconv.FormatUint(r.Edit.Revision, 10)
	case "direct-verification":
		d := r.Direct
		if d == nil || !contracts.ValidResourceID(d.RecordID) || !exact(d.Contract) || !exact(d.Result) {
			return "", blob.ErrIntegrity
		}
		switch d.Semantic {
		case "supported", "refuted", "inconclusive", "blocked":
		default:
			return "", blob.ErrIntegrity
		}
		id = d.RecordID
	case "evidence", "judgment":
		if r.Artifact == nil || !exact(*r.Artifact) || r.Artifact.Ref.Namespace != artifactpolicy.FindingMaterialsNamespace || r.Artifact.MediaType != "application/json" || !strings.HasPrefix(key, r.Kind+"/"+r.RunID+"/") {
			return "", blob.ErrIntegrity
		}
		return auditdomain.FindingCheckHistoryName(r.ReceiptID, r.RunID, key), nil
	default:
		return "", blob.ErrIntegrity
	}
	return auditdomain.FindingSourceHistoryName(r.ReceiptID, kind, id), nil
}

func validateWorkflow(launch *Launch, data []byte) error {
	if launch == nil && len(data) == 0 {
		return nil
	}
	if launch == nil || len(data) == 0 || len(data) > auditdomain.MaximumCollectionJSONBytes {
		return blob.ErrIntegrity
	}
	w, err := resolved.DecodeResolvedWorkflowSnapshot(data)
	if err != nil || launch.Workflow != w.Ref.Name+"@"+w.Ref.Version {
		return blob.ErrIntegrity
	}
	return nil
}

func (r Result) valid(run, receipt string) bool {
	if r.Link.Scope != artifacts.ScopeProject || !json.Valid(r.Link.SourceProvenance) {
		return false
	}
	if r.Kind == "judgment" {
		var p auditcontract.JudgmentMutation
		return strictjson.Decode(r.Link.SourceProvenance, &p) == nil && p.Validate() == nil && p.RunID == run && p.Finding != nil && p.Finding.ReceiptID == receipt && r.SourceCount == 0 && r.SourceBytes == 0 && r.Link.LogicalKey == "judgment/"+run+"/"+auditdomain.DeterministicID("receipt", p.AllocationID, p.InvocationID, p.SubmissionID)
	}
	var p struct {
		AuditID     string `json:"audit_id"`
		TaskID      string `json:"task_id"`
		RunID       string `json:"run_id"`
		ExecutionID string `json:"execution_id"`
		SourceCount int    `json:"sourceCount"`
		SourceBytes int64  `json:"sourceBytes"`
	}
	return r.Kind == "evidence" && strictjson.Decode(r.Link.SourceProvenance, &p) == nil && p.AuditID == "" && p.TaskID == "" && p.ExecutionID == "" && p.RunID == run && p.SourceCount > 0 && p.SourceCount <= 256 && p.SourceCount == r.SourceCount && p.SourceBytes == r.SourceBytes && p.SourceBytes >= 0 && p.SourceBytes <= auditcontract.MaximumDocumentBytes
}
