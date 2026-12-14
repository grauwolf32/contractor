package transform

import (
	"context"
	"encoding/json"
	"errors"
	"slices"

	"github.com/grauwolf32/contractor/internal/apierror"
	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/operations"
	postgres "github.com/grauwolf32/contractor/internal/persistence/postgres"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

type selectedDocument struct {
	project, source         artifacts.ScopedStore
	base, current, proposed contracts.ExactArtifact
}

func (d selectedDocument) read(ctx context.Context, inputs map[string]artifactops.Input) error {
	for _, item := range []struct {
		name  string
		store artifacts.ScopedStore
		exact contracts.ExactArtifact
	}{
		{"base", d.project, d.base}, {"left", d.project, d.current}, {"right", d.source, d.proposed},
	} {
		read, err := item.store.ReadExact(ctx, item.exact)
		if err != nil {
			return err
		}
		inputs[item.name] = artifactops.Input{Exact: item.exact, Data: read.Payload.Data}
	}
	return nil
}

// Only the declared Project input grants authority. It must still
// be the original Run fork, never an edited working copy or a JSON-supplied ref.
func (t stageTx) projectInput(ctx context.Context, c operations.Call, slot string) (contracts.ArtifactRef, error) {
	local := c.Inputs[slot]
	if t.owner.ProjectID == "" || local.Namespace != "inputs" {
		return contracts.ArtifactRef{}, invalid()
	}
	run, err := t.runs.GetRun(ctx, c.RunID)
	if err != nil {
		return contracts.ArtifactRef{}, err
	}
	if run.PublicationMode != runstore.PublicationOrdinary {
		return contracts.ArtifactRef{}, invalid()
	}
	store, err := t.service.Run(c.RunID)
	if err != nil {
		return contracts.ArtifactRef{}, err
	}
	edges, err := store.DescribeForkSources(ctx, "inputs", []string{local.Name}, artifacts.LineageInputFork)
	if err != nil {
		return contracts.ArtifactRef{}, err
	}
	if len(edges) != 1 || !edges[0].Target.SameExact(local) || edges[0].SourceScope != artifacts.ScopeProject || edges[0].SourceScopeID != t.owner.ProjectID {
		return contracts.ArtifactRef{}, invalid()
	}
	target := edges[0].Source
	if target.ValidateExact() != nil || artifactpolicy.IsPurposeReservedProjectNamespace(target.Namespace) || artifactpolicy.IsModelHiddenBinding(target.Namespace, target.Name) {
		return contracts.ArtifactRef{}, invalid()
	}
	return target, nil
}

// Deduplicate identical forks. If the producer used two different revisions
// of this binding, the caller must identify the ancestor by its input slot.
func selectAncestor(edges map[string]artifacts.LineageEdge, target contracts.ArtifactRef, projectID, slot string) (contracts.ArtifactRef, error) {
	var base contracts.ArtifactRef
	for name, edge := range edges {
		if slot != "" && name != slot {
			continue
		}
		ref := edge.Source
		if edge.SourceScope != artifacts.ScopeProject || edge.SourceScopeID != projectID || ref.Namespace != target.Namespace || ref.Name != target.Name {
			continue
		}
		if base.Revision != nil && !base.SameExact(ref) {
			return contracts.ArtifactRef{}, &operations.Failure{Code: "invalid_request", Message: "Multiple base revisions match. Select a source Run input with base_input."}
		}
		base = ref
	}
	if base.ValidateExact() != nil {
		return contracts.ArtifactRef{}, &operations.Failure{Code: "invalid_request", Message: "No matching original Project input for this document"}
	}
	return base, nil
}

func staleDocument() error {
	return &operations.Failure{Code: apierror.Conflict.Code(), Message: "The document revision has changed. Rebase against the current Project revision."}
}

// Check ownership before opening a foreign Run scope. No lookup is allowed
// through an arbitrary namespace, unpublished intermediate or mutable latest.
func (t stageTx) selectDocument(ctx context.Context, c operations.Call, apply bool) (selectedDocument, error) {
	var d selectedDocument
	id, _ := c.Arguments["source_run"].(string)
	name, _ := c.Arguments["source_output"].(string)
	rev, _ := c.Arguments["source_revision"].(string)
	slot, _ := c.Arguments["base_input"].(string)
	output := contracts.ArtifactRef{Namespace: "outputs", Name: name, Revision: &rev}
	if id == c.RunID || !contracts.ValidResourceID(id) || !contracts.ValidName(name) || output.ValidateExact() != nil || artifactpolicy.IsModelHiddenBinding(output.Namespace, name) {
		return d, invalid()
	}
	current, err := t.projectInput(ctx, c, "current")
	if err != nil {
		return d, err
	}
	owner, err := t.runs.ProjectContext(ctx, id)
	if errors.Is(err, runstore.ErrNotFound) || err == nil && owner != t.owner {
		return d, invalid()
	}
	if err != nil {
		return d, err
	}
	run, err := t.runs.GetRun(ctx, id)
	if err != nil {
		return d, err
	}
	if run.State != runstore.RunSucceeded || run.PublicationMode != runstore.PublicationOrdinary {
		return d, invalid()
	}
	workflow, err := resolved.DecodeResolvedWorkflowSnapshot(run.WorkflowSnapshot)
	if err != nil || workflow.Ref.Name != run.WorkflowName || workflow.Ref.Version != run.WorkflowVersion || !workflow.Outputs[name].IsProjectMaterial() {
		return d, invalid()
	}
	d.source, err = t.service.Run(id)
	if err != nil {
		return d, err
	}
	d.project, err = t.service.Project(owner.ProjectID)
	if err != nil {
		return d, err
	}
	proposal, err := d.source.Metadata(ctx, output)
	if err != nil {
		return d, err
	}
	if !proposal.Current || !proposal.Frozen || !proposal.Ref.SameExact(output) || proposal.Size > artifactops.MaxDocumentBytes || !slices.Contains(contracts.DocumentMergeMediaTypes(), proposal.MediaType) {
		return d, invalid()
	}
	d.proposed = proposal.Exact()
	edges, err := runstore.OriginalInputSources(ctx, run, d.source)
	if err != nil {
		return d, err
	}
	base, err := selectAncestor(edges, current, owner.ProjectID, slot)
	if err != nil {
		return d, err
	}
	if apply && !base.SameExact(current) {
		return d, staleDocument()
	}
	head := current.Clone()
	if apply {
		head.Revision = nil
	}
	left, err := d.project.Metadata(ctx, head)
	if err != nil {
		return d, err
	}
	if !left.Ref.SameExact(current) {
		return d, staleDocument()
	}
	if left.Size > artifactops.MaxDocumentBytes || left.MediaType != proposal.MediaType {
		return d, invalid()
	}
	d.current = left.Exact()
	if !apply {
		original, err := d.project.Metadata(ctx, base)
		if err != nil {
			return d, err
		}
		if original.Size > artifactops.MaxDocumentBytes || original.MediaType != proposal.MediaType || !slices.Contains(t.slots["document"].MediaTypes, proposal.MediaType) {
			return d, invalid()
		}
		d.base = original.Exact()
	}
	return d, nil
}

type applicationReport struct {
	Schema    string                  `json:"schema"`
	SourceRun string                  `json:"sourceRun"`
	Source    contracts.ExactArtifact `json:"source"`
	Previous  contracts.ArtifactRef   `json:"previous"`
	Published contracts.ArtifactRef   `json:"published"`
}

// The source version, target CAS, lineage, local report and receipt either
// commit together or roll back. Replay does not require the target to stay
// current or a renewed Scheduler claim to have the original claim ID.
func (m *module) applyDocument(ctx context.Context, c operations.Call) (stageresult.StageContentResult, error) {
	var result stageresult.StageContentResult
	intent := c
	intent.ClaimID = ""
	digest, err := contentdigest.JSON(intent)
	if err != nil {
		return result, invalid()
	}
	err = m.fenced(ctx, c, func(t stageTx) error {
		if t.owner.ProjectID == "" {
			return invalid()
		}
		const op = "document.apply"
		projectID := t.owner.ProjectID
		key := postgres.ProjectReceiptKey(t.owner.OwnerID, projectID, projectID, op, c.StageExecutionID)
		receipt, _, err := postgres.KeyedMutation(ctx, t.tx, key, digest, func() (postgres.Receipt, error) {
			d, err := t.selectDocument(ctx, c, true)
			if err != nil {
				return postgres.Receipt{}, err
			}
			read, err := d.source.ReadExact(ctx, d.proposed)
			if err != nil {
				return postgres.Receipt{}, err
			}
			if artifactops.ValidateDocument(artifactops.Input{Exact: d.proposed, Data: read.Payload.Data}) != nil {
				return postgres.Receipt{}, invalid()
			}
			id := c.Arguments["source_run"].(string)
			source, _ := artifacts.RunScope(id)
			target, _ := artifacts.ProjectScope(projectID)
			dst := d.current.Ref.Clone()
			dst.Revision = nil
			adopted, err := t.service.Fork(ctx, artifacts.Fork{
				Source: source, SourceRef: d.proposed.Ref, SourceFrozen: true, Target: target, TargetRef: dst,
				Kind: artifacts.LineageProjectOutputPublish, ExpectedRevision: d.current.Ref.Revision,
			})
			if errors.Is(err, artifacts.ErrArtifactConflict) {
				return postgres.Receipt{}, staleDocument()
			}
			if err != nil {
				return postgres.Receipt{}, err
			}
			data, err := json.Marshal(applicationReport{"contractor.document-apply.v1", id, d.proposed, d.current.Ref, adopted.TargetRef})
			if err != nil {
				return postgres.Receipt{}, err
			}
			scope, _ := artifacts.RunScope(c.RunID)
			written, err := t.service.Create(ctx, scope, c.Outputs["report"], artifacts.Payload{MediaType: "application/json", Data: data})
			if errors.Is(err, artifacts.ErrArtifactConflict) {
				return postgres.Receipt{}, invalid()
			}
			if err != nil {
				return postgres.Receipt{}, err
			}
			raw, err := json.Marshal(contracts.ExactContent(written.Ref, "application/json", data))
			return postgres.Receipt{OwnerID: t.owner.OwnerID, ProjectID: projectID, ResourceID: projectID, Operation: op, Response: raw}, err
		})
		if errors.Is(err, postgres.ErrReceiptMismatch) {
			return invalid()
		}
		if err != nil {
			return err
		}
		var report contracts.ExactArtifact
		slot := c.Outputs["report"]
		if strictjson.Decode(receipt.Response, &report) != nil || report.Ref.Namespace != slot.Namespace || report.Ref.Name != slot.Name || report.MediaType != "application/json" || report.SizeBytes > artifactops.MaxDocumentBytes {
			return invalid()
		}
		store, err := t.service.Run(c.RunID)
		if err != nil {
			return err
		}
		if _, err := store.ReadExact(ctx, report); err != nil {
			return err
		}
		result = stageresult.StageContentResult{APIVersion: contracts.APIVersion, Outcome: stageresult.StageSucceeded, Summary: "Applied the reviewed document to the selected Project revision.", Artifacts: map[string]contracts.ArtifactRef{"report": report.Ref}}
		return nil
	})
	if err != nil {
		return stageresult.StageContentResult{}, failure(err)
	}
	return result, nil
}
