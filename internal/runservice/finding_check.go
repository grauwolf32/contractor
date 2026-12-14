package runservice

import (
	"context"
	"fmt"
	"slices"
	"sort"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/runstore"
)

// A concrete public caller of the existing completion resolver: one method
// Worker, fixed generated inputs and no automatic repetition of target work.
func findingCompletionTarget(w resolved.ResolvedWorkflow, p PublicCreateParams) (*auditprofile.WorkerCompletionTarget, error) {
	selected := false
	for _, stage := range w.Stages {
		for _, agent := range stage.Agents {
			selected = selected || agent.Template.SelectsAuditCompletion()
		}
	}
	if p.FindingCheck == nil && !selected {
		return nil, nil
	}
	if p.FindingCheck == nil || len(w.Stages) != 1 || len(p.Parameters) != 0 || len(p.Inputs) != 0 {
		return nil, fmt.Errorf("%w: Finding check requires its selection and one compatible Worker", ErrInvalid)
	}
	source := p.FindingCheck.Source != nil
	slots := []string{"context", "finding"}
	if p.FindingCheck.Baseline != nil {
		slots = append(slots, "baseline")
	}
	if source {
		slots = append(slots, "source")
	}
	if len(w.Inputs) != len(slots) || source && len(w.Parameters) != 0 || !source && (len(w.Parameters) != 1 || !w.Parameters["target"].Required) {
		return nil, ErrInvalid
	}
	stage := w.Stages[w.EntryStage]
	for _, name := range slots {
		slot, found := w.Inputs[name]
		media := "application/json"
		if name == "source" {
			media = "application/zip"
		}
		if !found || !slot.Required || slot.MaterialSet || slot.SourceScope == "user" || !slot.AcceptsInputMediaType(media) {
			return nil, ErrInvalid
		}
		if name != "context" {
			binding := stage.Context.Artifacts[name]
			if !binding.Required || binding.Namespace != "inputs" || binding.Name != name {
				return nil, ErrInvalid
			}
		}
	}
	if stage.Session != contracts.WorkerSessionIsolated || stage.On.Succeeded.Kind != resolved.TransitionSucceed || stage.On.Failed.Kind != resolved.TransitionFail || stage.On.Interrupted.Kind != resolved.TransitionFail {
		return nil, ErrInvalid
	}
	method := false
	for _, agent := range stage.Agents {
		for _, selection := range agent.Template.Toolsets {
			if slices.Contains(selection.Tools, "finding") || source && selection.Ref.ToolsetID == "http-tools" {
				return nil, ErrInvalid
			}
			if source {
				method = method || selection.Ref.ToolsetID == "source-analysis" && selection.Ref.Version == "1" && slices.Contains(selection.Tools, "read_source")
			} else {
				method = method || selection.Ref.ToolsetID == "http-tools" && selection.Ref.Version == "1" && slices.Contains(selection.Tools, "http_request")
			}
		}
	}
	binding := auditcontract.ProgramWorkflow{Inputs: map[string]auditcontract.InputMapping{"context": {Source: "task-context"}}, Outputs: map[string]string{"result": "result"}}
	target, err := auditprofile.ResolveCompletionTarget(w, binding)
	if err != nil || target == nil || !method {
		return nil, fmt.Errorf("%w: incompatible Finding validation completion", ErrInvalid)
	}
	return target, nil
}

func materializeFindingCheck(ctx context.Context, writer PublicRunWriter, service *artifacts.Service, run runstore.WorkflowRun, workflow resolved.ResolvedWorkflow, check contracts.FindingCheck, target auditprofile.WorkerCompletionTarget) error {
	owner, ok := writer.(FindingCheckWriter)
	if !ok {
		return ErrNotConfigured
	}
	selected, err := owner.PrepareFindingCheck(ctx, run.RunID, check)
	if err != nil {
		return err
	}
	project, _ := artifacts.ProjectScope(*run.ProjectID)
	local, _ := artifacts.RunScope(run.RunID)
	names := make([]string, 0, len(selected))
	for name := range selected {
		names = append(names, name)
	}
	sort.Strings(names)
	evidence := make([]auditcontract.Material, 0, len(selected)-1)
	for _, name := range names {
		source := selected[name]
		ref := source.Ref
		// The launch is a bounded projection created in this Run, while
		// evidence and accepted conclusions are exact Project revisions.
		if name != "baseline-launch" {
			fork, err := service.Fork(ctx, artifacts.Fork{Source: project, SourceRef: source.Ref, Target: local, TargetRef: contracts.ArtifactRef{Namespace: "inputs", Name: name}, Kind: artifacts.LineageInputFork, Frozen: true, Replay: true})
			if err != nil {
				return err
			}
			ref = fork.TargetRef
		}
		if name != "finding" {
			evidence = append(evidence, auditcontract.Material{ScopeKind: "run", ScopeID: run.RunID, Ref: ref, Digest: source.Digest, MediaType: source.MediaType, SizeBytes: source.SizeBytes})
		}
	}

	digest, err := contentdigest.CanonicalJSON(workflow)
	if err != nil {
		return err
	}
	data, err := strictjson.Canonical(map[string]any{"schema": "contractor.audit.context.v1", "project_id": *run.ProjectID, "finding": check, "run_id": run.RunID, "workflow_ref": workflow.Ref.Name + "@" + workflow.Ref.Version, "workflow_digest": digest, "items": []any{map[string]any{"item_key": auditcontract.ExecutionItemKey(0), "finding_id": check.FindingID, "objective": check.Assertion, "evidence": evidence}}})
	if err != nil {
		return err
	}
	contextInput, err := service.CreateFrozen(ctx, local, contracts.ArtifactRef{Namespace: "inputs", Name: target.ContextSlot}, artifacts.Payload{MediaType: "application/json", Data: data})
	if err != nil {
		return err
	}
	return owner.SetAuditCompletion(ctx, run.RunID, runstore.AuditCompletionSnapshot{Finding: &check, Stage: target.Stage, Agent: target.Agent, Contract: contracts.WorkerCompletionContract{Kind: contracts.AuditCheckResultsV1, Context: contextInput.Ref, ResultArtifact: target.Result}})
}
