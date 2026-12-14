package findingintake

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"reflect"
	"slices"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/jackc/pgx/v5"
)

type sourceDiscovery struct {
	Schema    string                    `json:"schema"`
	Kind      string                    `json:"kind"`
	ReceiptID string                    `json:"receiptId"`
	Origin    Origin                    `json:"origin"`
	Workflow  json.RawMessage           `json:"workflow"`
	Proposal  contracts.ExactArtifact   `json:"proposal"`
	Evidence  []contracts.ExactArtifact `json:"evidence"`
}

// Retain only the concrete source family that has an original-discovery caller.
// Only the executor needs separate retention. The source receipt already owns its origin.
func retainSourceDiscovery(ctx context.Context, tx pgx.Tx, project, receipt string, origin Origin, proposal contracts.ExactArtifact, evidence []contracts.ExactArtifact) error {
	if origin.Workflow.Name != "source-findings-review" || origin.Workflow.Version != "1" || origin.LogicalAgentName != "reviewer" {
		return nil
	}
	w, err := resolved.DecodeResolvedWorkflowSnapshot(origin.workflowSnapshot)
	if err != nil {
		return err
	}
	if !sourceDiscoveryExecutor(w) {
		return nil
	}
	data, err := strictjson.Canonical(sourceDiscovery{Schema: auditdomain.FindingSourceHistorySchema, Kind: "source-discovery", ReceiptID: receipt, Origin: origin, Workflow: origin.workflowSnapshot, Proposal: proposal, Evidence: evidence})
	if err != nil {
		return err
	}
	if len(data) > auditdomain.MaximumCollectionJSONBytes {
		return nil // The finding remains valid; its executor cannot be retained for retest.
	}
	launch := findinghistory.Launch{Workflow: w.Ref.Name + "@" + w.Ref.Version, Inputs: findinghistory.Materials{Proposal: proposal, Evidence: evidence}}
	return findinghistory.Append(ctx, tx, project, findinghistory.Record{Kind: "source-discovery", ReceiptID: receipt, RunID: origin.RunID, Launch: &launch}, origin.workflowSnapshot)
}

func sourceDiscoveryExecutor(w resolved.ResolvedWorkflow) bool {
	stage := w.Stages[w.EntryStage]
	agent, found := stage.Agents["reviewer"]
	return w.Ref.Name == "source-findings-review" && w.Ref.Version == "1" && len(w.Stages) == 1 && len(stage.Agents) == 1 && stage.Session == contracts.WorkerSessionIsolated && found && agent.Template.Ref.TemplateID == "source_findings_reviewer" && agent.Template.Ref.Version == "1"
}

func selectDiscoveryBaseline(ctx context.Context, tx pgx.Tx, runID string, repository *artifactpostgres.Repository, check contracts.FindingCheck, projectID string, current resolved.ResolvedWorkflow, receipt Receipt, inputs map[string]contracts.ExactArtifact) (*contracts.ExactArtifact, error) {
	if check.Source == nil || check.Baseline == nil || receipt.ProjectProposal == nil || !check.Baseline.SameExact(receipt.ProjectProposal.Ref) {
		return nil, ErrInvalid
	}
	store, _ := artifacts.NewService(repository).Project(projectID)
	// Transactional receipt rows do not hydrate Document; read its retained exact proposal.
	proposal, err := readExactFindingProposal(ctx, store, *receipt.ProjectProposal)
	if err != nil {
		return nil, err
	}
	if check.Assertion != proposal.Title {
		return nil, ErrInvalid
	}
	saved, workflow, err := findinghistory.Get(ctx, tx, projectID, check.ReceiptID, auditdomain.FindingSourceHistoryName(check.ReceiptID, "source-discovery", receipt.Origin.RunID))
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, fmt.Errorf("%w: retained source-discovery executor is unavailable", ErrInvalid)
	}
	if err != nil {
		return nil, err
	}
	if saved.Kind != "source-discovery" || saved.Launch == nil || saved.RunID != receipt.Origin.RunID ||
		!reflect.DeepEqual(saved.Launch.Inputs.Proposal, *receipt.ProjectProposal) || !reflect.DeepEqual(saved.Launch.Inputs.Evidence, receipt.ProjectEvidence) {
		return nil, ErrInvalid
	}
	prior := sourceDiscovery{Schema: auditdomain.FindingSourceHistorySchema, Kind: saved.Kind, ReceiptID: check.ReceiptID, Origin: receipt.Origin, Workflow: workflow, Proposal: saved.Launch.Inputs.Proposal, Evidence: saved.Launch.Inputs.Evidence}
	prior.Origin.RunDeleted = false // The discovery projection describes admission.
	old, err := resolved.DecodeResolvedWorkflowSnapshot(prior.Workflow)
	if err != nil || !compatibleDiscoveryRetest(old, current) {
		return nil, fmt.Errorf("%w: unsupported source-discovery executor", ErrInvalid)
	}
	archive := false
	for _, ref := range prior.Evidence {
		archive = archive || ref.MediaType == "application/zip"
	}
	if !archive {
		return nil, fmt.Errorf("%w: original source archive was not retained", ErrInvalid)
	}
	inputs["baseline"] = prior.Proposal
	inputs["baseline-launch"], err = projectLaunch(ctx, repository, runID, prior)
	if err != nil {
		return nil, err
	}
	value := prior.Proposal
	return &value, nil
}

func compatibleDiscoveryRetest(prior, current resolved.ResolvedWorkflow) bool {
	if !sourceDiscoveryExecutor(prior) || current.Ref.Name != "finding-source-retest" || current.Ref.Version != "1" || len(current.Stages) != 1 {
		return false
	}
	before, after := prior.Stages[prior.EntryStage], current.Stages[current.EntryStage]
	old, fresh := before.Agents["reviewer"], after.Agents["validator"]
	if len(after.Agents) != 1 || after.Session != contracts.WorkerSessionIsolated || fresh.Template.Ref.TemplateID != "source_findings_reviewer" || fresh.Template.Ref.Version != "3" || !reflect.DeepEqual(old.ContextManagement, fresh.ContextManagement) {
		return false
	}
	// Discovery publication/summarization is replaced by bounded common results.
	// The source method, Skills, runtime and sandbox must remain identical.
	reading := func(t contracts.ResolvedAgentTemplate, discovery bool) ([]contracts.ToolsetSelection, bool) {
		var result []contracts.ToolsetSelection
		for _, set := range t.Toolsets {
			if set.Ref.ToolsetID == "source-analysis" && set.Ref.Version == "1" {
				result = append(result, set)
				continue
			}
			allowed := map[string][]string{"audit-results@2": {"read_audit_task", "evidence", "submit_result", "submit_results"}, "run-artifacts@1": {"read_artifact"}}
			if discovery {
				allowed = map[string][]string{"security-findings@1": {"fact"}, "security-findings-code@1": {"finding"}, "text-artifacts@1": {"write_text_artifact"}}
			}
			tools, ok := allowed[set.Ref.ToolsetID+"@"+set.Ref.Version]
			if !ok || len(tools) != len(set.Tools) {
				return nil, false
			}
			for _, tool := range set.Tools {
				if !slices.Contains(tools, tool) {
					return nil, false
				}
			}
		}
		return result, len(result) == 1
	}
	a, ok := reading(old.Template, true)
	b, valid := reading(fresh.Template, false)
	if !ok || !valid || !reflect.DeepEqual(a, b) {
		return false
	}
	old.Template.Ref, old.Template.Instructions, old.Template.Description, old.Template.Summarizer, old.Template.Toolsets = fresh.Template.Ref, fresh.Template.Instructions, fresh.Template.Description, fresh.Template.Summarizer, fresh.Template.Toolsets
	return reflect.DeepEqual(old.Template, fresh.Template)
}
