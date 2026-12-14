package findingintake

import (
	"context"
	"encoding/json"
	"fmt"
	"reflect"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/artifacts/blob"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/auditstore/hookstore"
	"github.com/grauwolf32/contractor/internal/auditstore/querystore"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/runtimesettings"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/grauwolf32/contractor/internal/projectstore"
	"github.com/grauwolf32/contractor/internal/runstore"
	"github.com/jackc/pgx/v5"
)

type checkLaunch struct {
	Schema    string                               `json:"schema" strictjson:"required"`
	Kind      string                               `json:"kind" strictjson:"required"`
	ReceiptID string                               `json:"receiptId" strictjson:"required"`
	RunID     string                               `json:"runId" strictjson:"required"`
	Finding   contracts.FindingCheck               `json:"finding" strictjson:"required"`
	Workflow  json.RawMessage                      `json:"workflow" strictjson:"required"`
	Target    *runtimesettings.HTTPOriginTargetRef `json:"target,omitempty"`
	Proposal  *contracts.ExactArtifact             `json:"proposal" strictjson:"required"`
	Evidence  []contracts.ExactArtifact            `json:"evidence" strictjson:"required"`
	Source    *contracts.ExactArtifact             `json:"source,omitempty"`
	Baseline  *contracts.ExactArtifact             `json:"baseline,omitempty"`
}

// PrepareCheck captures one current selection and its launch provenance in the
// Run creation transaction. Its immutable source fact survives Run purge.
func PrepareCheck(ctx context.Context, tx pgx.Tx, storage *artifactpostgres.Storage, runID string, check contracts.FindingCheck) (map[string]contracts.ExactArtifact, error) {
	run, err := runstore.NewPostgresStore(tx, storage).GetRun(ctx, runID)
	if err != nil {
		return nil, err
	}
	if check.Validate() != nil || run.PublicationMode != runstore.PublicationOrdinary || run.ProjectID == nil || check.Source == nil && run.ProjectHTTPTarget == nil || run.State != runstore.RunInitializing {
		return nil, ErrInvalid
	}
	projectID := *run.ProjectID
	events := hookstore.NewFindingEventsTx(tx, storage)
	if err = events.LockFindingCorrelationFence(ctx, projectID); err != nil {
		return nil, err
	}
	project, err := projectstore.NewPostgresStore(tx).Get(ctx, run.OwnerID, projectID)
	if err != nil {
		return nil, err
	}
	if check.Source == nil && !reflect.DeepEqual(project.HTTPTarget, run.ProjectHTTPTarget) {
		return nil, ErrConflict
	}
	if err = CheckSource(ctx, tx, storage, run.OwnerID, projectID, check); err != nil {
		return nil, err
	}
	finding, err := querystore.New(tx, storage).GetProjectFinding(ctx, run.OwnerID, projectID, check.FindingID)
	if err != nil {
		return nil, err
	}
	if finding.Revision != check.Revision {
		return nil, ErrConflict
	}
	receipt, err := scanReceiptRow(tx.QueryRow(ctx, getProjectReceiptSQL, run.OwnerID, projectID, check.ReceiptID))
	if err != nil {
		return nil, err
	}
	if receipt.ProjectProposal == nil || !sameCollectionContent(*receipt.ProjectProposal, receipt.Proposal) || len(receipt.ProjectEvidence) != len(receipt.Evidence) || len(receipt.ProjectEvidence) > MaxEvidenceRefs {
		return nil, blob.ErrIntegrity
	}
	bytes := receipt.ProjectProposal.SizeBytes
	for i, source := range receipt.ProjectEvidence {
		if source.Validate() != nil || !sameCollectionContent(source, receipt.Evidence[i]) {
			return nil, blob.ErrIntegrity
		}
		bytes += source.SizeBytes
	}
	if bytes > auditdomain.MaximumExpandedBytes {
		return nil, ErrInvalid
	}
	repository := storage.Repository(tx)
	store, _ := artifacts.NewService(repository).Project(projectID)
	inputs := map[string]contracts.ExactArtifact{"finding": *receipt.ProjectProposal}
	for i, source := range receipt.ProjectEvidence {
		inputs[fmt.Sprintf("finding-evidence-%03d", i+1)] = source
	}
	var baseline *contracts.ExactArtifact
	// Baseline matching sees only the original proposal/evidence, independently
	// of the newly selected archive and any historical source version.
	if check.Baseline != nil {
		workflow, err := resolved.DecodeResolvedWorkflowSnapshot(run.WorkflowSnapshot)
		if err != nil {
			return nil, err
		}
		if check.Source != nil && check.Baseline.SameExact(receipt.ProjectProposal.Ref) {
			baseline, err = selectDiscoveryBaseline(ctx, tx, runID, repository, check, projectID, workflow, receipt, inputs)
		} else {
			baseline, err = selectCheckBaseline(ctx, tx, runID, repository, check, projectID, workflow, inputs)
		}
		if err != nil {
			return nil, err
		}
	}
	var source *contracts.ExactArtifact
	if check.Source != nil {
		metadata, err := store.Metadata(ctx, *check.Source)
		if err != nil {
			return nil, err
		}
		var selectedBytes int64
		for _, selected := range inputs {
			selectedBytes += selected.SizeBytes
		}
		if metadata.MediaType != "application/zip" || len(inputs) >= MaxEvidenceRefs+1 || metadata.Size > auditdomain.MaximumExpandedBytes-selectedBytes {
			return nil, ErrInvalid
		}
		scope, _ := artifacts.ProjectScope(projectID)
		fork, err := artifacts.NewService(repository).Fork(ctx, artifacts.Fork{Source: scope, SourceRef: metadata.Ref, Target: scope, TargetRef: contracts.ArtifactRef{Namespace: artifactpolicy.FindingMaterialsNamespace, Name: deterministicID("check-source", runID)}, Kind: artifacts.LineageInputFork, Frozen: true, Replay: true})
		if err != nil {
			return nil, err
		}
		selected := metadata.Exact()
		selected.Ref = fork.TargetRef
		source = &selected
		inputs["source"] = selected
	}
	// Verify every input against exact metadata, including retained baseline evidence.
	refs := make([]contracts.ArtifactRef, 0, len(inputs))
	var sources []contracts.ExactArtifact
	bytes = 0
	for name, source := range inputs {
		bytes += source.SizeBytes
		// The selected launch was created directly in this Run.
		if name == "baseline-launch" {
			continue
		}
		sources = append(sources, source)
		refs = append(refs, source.Ref)
	}
	if len(inputs) > MaxEvidenceRefs+1 || bytes > auditdomain.MaximumExpandedBytes {
		return nil, ErrInvalid
	}
	actual, err := store.DescribeExact(ctx, refs)
	if err != nil {
		return nil, err
	}
	for i, source := range sources {
		if err := source.Verify(actual[i]); err != nil {
			return nil, err
		}
	}
	kind := "validation"
	if baseline != nil {
		kind = "retest"
	}
	data, err := strictjson.Canonical(checkLaunch{Schema: auditdomain.FindingSourceHistorySchema, Kind: kind, ReceiptID: check.ReceiptID, RunID: runID, Finding: check, Workflow: json.RawMessage(run.WorkflowSnapshot), Target: run.ProjectHTTPTarget, Proposal: receipt.ProjectProposal, Evidence: receipt.ProjectEvidence, Baseline: baseline, Source: source})
	if err != nil {
		return nil, err
	}
	if len(data) > auditdomain.MaximumCollectionJSONBytes {
		return nil, ErrInvalid
	}
	launch := findinghistory.Launch{Workflow: run.WorkflowName + "@" + run.WorkflowVersion, Finding: &check, Target: run.ProjectHTTPTarget,
		Inputs: findinghistory.Materials{Proposal: *receipt.ProjectProposal, Evidence: receipt.ProjectEvidence}, Source: source, Baseline: baseline}
	if err = findinghistory.Append(ctx, tx, projectID, findinghistory.Record{Kind: kind, ReceiptID: check.ReceiptID, RunID: runID, Launch: &launch}, run.WorkflowSnapshot); err != nil {
		return nil, err
	}
	if err = events.AdvanceFindingHistory(ctx, projectID); err != nil {
		return nil, err
	}
	return inputs, nil
}

// RetainCheckRunOutcome freezes the execution outcome before ordinary Run purge.
// Project purge deletes the retained facts before their source receipts.
func RetainCheckRunOutcome(ctx context.Context, tx pgx.Tx, storage *artifactpostgres.Storage, runID string) error {
	run, err := runstore.NewPostgresStore(tx, storage).GetRun(ctx, runID)
	if err != nil {
		return err
	}
	if run.AuditCompletion == nil || run.AuditCompletion.Finding == nil {
		return nil
	}
	if run.ProjectID == nil || !runstore.RunLifecycleTerminal.Includes(run.State) {
		return ErrInvalid
	}
	project, err := projectstore.NewPostgresStore(tx).Get(ctx, run.OwnerID, *run.ProjectID)
	if err != nil {
		return err
	}
	if project.Lifecycle == projectstore.LifecycleDeleting {
		return nil
	}
	events := hookstore.NewFindingEventsTx(tx, storage)
	if err := events.LockFindingCorrelationFence(ctx, project.ProjectID); err != nil {
		return err
	}
	check := *run.AuditCompletion.Finding
	if run.FinishedAt == nil {
		return ErrInvalid
	}
	outcome := findinghistory.Execution{Finding: check, State: run.State, ReasonCode: run.StateReason.Code, FinishedAt: *run.FinishedAt}
	if err = findinghistory.Append(ctx, tx, project.ProjectID, findinghistory.Record{Kind: "execution", ReceiptID: check.ReceiptID, RunID: runID, Execution: &outcome}, nil); err != nil {
		return err
	}
	return events.AdvanceFindingHistory(ctx, project.ProjectID)
}

// projectLaunch materializes only the selected launch for the new Run's
// existing context reader. No Project binding or historical Run hold is needed.
func projectLaunch(ctx context.Context, repository *artifactpostgres.Repository, runID string, projection any) (contracts.ExactArtifact, error) {
	data, err := strictjson.Canonical(projection)
	if err != nil || len(data) > auditdomain.MaximumCollectionJSONBytes {
		return contracts.ExactArtifact{}, ErrInvalid
	}
	local, _ := artifacts.RunScope(runID)
	written, err := artifacts.NewService(repository).CreateFrozen(ctx, local, contracts.ArtifactRef{Namespace: "inputs", Name: "baseline-launch"}, artifacts.Payload{MediaType: "application/json", Data: data})
	if err != nil {
		return contracts.ExactArtifact{}, err
	}
	return contracts.ExactContent(written.Ref, "application/json", data), nil
}
