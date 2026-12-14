package findingintake

import (
	"context"
	"errors"
	"fmt"
	"reflect"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/findinghistory"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"github.com/jackc/pgx/v5"
)

// One explicit supported pair, checked against retained executable content.
// Historical sessions and the baseline Run are never read or reconstructed.
func selectCheckBaseline(ctx context.Context, tx pgx.Tx, runID string, repository *artifactpostgres.Repository, check contracts.FindingCheck, projectID string, current resolved.ResolvedWorkflow, inputs map[string]contracts.ExactArtifact) (*contracts.ExactArtifact, error) {
	store, _ := artifacts.NewService(repository).Project(projectID)
	if check.Baseline == nil {
		return nil, ErrInvalid
	}
	link, priorRun, err := findinghistory.Baseline(ctx, tx, projectID, check.ReceiptID, *check.Baseline)
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	if !link.Artifact.Ref.SameExact(*check.Baseline) {
		return nil, ErrInvalid
	}
	result, err := readCheckJSON(ctx, store, link.Artifact.Ref, auditcontract.MaximumDocumentBytes)
	if err != nil {
		return nil, err
	}
	if err := link.Artifact.Verify(result.Exact()); err != nil {
		return nil, err
	}
	mutation, document, err := auditcontract.DecodeJudgment(result.Payload.Data, link.SourceProvenance)
	if err != nil || mutation.RunID != priorRun || mutation.Finding == nil || mutation.Finding.FindingID != check.FindingID || mutation.Finding.ReceiptID != check.ReceiptID || mutation.Finding.Assertion != check.Assertion || len(document.Items) != 1 || document.Items[0].Verdict == nil {
		return nil, ErrInvalid
	}
	saved, workflow, err := findinghistory.Get(ctx, tx, projectID, check.ReceiptID, auditdomain.FindingSourceHistoryName(check.ReceiptID, "check-launch", priorRun))
	if errors.Is(err, pgx.ErrNoRows) {
		return nil, ErrNotFound
	}
	if err != nil {
		return nil, err
	}
	if saved.Launch == nil || saved.RunID != priorRun || !reflect.DeepEqual(saved.Launch.Finding, mutation.Finding) {
		return nil, ErrInvalid
	}
	l := saved.Launch
	prior := checkLaunch{Schema: auditdomain.FindingSourceHistorySchema, Kind: saved.Kind, RunID: priorRun, ReceiptID: check.ReceiptID, Finding: *l.Finding, Workflow: workflow, Target: l.Target, Proposal: &l.Inputs.Proposal, Evidence: l.Inputs.Evidence, Source: l.Source, Baseline: l.Baseline}
	if prior.Proposal == nil || !reflect.DeepEqual(*prior.Proposal, inputs["finding"]) || len(prior.Evidence) != len(inputs)-1 {
		return nil, ErrInvalid
	}
	for i, source := range prior.Evidence {
		if !reflect.DeepEqual(source, inputs[fmt.Sprintf("finding-evidence-%03d", i+1)]) {
			return nil, ErrInvalid
		}
	}
	if (prior.Kind == "retest") != (prior.Finding.Baseline != nil) || (prior.Kind == "retest") != (prior.Baseline != nil) || prior.Baseline != nil && (prior.Baseline.Validate() != nil || !prior.Baseline.Ref.SameExact(*prior.Finding.Baseline)) {
		return nil, ErrInvalid
	}
	baseline, err := resolved.DecodeResolvedWorkflowSnapshot(prior.Workflow)
	if err != nil || !compatibleRetest(baseline, current, check.Source != nil) {
		return nil, fmt.Errorf("%w: unsupported retained executor", ErrInvalid)
	}
	if (check.Source != nil) != (prior.Finding.Source != nil) {
		return nil, ErrInvalid
	}
	if check.Source != nil {
		// The protected launch retained this exact copy; forks have their own binding revisions.
		if prior.Source == nil || prior.Source.Validate() != nil || prior.Source.MediaType != "application/zip" {
			return nil, ErrInvalid
		}
		inputs["baseline-source"] = *prior.Source
	} else if prior.Target == nil || prior.Target.Validate() != nil {
		return nil, ErrInvalid
	}
	inputs["baseline"] = result.Exact()
	inputs["baseline-launch"], err = projectLaunch(ctx, repository, runID, prior)
	if err != nil {
		return nil, err
	}
	// Count every selected input before payload reads; follow only this result,
	// never a prior result's ancestry. Exact metadata and payload reads are batched.
	sources := map[string]contracts.ExactArtifact{}
	var bytes int64
	for _, source := range inputs {
		if source.Validate() != nil {
			return nil, ErrInvalid
		}
		bytes += source.SizeBytes
		sources[source.Ref.Namespace+"/"+source.Ref.Name+"/"+*source.Ref.Revision] = source
	}
	if len(inputs) > MaxEvidenceRefs+1 || bytes > auditdomain.MaximumExpandedBytes {
		return nil, ErrInvalid
	}
	add := func(source contracts.ExactArtifact) (bool, error) {
		if source.Validate() != nil {
			return false, ErrInvalid
		}
		key := source.Ref.Namespace + "/" + source.Ref.Name + "/" + *source.Ref.Revision
		if prior, found := sources[key]; found {
			return false, prior.Verify(source)
		}
		if len(inputs) >= MaxEvidenceRefs+1 || source.SizeBytes > auditdomain.MaximumExpandedBytes-bytes {
			return false, ErrInvalid
		}
		sources[key] = source
		bytes += source.SizeBytes
		inputs[fmt.Sprintf("baseline-evidence-%03d", len(sources))] = source
		return true, nil
	}
	var records []contracts.ExactArtifact
	for _, material := range document.Items[0].Evidence {
		if material.ScopeKind != "project" || material.ScopeID != projectID {
			return nil, ErrNotFound
		}
		added, err := add(material.Exact())
		if err != nil {
			return nil, err
		}
		if added && material.MediaType == "application/json" {
			if material.SizeBytes > auditcontract.MaximumDocumentBytes {
				return nil, ErrInvalid
			}
			records = append(records, material.Exact())
		}
	}
	refs := make([]contracts.ArtifactRef, len(records))
	for i, record := range records {
		refs[i] = record.Ref
	}
	actual, err := store.DescribeExact(ctx, refs)
	if err != nil {
		return nil, err
	}
	for i, record := range records {
		if err := record.Verify(actual[i]); err != nil {
			return nil, err
		}
	}
	project, _ := artifacts.ProjectScope(projectID)
	methodEvidence := false
	for start := 0; start < len(records); start += artifacts.MaxExactReadBatchSize {
		batch := records[start:min(start+artifacts.MaxExactReadBatchSize, len(records))]
		requests := make([]artifactpostgres.ExactReadRequest, len(batch))
		for i, record := range batch {
			requests[i] = artifactpostgres.ExactReadRequest{Scope: project, Ref: record.Ref}
		}
		reads, err := repository.ReadExactBatch(ctx, requests)
		if err != nil {
			return nil, err
		}
		for i, read := range reads {
			if err := batch[i].Verify(read.Exact()); err != nil {
				return nil, err
			}
			var value map[string]any
			if strictjson.Decode(read.Payload.Data, &value) != nil {
				continue // Ordinary source JSON is opaque, not a common evidence record.
			}
			if value["schema"] != "contractor.audit.evidence.v1" {
				continue
			}
			var record auditcontract.EvidenceRecord
			if strictjson.Decode(read.Payload.Data, &record) != nil || record.Validate() != nil {
				return nil, ErrInvalid
			}
			// Historical comparison material introduces no ancestry traversal.
			if record.Origin.RunID != priorRun {
				continue
			}
			if !reflect.DeepEqual(record.Origin.Finding, mutation.Finding) {
				return nil, ErrInvalid
			}
			for _, source := range record.Sources {
				if source.ScopeKind != "project" || source.ScopeID != projectID {
					return nil, ErrNotFound
				}
				if _, err := add(source.Exact()); err != nil {
					return nil, err
				}
				if check.Source == nil {
					methodEvidence = methodEvidence || source.MediaType == auditdomain.HTTPExchangeMediaType
				} else {
					methodEvidence = methodEvidence || source.MediaType == "application/zip" && sameCollectionContent(source.Exact(), *prior.Source)
				}
			}
		}
	}
	if !methodEvidence {
		return nil, fmt.Errorf("%w: baseline has no accepted method evidence", ErrInvalid)
	}

	exact := result.Exact()
	return &exact, nil
}

func compatibleRetest(prior, current resolved.ResolvedWorkflow, source bool) bool {
	method, template, first, next := "http", "finding_http_validator", "1", "2"
	if source {
		method, template, first, next = "source", "source_findings_reviewer", "2", "3"
	}
	validation, retest := "finding-"+method+"-validation", "finding-"+method+"-retest"
	if prior.Ref.Version != "1" || current.Ref.Name != retest || current.Ref.Version != "1" || (prior.Ref.Name != validation && prior.Ref.Name != retest) || len(prior.Stages) != 1 || len(current.Stages) != 1 {
		return false
	}
	oldStage, currentStage := prior.Stages[prior.EntryStage], current.Stages[current.EntryStage]
	if oldStage.Session != contracts.WorkerSessionIsolated || currentStage.Session != contracts.WorkerSessionIsolated {
		return false
	}
	before, after := oldStage.Agents, currentStage.Agents
	if len(before) != 1 || len(after) != 1 {
		return false
	}
	old, a := before["validator"]
	fresh, b := after["validator"]
	version := first
	if prior.Ref.Name == retest {
		version = next
	}
	if !a || !b || old.Template.Ref.TemplateID != template || old.Template.Ref.Version != version || fresh.Template.Ref.TemplateID != template || fresh.Template.Ref.Version != next || !reflect.DeepEqual(old.ContextManagement, fresh.ContextManagement) {
		return false
	}
	// Identity and instructions are the only template changes allowed for this pair.
	if old.Template.Ref.Version == next && old.Template.Ref != fresh.Template.Ref {
		return false
	}
	old.Template.Ref, old.Template.Instructions = fresh.Template.Ref, fresh.Template.Instructions
	return reflect.DeepEqual(old.Template, fresh.Template)
}

func readCheckJSON(ctx context.Context, store artifacts.ScopedStore, ref contracts.ArtifactRef, maxBytes int64) (artifacts.ReadResult, error) {
	meta, err := store.Metadata(ctx, ref)
	if errors.Is(err, artifacts.ErrArtifactNotFound) {
		return artifacts.ReadResult{}, ErrNotFound
	}
	if err != nil {
		return artifacts.ReadResult{}, err
	}
	if !meta.Frozen || meta.MediaType != "application/json" || meta.Size > maxBytes {
		return artifacts.ReadResult{}, ErrInvalid
	}
	return store.ReadExact(ctx, meta.Exact())
}
