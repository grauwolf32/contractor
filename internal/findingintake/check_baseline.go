package findingintake

import (
	"context"
	"errors"
	"fmt"
	"reflect"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/auditdomain"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// One explicit supported pair, checked against retained executable content.
// Historical sessions and the baseline Run are never read or reconstructed.
func selectCheckBaseline(ctx context.Context, store artifacts.ScopedStore, check contracts.FindingCheck, projectID string, current resolved.ResolvedWorkflow, inputs map[string]contracts.ExactArtifact) (*contracts.ExactArtifact, error) {
	if check.Baseline.Namespace != artifactpolicy.FindingHistoryNamespace {
		return nil, ErrNotFound
	}
	ack, err := readCheckJSON(ctx, store, *check.Baseline)
	if err != nil {
		return nil, err
	}
	var link CheckResultLink
	if strictjson.Decode(ack.Payload.Data, &link) != nil || link.Schema != auditdomain.FindingSourceHistorySchema || link.Kind != "judgment" || link.SourceCount != 0 || link.SourceBytes != 0 || link.ReceiptID != check.ReceiptID || link.Link.Scope != artifacts.ScopeProject || link.Link.Artifact.Validate() != nil || check.Baseline.Name != auditdomain.FindingCheckHistoryName(check.ReceiptID, link.RunID, link.Link.LogicalKey) {
		return nil, ErrNotFound
	}
	result, err := readCheckJSON(ctx, store, link.Link.Artifact.Ref)
	if err != nil {
		return nil, err
	}
	if err := link.Link.Artifact.Verify(result.Exact()); err != nil {
		return nil, err
	}
	mutation, document, err := auditcontract.DecodeJudgment(result.Payload.Data, link.Link.SourceProvenance)
	if err != nil || mutation.RunID != link.RunID || mutation.Finding == nil || mutation.Finding.FindingID != check.FindingID || mutation.Finding.ReceiptID != check.ReceiptID || mutation.Finding.Assertion != check.Assertion || len(document.Items) != 1 || document.Items[0].Verdict == nil {
		return nil, ErrInvalid
	}
	launch, err := readCheckJSON(ctx, store, contracts.ArtifactRef{Namespace: artifactpolicy.FindingHistoryNamespace, Name: auditdomain.FindingSourceHistoryName(check.ReceiptID, "check-launch", link.RunID)})
	if err != nil {
		return nil, err
	}
	var prior checkLaunch
	if strictjson.Decode(launch.Payload.Data, &prior) != nil || prior.Schema != auditdomain.FindingSourceHistorySchema || prior.RunID != link.RunID || prior.ReceiptID != check.ReceiptID || !reflect.DeepEqual(prior.Finding, *mutation.Finding) || prior.Target == nil || (prior.Kind != "validation" && prior.Kind != "retest") {
		return nil, ErrInvalid
	}
	baseline, err := resolved.DecodeResolvedWorkflowSnapshot(prior.Workflow)
	if err != nil || !compatibleHTTPRetest(baseline, current) {
		return nil, fmt.Errorf("%w: unsupported retained HTTP executor", ErrInvalid)
	}
	inputs["baseline"], inputs["baseline-launch"] = result.Exact(), launch.Exact()
	// Follow the selected result's admitted evidence once, never its ancestry.
	sources := map[string]bool{}
	add := func(source contracts.ExactArtifact) error {
		key := source.Ref.Namespace + "/" + source.Ref.Name + "/" + *source.Ref.Revision
		if sources[key] {
			return nil
		}
		if len(inputs) >= MaxEvidenceRefs+1 {
			return ErrInvalid
		}
		sources[key] = true
		inputs[fmt.Sprintf("baseline-evidence-%03d", len(sources))] = source
		return nil
	}
	for _, material := range document.Items[0].Evidence {
		if material.ScopeKind != "project" || material.ScopeID != projectID {
			return nil, ErrNotFound
		}
		if err := add(material.Exact()); err != nil {
			return nil, err
		}
		if material.MediaType != "application/json" {
			continue
		}
		read, err := readCheckJSON(ctx, store, material.Ref)
		if err != nil {
			return nil, err
		}
		var value map[string]any
		if strictjson.Decode(read.Payload.Data, &value) != nil || value["schema"] != "contractor.audit.evidence.v1" {
			continue
		}
		var record auditcontract.EvidenceRecord
		if strictjson.Decode(read.Payload.Data, &record) != nil || record.Validate() != nil || record.Origin.RunID != link.RunID || !reflect.DeepEqual(record.Origin.Finding, mutation.Finding) {
			return nil, ErrInvalid
		}
		for _, source := range record.Sources {
			if source.ScopeKind != "project" || source.ScopeID != projectID {
				return nil, ErrNotFound
			}
			if err := add(source.Exact()); err != nil {
				return nil, err
			}
		}
	}
	exact := ack.Exact()
	return &exact, nil
}

func compatibleHTTPRetest(prior, current resolved.ResolvedWorkflow) bool {
	if prior.Ref.Version != "1" || current.Ref.Name != "finding-http-retest" || current.Ref.Version != "1" || (prior.Ref.Name != "finding-http-validation" && prior.Ref.Name != "finding-http-retest") || len(prior.Stages) != 1 || len(current.Stages) != 1 {
		return false
	}
	before, after := prior.Stages[prior.EntryStage].Agents, current.Stages[current.EntryStage].Agents
	if len(before) != 1 || len(after) != 1 {
		return false
	}
	old, a := before["validator"]
	fresh, b := after["validator"]
	if !a || !b || old.Template.Ref.TemplateID != "finding_http_validator" || (old.Template.Ref.Version != "1" && old.Template.Ref.Version != "2") || fresh.Template.Ref.TemplateID != "finding_http_validator" || fresh.Template.Ref.Version != "2" || !reflect.DeepEqual(old.ContextManagement, fresh.ContextManagement) {
		return false
	}
	// Identity and instructions are the only template changes allowed for this pair.
	if old.Template.Ref.Version == "2" && old.Template.Ref != fresh.Template.Ref {
		return false
	}
	old.Template.Ref, old.Template.Instructions = fresh.Template.Ref, fresh.Template.Instructions
	return reflect.DeepEqual(old.Template, fresh.Template)
}

func readCheckJSON(ctx context.Context, store artifacts.ScopedStore, ref contracts.ArtifactRef) (artifacts.ReadResult, error) {
	meta, err := store.Metadata(ctx, ref)
	if errors.Is(err, artifacts.ErrArtifactNotFound) {
		return artifacts.ReadResult{}, ErrNotFound
	}
	if err != nil {
		return artifacts.ReadResult{}, err
	}
	if !meta.Frozen || meta.MediaType != "application/json" || meta.Size > auditdomain.MaximumCollectionJSONBytes {
		return artifacts.ReadResult{}, ErrInvalid
	}
	return store.ReadExact(ctx, meta.Exact())
}
