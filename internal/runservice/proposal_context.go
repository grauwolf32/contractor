package runservice

import (
	"context"
	"strings"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpolicy "github.com/grauwolf32/contractor/internal/artifacts/policy"
	"github.com/grauwolf32/contractor/internal/auditstore"
	"github.com/grauwolf32/contractor/internal/config/auditprofile"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/auditcontract"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// Proposal context is assembled only after ordinary inputs have real bindings.
// The native material-set owner supplies original identities for accounting;
// models see exact local refs, never new access from a descriptor's text.
func materializeProposalContext(ctx context.Context, service *artifacts.Service, intent auditstore.RunCreationIntent, p auditRunCreate, runID string, prepared *artifacts.PreparedInputs) error {
	binding := p.Program.Workflows[intent.Execution.WorkflowRole]
	target, err := auditprofile.ResolveProposalTarget(p.Workflow, binding)
	if err != nil {
		return err
	}
	if target == nil {
		return nil
	}
	scope, _ := artifacts.RunScope(runID)
	value := auditcontract.ProposalContext{Schema: auditcontract.ProposalContextSchema, RunID: runID, Program: p.Program, RemainingBudget: intent.ProposalBudget, Materials: map[string]auditcontract.Material{}, InputSources: map[string]auditcontract.Material{}}
	for handle, material := range prepared.Materials {
		value.Materials[handle] = material.Local
		value.InputSources[handle] = material.Source
	}

	var labels observationLabels
	for _, source := range intent.Observations {
		key := "observation-" + strings.TrimPrefix(contentdigest.Bytes([]byte(source.TaskID)), "sha256:")
		if source.Result != nil {
			key = contracts.MaterialHandle(*source.Result)
			if _, exists := value.Materials[key]; !exists {
				return ErrInvalid
			}
		}
		item := auditcontract.ProposalObservation{TaskID: source.TaskID, Workflow: source.Workflow, Key: key, Hypothesis: source.Hypothesis}
		if source.Result != nil && p.Program.Workflows[source.Workflow].Outputs["result"] != "" {
			for _, candidate := range source.Inputs {
				if candidate.Local.Namespace == "inputs" {
					slot, ok := p.sourceWorkflows[source.Workflow].Inputs[candidate.Local.Name]
					if !ok || slot.MaterialSet {
						continue
					}
				}
				if err := labels.add(&item, candidate, intent); err != nil {
					return err
				}
			}
		}
		if source.GapCode != nil {
			item.Gap = *source.GapCode
		}
		value.Observations = append(value.Observations, item)
	}
	data, err := strictjson.Canonical(value)
	if err != nil {
		return err
	}
	if len(data) > auditcontract.MaximumDocumentBytes {
		for i := range value.Observations {
			value.Observations[i].DirectInputs = nil
		}
		data, err = strictjson.Canonical(value)
		if err != nil {
			return err
		}
	}
	data, err = auditcontract.Decode(data, nil)
	if err != nil {
		return err
	}
	written, err := service.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: "inputs", Name: target.ContextSlot}, artifacts.Payload{MediaType: "application/json", Data: data})
	if err != nil {
		return err
	}
	prepared.Inputs[target.ContextSlot] = contracts.ExactContent(written.Ref, written.MediaType, data)
	roles := auditcontract.ProposalBinding{Schema: auditcontract.ProposalBindingSchema, RunID: runID, Context: written.Ref, Result: target.Result}
	data, err = strictjson.Canonical(roles)
	if err != nil {
		return err
	}
	_, err = service.CreateFrozen(ctx, scope, contracts.ArtifactRef{Namespace: artifactpolicy.AuditContextNamespace, Name: auditcontract.ProposalBindingName}, artifacts.Payload{MediaType: "application/json", Data: data})
	return err
}

// Candidate keys identify the exact assigned or retained copy. An input alone
// is never evidence. Runtime intersects these keys with each verified item.
type observationLabels struct {
	bindings  map[[4]string]int
	revisions map[string]int
}

func (l *observationLabels) add(item *auditcontract.ProposalObservation, input auditstore.ObservationInput, intent auditstore.RunCreationIntent) error {
	m := input.Original
	if m.Validate() != nil || input.Local.ValidateExact() != nil || input.CreatedUS <= 0 ||
		(m.ScopeKind != "project" || m.ScopeID != intent.ProjectID) && (m.ScopeKind != "user" || m.ScopeID != intent.OwnerID) {
		return ErrInvalid
	}
	if l.bindings == nil {
		l.bindings = map[[4]string]int{}
		l.revisions = map[string]int{}
	}
	key := [4]string{m.ScopeKind, m.ScopeID, m.Ref.Namespace, m.Ref.Name}
	rev := contracts.MaterialHandle(m)
	if l.revisions[rev] == 0 {
		if len(l.revisions) == contracts.MaxSelectedMaterials {
			return nil
		}
		l.revisions[rev] = len(l.revisions) + 1
	}
	if l.bindings[key] == 0 {
		l.bindings[key] = len(l.bindings) + 1
	}
	if item.DirectInputs == nil {
		item.DirectInputs = map[string]auditcontract.ObservationOrigin{}
	}
	origin := auditcontract.ObservationOrigin{Binding: l.bindings[key], Revision: l.revisions[rev], CreatedUS: input.CreatedUS}
	add := func(m auditcontract.Material) error {
		if m.Validate() != nil {
			return ErrInvalid
		}
		handle := contracts.MaterialHandle(m)
		if prior, ok := item.DirectInputs[handle]; ok && prior != origin {
			return ErrInvalid
		}
		if len(item.DirectInputs) < contracts.MaxSelectedMaterials {
			item.DirectInputs[handle] = origin
		}
		return nil
	}
	// Collection translates an assigned Run input back to its exact
	// Task material. Receipt-based evidence instead cites the frozen copy.
	if input.Copy != nil {
		copy := m
		copy.ScopeKind, copy.ScopeID, copy.Ref = "audit", intent.Execution.AuditID, *input.Copy
		if err := add(copy); err != nil {
			return err
		}
	}
	if input.Assigned != nil {
		m.ScopeKind, m.ScopeID, m.Ref = "audit", intent.Execution.AuditID, *input.Assigned
	}
	return add(m)
}
