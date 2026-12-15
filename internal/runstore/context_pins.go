package runstore

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"
	"sort"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// StageContextPin names an exact version required by attempt creation/resume.
type StageContextPin struct {
	Name string
	Ref  contracts.ArtifactRef
}

// Pins includes original inputs and all explicit saved continuation material.
// Private labels contain slashes, which authored aliases cannot contain.
func (s StageContextSnapshot) Pins() []StageContextPin {
	result := make([]StageContextPin, 0, len(s.Artifacts))
	for name, value := range s.Artifacts {
		if value.Artifact != nil {
			result = append(result, StageContextPin{Name: name, Ref: value.Artifact.Clone()})
		}
	}
	if a := s.Action; a != nil {
		for i, ref := range a.Pins {
			result = append(result, StageContextPin{Name: fmt.Sprintf("call/%03d", i), Ref: ref.Clone()})
		}
	}
	if value := s.Continuation; value != nil {
		result = append(result, StageContextPin{Name: "continuation/summary", Ref: value.SummaryArtifact.Clone()})
		for name, ref := range value.Artifacts {
			result = append(result, StageContextPin{Name: "continuation/result/" + name, Ref: ref.Clone()})
		}
	}
	sort.Slice(result, func(i, j int) bool { return result[i].Name < result[j].Name })
	return result
}

// RequireContextPins locks by alias for initial admission, automatic
// progression and manual resume. Pins() already supplies this order.
func RequireContextPins(ctx context.Context, store *artifactpostgres.TxRepository, scope artifacts.Scope, pins []StageContextPin) error {
	compare := func(a, b StageContextPin) int { return cmp.Compare(a.Name, b.Name) }
	if !slices.IsSortedFunc(pins, compare) {
		pins = slices.Clone(pins)
		slices.SortFunc(pins, compare)
	}
	refs := make([]contracts.ArtifactRef, len(pins))
	for i, pin := range pins {
		refs[i] = pin.Ref
	}
	locked, err := store.RequireRevisions(ctx, scope, refs)
	if err != nil && locked < len(pins) && errors.Is(err, artifacts.ErrArtifactNotFound) {
		return fmt.Errorf("require StageContext artifact %q: %w", pins[locked].Name, err)
	}
	return err
}
