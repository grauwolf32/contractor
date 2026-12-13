package planner

import (
	"context"
	"fmt"

	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

// validateCandidate checks result names, then verifies each result artifact
// in result-name order, so a candidate with several invalid artifacts is
// always rejected for the same one (PLN-R118).
func validateCandidate(
	ctx context.Context,
	runID string,
	contract map[string]resolved.ArtifactSlot,
	result stageresult.StageContentResult,
	inspector ArtifactInspector,
) *Error {
	if err := result.Validate(); err != nil {
		return NewError(
			"invalid_worker_result", "Worker returned an invalid stageresult.StageContentResult", false, err,
		)
	}
	slots, violation := (resolved.StageResultContract{Artifacts: contract}).OrderedSlots(result)
	if violation != nil {
		name := violation.Name
		if !violation.MissingRequired {
			return NewError("result_contract_violation", fmt.Sprintf("Worker returned undeclared result artifact %q", name), false, nil)
		}
		failure := NewError("result_contract_violation", fmt.Sprintf("Worker omitted required result artifact %q", name), false, nil)
		failure.Feedback = &contracts.ResultArtifactFeedback{Kind: "missing_required", Slot: &name}
		return failure
	}
	for _, slot := range slots {
		name, ref := slot.Name, slot.Ref
		if slot.Reserved() {
			return NewError(
				"result_contract_violation",
				fmt.Sprintf("Result artifact %q identifies a reserved Memory binding", name),
				false,
				nil,
			)
		}
		metadata, err := inspector.Inspect(ctx, runID, ref.Clone())
		if err != nil {
			if artifacts.IsExactReferenceRejection(err) {
				return NewError(
					"result_contract_violation",
					fmt.Sprintf("Result artifact %q does not identify an exact revision in the RunScope", name),
					false,
					err,
				)
			}
			return NewError(
				"result_artifact_unavailable",
				fmt.Sprintf("Result artifact %q could not be verified", name),
				true,
				err,
			)
		}
		if !slot.Accepts(metadata.MediaType) {
			failure := NewError(
				"result_contract_violation",
				fmt.Sprintf("Result artifact %q has an incompatible media type", name),
				false,
				nil,
			)
			if allowed := slot.MediaTypes; len(allowed) != 0 {
				feedback := contracts.ResultArtifactFeedback{Kind: "wrong_media", Slot: &name, Expected: &allowed[0], Actual: &metadata.MediaType}
				if feedback.Validate() == nil {
					failure.Feedback = &feedback
				}
			}
			return failure
		}
	}
	return nil
}

// ValidateCandidate checks a Planner candidate against the immutable Stage
// result contract without accepting or advancing any Artifact binding.
func ValidateCandidate(
	ctx context.Context,
	runID string,
	contract map[string]resolved.ArtifactSlot,
	result stageresult.StageContentResult,
	inspector ArtifactInspector,
) *Error {
	return validateCandidate(ctx, runID, contract, result, inspector)
}
