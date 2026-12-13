package planner

import (
	"context"
	"fmt"
	"slices"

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
	for batch := range slices.Chunk(slots, artifacts.MaxExactReadBatchSize) {
		// Never look up a reserved binding or a slot past it. Rejections in
		// the preceding prefix still win.
		end := len(batch)
		for index, slot := range batch {
			if slot.Reserved() {
				end = index
				break
			}
		}
		if failure := verifyResultBatch(ctx, runID, inspector, batch[:end]); failure != nil {
			return failure
		}
		if end < len(batch) {
			return NewError("result_contract_violation", fmt.Sprintf("Result artifact %q identifies a reserved Memory binding", batch[end].Name), false, nil)
		}
	}
	return nil
}

func verifyResultBatch(ctx context.Context, runID string, inspector ArtifactInspector, slots []resolved.ResultSlot) *Error {
	// Private result feedback already has descriptors in memory. Only the
	// production RunScope reader benefits from grouping multiple lookups.
	var batchErr error
	if service, ok := inspector.(*ArtifactServiceInspector); ok && len(slots) > 1 {
		values, err := service.inspectResultBatch(ctx, runID, slots)
		if err == nil {
			for i, slot := range slots {
				metadata, cause := exactResultMetadata(slot.Ref, values[i])
				if failure := verifyResultSlot(slot, metadata, cause); failure != nil {
					return failure
				}
			}
			return nil
		}
		if ctx.Err() != nil {
			return verifyResultSlot(slots[0], ArtifactMetadata{}, ctx.Err())
		}
		// A batch error has no ordinal. Preserve the ordered path on this
		// chunk to distinguish an earlier rejection from a later outage.
		// Even a successful diagnosis cannot turn the failed read into acceptance.
		batchErr = err
	}
	for _, slot := range slots {
		metadata, err := inspector.Inspect(ctx, runID, slot.Ref.Clone())
		if failure := verifyResultSlot(slot, metadata, err); failure != nil {
			return failure
		}
	}
	if batchErr != nil {
		return verifyResultSlot(slots[0], ArtifactMetadata{}, batchErr)
	}
	return nil
}

func verifyResultSlot(slot resolved.ResultSlot, metadata ArtifactMetadata, err error) *Error {
	name := slot.Name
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
