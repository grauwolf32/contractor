package scheduler

import (
	"context"
	"errors"

	"github.com/grauwolf32/contractor/internal/artifacts"
	artifactpostgres "github.com/grauwolf32/contractor/internal/artifacts/postgres"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/runstore"
)

var errDocumentConflict = errors.New("Project document changed after the selected revision")

// The entry Stage selects the only writable binding. Subsequent passes read
// Run-local copies. Their context must never redirect the Project write.
type documentCheckpoint struct {
	projectID, input, output, target string
	first                            bool
	seed                             *contracts.ArtifactRef
}

func documentPublication(run runstore.WorkflowRun, workflow executableWorkflow, execution runstore.StageExecution) (map[string]resolved.ArtifactSlot, *documentCheckpoint) {
	w := workflow.workflow
	outputs := resolved.CloneArtifactSlots(w.Outputs)
	entry := w.Stages[w.EntryStage].Context
	if run.ProjectID == nil || run.PublicationMode != runstore.PublicationOrdinary || len(entry.Documents) != 1 || entry.Documents[0].ProjectOutput == "" {
		return outputs, nil
	}
	doc := entry.Documents[0]
	// A final result is still bound and frozen in the Run. It must not
	// manufacture another Project copy or report a create-only collision.
	for _, name := range []string{doc.ProjectOutput, "draft_" + doc.ProjectOutput} {
		if slot, ok := outputs[name]; ok {
			slot.ProjectMaterial = nil
			outputs[name] = slot
		}
	}
	if len(workflow.stage.Context.Documents) != 1 || workflow.stage.Context.Documents[0].ProjectOutput == "" {
		return outputs, nil
	}
	c := &documentCheckpoint{projectID: *run.ProjectID, input: entry.Artifacts[doc.Artifact].Name, output: doc.ProjectOutput, target: doc.Target, first: workflow.stageName == w.EntryStage}
	if c.first {
		c.seed = execution.StageContext.Artifacts[doc.Artifact].Artifact
	}
	return outputs, c
}

// save runs in the Stage acceptance transaction under the Run and Stage
// locks. The accepted result is the receipt. Recovery can never commit the
// same Stage twice, even if a response was lost after COMMIT.
func (c documentCheckpoint) save(ctx context.Context, repo *artifactpostgres.Repository, runID string, source contracts.ArtifactRef) error {
	if source.ValidateExact() != nil || source.Name != c.target {
		return artifacts.ErrInvalidName
	}
	service := artifacts.NewService(repo)
	run, err := service.Run(runID)
	if err != nil {
		return err
	}
	edges, err := run.DescribeForkSources(ctx, "inputs", []string{c.input}, artifacts.LineageInputFork)
	if err != nil {
		return err
	}
	target := contracts.ArtifactRef{Namespace: outputsNamespace, Name: c.output}
	var expected *string
	if len(edges) > 0 {
		e := edges[0]
		if len(edges) != 1 || e.SourceScope != artifacts.ScopeProject || e.SourceScopeID != c.projectID || e.Source.ValidateExact() != nil ||
			(c.first && (c.seed == nil || !e.Target.SameExact(*c.seed))) {
			return artifacts.ErrInvalidScope
		}
		target.Namespace, target.Name, expected = e.Source.Namespace, e.Source.Name, e.Source.Revision
	} else if c.seed != nil {
		return artifacts.ErrInvalidScope
	}
	if !c.first {
		revision, err := repo.CheckpointHead(ctx, c.projectID, target, runID, c.target)
		if err != nil {
			return err
		}
		expected = &revision
	}
	from, err := artifacts.RunScope(runID)
	if err != nil {
		return err
	}
	to, err := artifacts.ProjectScope(c.projectID)
	if err != nil {
		return err
	}
	_, err = service.Fork(ctx, artifacts.Fork{Kind: artifacts.LineageProjectOutputPublish, ProjectCheckpoint: true, Source: from, SourceRef: source, Target: to, TargetRef: target, ExpectedRevision: expected})
	return err
}
