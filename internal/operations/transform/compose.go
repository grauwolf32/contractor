package transform

import (
	"context"
	"fmt"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// Cite the sorted originals but read only their verified local forks.
func (m *module) readMarkdownSet(ctx context.Context, t stageTx, runID string, inputs map[string]artifactops.Input, selection artifacts.InputMapping) error {
	sections, err := artifactops.MarkdownSections(selection.Members)
	if err != nil {
		return invalid()
	}
	names := make([]string, len(sections))
	pins := make([]contracts.ExactArtifact, len(sections))
	for i, source := range sections {
		local, ok := selection.LocalMembers[contracts.MaterialHandle(source)]
		if !ok {
			return invalid()
		}
		names[i] = fmt.Sprintf("part-%02d", i+1)
		pins[i] = local.Exact()
		inputs[names[i]] = artifactops.Input{Exact: source.Exact()}
	}
	return m.readMarkdown(ctx, t, runID, inputs, names, pins)
}

func (m *module) readMarkdown(ctx context.Context, t stageTx, runID string, inputs map[string]artifactops.Input, names []string, pins []contracts.ExactArtifact) error {
	if _, err := artifactops.MarkdownSize(inputs); err != nil {
		return invalid()
	}
	scope, err := artifacts.RunScope(runID)
	if err != nil {
		return err
	}
	data, err := readVerifiedBatch(ctx, m.storage.Repository(t.tx), scope, pins)
	if err != nil {
		return err
	}
	for i, name := range names {
		inputs[name] = artifactops.Input{Exact: inputs[name].Exact, Data: data[i]}
	}
	return nil
}
