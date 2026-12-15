package transform

import (
	"context"
	"fmt"

	"github.com/grauwolf32/contractor/internal/artifactops"
	"github.com/grauwolf32/contractor/internal/artifacts"
	"github.com/grauwolf32/contractor/internal/contracts"
)

// Only checked local forks can supply bytes. Original descriptors are used
// for stable order and citations, never as read capabilities.
func readMarkdown(ctx context.Context, service *artifacts.Service, runID string, selection artifacts.InputMapping, inputs map[string]artifactops.Input) error {
	sections, err := artifactops.MarkdownSections(selection.Members)
	if err != nil {
		return invalid()
	}
	for i, source := range sections {
		inputs[fmt.Sprintf("part-%02d", i+1)] = artifactops.Input{Exact: source.Exact()}
	}
	if _, err := artifactops.MarkdownSize(inputs); err != nil {
		return invalid()
	}
	store, err := service.Run(runID)
	if err != nil {
		return err
	}
	for i, source := range sections {
		if err := ctx.Err(); err != nil {
			return err
		}
		local, ok := selection.LocalMembers[contracts.MaterialHandle(source)]
		if !ok {
			return invalid()
		}
		read, err := store.ReadExact(ctx, local.Exact())
		if err != nil {
			return err
		}
		inputs[fmt.Sprintf("part-%02d", i+1)] = artifactops.Input{Exact: source.Exact(), Data: read.Payload.Data}
	}
	return nil
}
