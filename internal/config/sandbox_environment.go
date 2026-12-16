package config

import (
	"errors"
	"fmt"
	"os"

	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

// This operator file contains no registry location, credentials or mutable tags.
// A managed Workflow may only reference an installed selection.
func loadEnvironments(root string) (map[string]resolved.SandboxEnvironment, error) {
	b, err := readCatalogFile(root, "sandbox-environments.json")
	if errors.Is(err, os.ErrNotExist) {
		return nil, nil
	}
	if err != nil {
		return nil, err
	}
	var images []resolved.SandboxEnvironment
	if err := strictjson.DecodeNonNull(b, &images); err != nil {
		return nil, err
	}
	if len(images) == 0 || len(images) > 128 {
		return nil, fmt.Errorf("expected 1 to 128 environments")
	}
	out := make(map[string]resolved.SandboxEnvironment, len(images))
	for _, image := range images {
		if _, exists := out[image.Ref]; exists {
			return nil, fmt.Errorf("duplicate environment selector")
		}
		out[image.Ref] = image
	}
	return out, nil
}
