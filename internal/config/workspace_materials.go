package config

import (
	"fmt"

	"go.yaml.in/yaml/v4"
)

// Explicit null must not silently disable the restricted material profile.
func (s *stageContextSource) UnmarshalYAML(node *yaml.Node) error {
	type plain stageContextSource
	if err := node.Load((*plain)(s), yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
		return err
	}
	if s.Documents == nil && yamlMappingHasKey(node, "documents") {
		return fmt.Errorf("context.documents must not be null")
	}
	return nil
}

func (s *workspaceContextSource) UnmarshalYAML(node *yaml.Node) error {
	type plain workspaceContextSource
	if err := node.Load((*plain)(s), yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
		return err
	}
	if s.Files == nil && yamlMappingHasKey(node, "files") {
		return fmt.Errorf("context.workspace.files must not be null")
	}
	return nil
}
