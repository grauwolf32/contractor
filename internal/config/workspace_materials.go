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
	if len(s.Documents) == 1 {
		var raw struct {
			Documents []map[string]yaml.Node `yaml:"documents"`
		}
		if err := node.Decode(&raw); err != nil {
			return err
		}
		if len(raw.Documents) == 1 {
			if field, ok := raw.Documents[0]["projectOutput"]; ok && (field.ShortTag() != "!!str" || s.Documents[0].ProjectOutput == "") {
				return fmt.Errorf("projectOutput requires a nonempty output name")
			}
		}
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
	if s.Sets == nil && yamlMappingHasKey(node, "sets") {
		return fmt.Errorf("context.workspace.sets must not be null")
	}
	if s.Sources == nil && yamlMappingHasKey(node, "sources") {
		return fmt.Errorf("context.workspace.sources must not be null")
	}
	if s.Files == nil && yamlMappingHasKey(node, "files") {
		return fmt.Errorf("context.workspace.files must not be null")
	}
	return nil
}

func (s *workspaceFileSource) UnmarshalYAML(node *yaml.Node) error {
	type plain workspaceFileSource
	if err := node.Load((*plain)(s), yaml.WithKnownFields(), yaml.WithUniqueKeys()); err != nil {
		return err
	}
	if s.Output == "" && yamlMappingHasKey(node, "output") {
		return fmt.Errorf("omit output for a read-only workspace file")
	}
	return nil
}
