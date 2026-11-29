package config

import (
	"fmt"
	"github.com/grauwolf32/contractor/internal/config/resolved"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"go.yaml.in/yaml/v4"
)

const (
	maxManagedWorkflows     = 256
	maxManagedWorkflowBytes = 64 << 20
)

// validateManagedWorkflows shares startup and publication capacity accounting.
func (s *Snapshot) validateManagedWorkflows() error {
	count, size := 0, 0
	for key, workflow := range s.workflows {
		if s.configurationSource(configurationWorkflows, key) != ConfigurationSourceManaged {
			continue
		}
		count++
		encoded, err := resolved.EncodeResolvedWorkflowSnapshot(workflow)
		if err != nil {
			return err
		}
		size += len(encoded)
		if count > maxManagedWorkflows || size > maxManagedWorkflowBytes {
			return fmt.Errorf("%w: managed Workflow capacity exceeds %d versions or %d resolved bytes", ErrInvalidPublication, maxManagedWorkflows, maxManagedWorkflowBytes)
		}
	}
	return nil
}

func prepareWorkflowPublication(s *Snapshot, request PublicationRequest) (publicationCandidate, error) {
	if err := validatePublicationKey(request.IdempotencyKey); err != nil {
		return publicationCandidate{}, err
	}
	if request.ModelPolicy != nil || request.LLMGateway != nil || request.Name != "" || request.Version != "" {
		return publicationCandidate{}, fmt.Errorf("%w: Workflow requires only manifestYaml", ErrInvalidPublication)
	}
	document, err := decodeManifest[workflowDocument]([]byte(request.ManifestYAML), "manifestYaml")
	if err != nil {
		return publicationCandidate{}, fmt.Errorf("%w: %v", ErrInvalidPublication, err)
	}
	selector, err := validateEnvelope(document.APIVersion, document.Kind, workflowKind, document.Metadata)
	if err != nil {
		return publicationCandidate{}, fmt.Errorf("%w: %v", ErrInvalidPublication, err)
	}
	resolver := &loader{instructions: s.instructions, policies: s.policies, gateways: s.gateways, templates: s.templates}
	workflow, err := resolver.resolveWorkflow(selector, document.Spec)
	if err != nil {
		return publicationCandidate{}, fmt.Errorf("%w: %v", ErrInvalidPublication, err)
	}
	tree, err := decodeManifest[yaml.Node]([]byte(request.ManifestYAML), "manifestYaml")
	if err != nil {
		return publicationCandidate{}, fmt.Errorf("%w: %v", ErrInvalidPublication, err)
	}
	encoded, err := yaml.Marshal(&tree)
	if err != nil {
		return publicationCandidate{}, err
	}
	if len(encoded) > maximumCatalogFileBytes {
		return publicationCandidate{}, fmt.Errorf("%w: canonical Workflow exceeds file size limit", ErrInvalidPublication)
	}
	// Use precisely the restart resolver on the persisted representation, including
	// yaml.Node fields, before admitting a durable file.
	roundtrip, err := decodeManifest[workflowDocument](encoded, "canonical Workflow")
	if err != nil {
		return publicationCandidate{}, err
	}
	restored, err := resolver.resolveWorkflow(selector, roundtrip.Spec)
	if err != nil {
		return publicationCandidate{}, err
	}
	digest, err := contentdigest.JSON(workflow)
	if err != nil {
		return publicationCandidate{}, err
	}
	restoredDigest, err := contentdigest.JSON(restored)
	if err != nil {
		return publicationCandidate{}, err
	}
	if digest != restoredDigest {
		return publicationCandidate{}, fmt.Errorf("%w: canonical Workflow changes resolved content", ErrInvalidPublication)
	}
	return publicationCandidate{
		selector: selector, workflow: &workflow, canonicalYAML: encoded, requestDigest: digest, subtree: "workflows",
		resource: ConfigurationResource{Ref: ConfigurationRef{Kind: configurationWorkflows, Name: selector.ID, Version: selector.Version, Digest: digest}, Body: workflow, Source: ConfigurationSourceManaged},
	}, nil
}
