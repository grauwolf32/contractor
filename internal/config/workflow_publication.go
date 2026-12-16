package config

import (
	"errors"
	"fmt"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/apierror"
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
			return invalidWorkflowPublication(fmt.Errorf("managed Workflow capacity exceeds %d versions or %d resolved bytes", maxManagedWorkflows, maxManagedWorkflowBytes))
		}
	}
	return nil
}

func prepareWorkflowPublication(s *Snapshot, request PublicationRequest) (publicationCandidate, error) {
	if err := validatePublicationKey(request.IdempotencyKey); err != nil {
		return publicationCandidate{}, err
	}
	if request.ModelPolicy != nil || request.LLMGateway != nil || request.Name != "" || request.Version != "" {
		return publicationCandidate{}, invalidWorkflowPublication(fmt.Errorf("Workflow requires only manifestYaml"))
	}
	candidate, err := s.prepareWorkflowDocument(request.ManifestYAML)
	var field *workflowFieldError
	if errors.As(err, &field) {
		return publicationCandidate{}, invalidWorkflowPublication(err)
	}
	return candidate, err
}

// This preparation is pure. Only Publish checks the current roots, capacity,
// version conflicts and receipts and commits the resulting candidate.
func (s *Snapshot) prepareWorkflowDocument(source string) (publicationCandidate, error) {
	document, err := decodeManifest[workflowDocument]([]byte(source), "manifestYaml")
	if err != nil {
		return publicationCandidate{}, workflowField(err, "", "Check YAML syntax, aliases and Workflow fields.")
	}
	selector, err := validateEnvelope(document.APIVersion, document.Kind, workflowKind, document.Metadata)
	if err != nil {
		return publicationCandidate{}, workflowField(err, "", "Check apiVersion, kind and the Workflow name and version.")
	}
	resolver := &loader{environments: s.environments, workflows: s.workflows, instructions: s.instructions, policies: s.policies, gateways: s.gateways, templates: s.templates}
	workflow, err := resolver.resolveWorkflow(selector, document.Spec)
	if err != nil {
		return publicationCandidate{}, workflowField(err, "", "Check the Workflow definition and installed references.")
	}
	tree, err := decodeManifest[yaml.Node]([]byte(source), "manifestYaml")
	if err != nil {
		return publicationCandidate{}, workflowField(err, "", "Check the YAML structure and aliases.")
	}
	encoded, err := yaml.Marshal(&tree)
	if err != nil {
		return publicationCandidate{}, err
	}
	if len(encoded) > maximumCatalogFileBytes {
		return publicationCandidate{}, workflowField(fmt.Errorf("canonical Workflow exceeds file size limit"), "", "canonical Workflow exceeds file size limit")
	}
	// Use precisely the restart resolver on the persisted representation, including
	// yaml.Node fields, before admitting a durable file.
	roundtrip, err := decodeManifest[workflowDocument](encoded, "canonical Workflow")
	if err != nil {
		return publicationCandidate{}, workflowField(err, "", "Check the canonical YAML document.")
	}
	restored, err := resolver.resolveWorkflow(selector, roundtrip.Spec)
	if err != nil {
		return publicationCandidate{}, workflowField(err, "", "Check the resolved Workflow after YAML normalization.")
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
		return publicationCandidate{}, workflowField(fmt.Errorf("canonical Workflow changes resolved content"), "", "canonical Workflow changes resolved content")
	}
	return publicationCandidate{
		selector: selector, workflow: &workflow, canonicalYAML: encoded, requestDigest: digest, subtree: "workflows",
		resource: ConfigurationResource{Ref: ConfigurationRef{Kind: configurationWorkflows, Name: selector.ID, Version: selector.Version, Digest: digest}, Body: workflow, Source: ConfigurationSourceManaged},
	}, nil
}

// Only pure authored-YAML/resolver or capacity validation belongs here. Root
// checks, filesystem errors and loaded instruction content must never be exposed.
func invalidWorkflowPublication(reason error) error {
	message := "Workflow validation: " + strings.ToValidUTF8(reason.Error(), "�")
	if len(message) > 512 {
		end := 509
		for !utf8.RuneStart(message[end]) {
			end--
		}
		message = message[:end] + "..."
	}
	return apierror.Narrow(ErrInvalidPublication, apierror.InvalidRequest, message, apierror.WithMessage(message))
}
