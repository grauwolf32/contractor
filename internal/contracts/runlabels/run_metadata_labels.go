// Package runlabels holds Run metadata labels: bounded descriptive key/value
// metadata of one WorkflowRun, shared by the public API, persistence, the
// private allocation wire and telemetry.
package runlabels

import (
	"regexp"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
)

const (
	MaxRunMetadataLabels     = 32
	MaxRunMetadataLabelKey   = 63
	MaxRunMetadataLabelValue = 256
	// Four child-specific audit.* labels may be added to every inherited map.
	MaxAuditLabels = MaxRunMetadataLabels - 4
)

var runMetadataLabelKeyPattern = regexp.MustCompile(`^[a-z][a-z0-9]*(?:[._-][a-z0-9]+)*$`)

// RunMetadataLabels is bounded immutable descriptive metadata for one
// WorkflowRun. A non-nil value is required on private wire DTOs.
type RunMetadataLabels map[string]string

// NormalizeRunMetadataLabels validates and detaches a caller-owned map. Nil is
// accepted at internal normalization boundaries and becomes an explicit empty
// map; wire DTO validation rejects nil so JSON always carries an object.
func NormalizeRunMetadataLabels(source map[string]string) (RunMetadataLabels, error) {
	labels := RunMetadataLabels(source)
	if err := labels.validate(); err != nil {
		return nil, err
	}
	return labels.Clone(), nil
}

func (labels RunMetadataLabels) validate() error {
	if len(labels) > MaxRunMetadataLabels {
		return contracts.Invalidf("Run metadata labels exceed %d entries", MaxRunMetadataLabels)
	}
	for key, value := range labels {
		if err := ValidateRunMetadataLabel(key, value); err != nil {
			return err
		}
	}
	return nil
}

// PlacementRequirements derives the reserved cloud/local paths from ordinary
// labels. An empty value selects the whole namespace; a value selects a child.
func (labels RunMetadataLabels) PlacementRequirements() ([]string, error) {
	if err := labels.validate(); err != nil {
		return nil, err
	}
	paths := make([]string, 0, 2)
	for _, namespace := range []string{"cloud", "local"} {
		if value, found := labels[namespace]; found {
			path := namespace
			if value != "" {
				path += "/" + value
			}
			paths = append(paths, path)
		}
	}
	return contracts.NormalizePlacementLabels(paths)
}

// NormalizeAuditLabels leaves room for child provenance and prevents the
// owner from shadowing system audit.* identities during inheritance.
func NormalizeAuditLabels(source map[string]string) (RunMetadataLabels, error) {
	labels, err := NormalizeRunMetadataLabels(source)
	if err != nil {
		return nil, err
	}
	if len(labels) > MaxAuditLabels {
		return nil, contracts.Invalidf("Audit labels exceed %d entries", MaxAuditLabels)
	}
	for key := range labels {
		if strings.HasPrefix(key, "audit.") {
			return nil, contracts.Invalidf("Audit label %q uses the reserved audit. namespace", key)
		}
	}
	if _, err := labels.PlacementRequirements(); err != nil {
		return nil, err
	}
	return labels, nil
}

// ValidateRunMetadataLabel checks one exact key/value pair against the shared
// public, persistence, private-wire and telemetry limits.
func ValidateRunMetadataLabel(key, value string) error {
	if !utf8.ValidString(key) || len(key) == 0 || len(key) > MaxRunMetadataLabelKey ||
		!runMetadataLabelKeyPattern.MatchString(key) {
		return contracts.Invalidf("Run metadata label key %q is invalid", key)
	}
	if strings.HasPrefix(key, "contractor.") {
		return contracts.Invalidf("Run metadata label key %q uses the reserved contractor. namespace", key)
	}
	if !utf8.ValidString(value) || len(value) > MaxRunMetadataLabelValue ||
		strings.ContainsRune(value, '\x00') {
		return contracts.Invalidf(
			"Run metadata label %q value must contain 0 to %d database-safe UTF-8 bytes",
			key, MaxRunMetadataLabelValue,
		)
	}
	return nil
}

func (labels RunMetadataLabels) Validate() error {
	if labels == nil {
		return contracts.Invalidf("runMetadataLabels must be an object")
	}
	_, err := NormalizeRunMetadataLabels(labels)
	return err
}

// Clone returns a non-nil detached map suitable for an explicit wire object.
func (labels RunMetadataLabels) Clone() RunMetadataLabels {
	result := make(RunMetadataLabels, len(labels))
	for key, value := range labels {
		result[key] = value
	}
	return result
}
