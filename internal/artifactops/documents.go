// Package artifactops owns bounded transformations of exact Run documents.
// These functions never resolve references or select a storage scope.
package artifactops

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

type Input struct {
	Exact contracts.ExactArtifact
	Data  []byte
}

type manifest struct {
	Schema  string                             `json:"schema" strictjson:"required"`
	RunID   string                             `json:"runId" strictjson:"required"`
	Entries map[string]contracts.ExactArtifact `json:"entries" strictjson:"required"`
}

var ErrManifestMismatch = errors.New("manifest mismatch")

const manifestSchema = "contractor.artifact-manifest.v1"

func Manifest(runID string, inputs map[string]Input) ([]byte, error) {
	m := manifest{manifestSchema, runID, map[string]contracts.ExactArtifact{}}
	for name, in := range inputs {
		m.Entries[name] = in.Exact
	}
	return json.Marshal(m)
}

// ManifestPolicy selects the files to compare. Only a subset check may
// accept an absent manifest. A supplied manifest must always be valid.
type ManifestPolicy struct {
	Subset   bool
	Optional bool
}

// CheckManifest verifies the selected content without following supplied
// references. A match with an owner-supplied manifest cannot prove authorship.
func CheckManifest(inputs map[string]Input, policy ManifestPolicy) ([]byte, error) {
	in, supplied := inputs["manifest"]
	if len(inputs) > contracts.MaxSelectedMaterials || policy.Optional && !policy.Subset || !supplied && !policy.Optional {
		return nil, contracts.Invalidf("invalid manifest selection")
	}
	result := struct {
		Status   string                             `json:"status"`
		RunID    string                             `json:"manifestRunId,omitempty"`
		Manifest *contracts.ExactArtifact           `json:"manifest,omitempty"`
		Compared map[string]contracts.ExactArtifact `json:"compared"`
	}{Status: "unverified", Compared: map[string]contracts.ExactArtifact{}}
	for k, item := range inputs {
		if !contracts.ValidName(k) || !item.Exact.HasMetadata() || item.Exact.Validate() != nil {
			return nil, contracts.Invalidf("invalid selected descriptor")
		}
		if k != "manifest" {
			result.Compared[k] = item.Exact
		}
	}
	if len(result.Compared) == 0 {
		return nil, contracts.Invalidf("no files to verify")
	}
	if !supplied {
		return json.Marshal(result)
	}
	if in.Exact.MediaType != "application/json" || len(in.Data) > contracts.MaxMaterialDescriptorBytes {
		return nil, contracts.Invalidf("invalid manifest payload")
	}
	var m manifest
	if strictjson.DecodeNonNull(in.Data, &m) != nil || m.Schema != manifestSchema || !contracts.ValidResourceID(m.RunID) || len(m.Entries) > contracts.MaxSelectedMaterials {
		return nil, contracts.Invalidf("invalid manifest")
	}
	if !policy.Subset && len(m.Entries) != len(result.Compared) {
		return nil, ErrManifestMismatch
	}
	// ExactArtifact permits digest-only records elsewhere. Even for a
	// subset, an absent size must never match an empty file.
	var sizes struct {
		Entries map[string]struct {
			Size *int64 `json:"sizeBytes"`
		} `json:"entries"`
	}
	if json.Unmarshal(in.Data, &sizes) != nil {
		return nil, ErrManifestMismatch
	}
	for k, v := range m.Entries {
		if !contracts.ValidName(k) || sizes.Entries[k].Size == nil || !v.HasMetadata() || v.Validate() != nil {
			return nil, contracts.Invalidf("invalid manifest entry")
		}
	}
	for k, v := range result.Compared {
		old, ok := m.Entries[k]
		if !ok || old.Digest != v.Digest || old.MediaType != v.MediaType || old.SizeBytes != v.SizeBytes {
			return nil, ErrManifestMismatch
		}
	}
	result.Status = "matched"
	if policy.Subset {
		result.RunID = m.RunID
	} else {
		result.Manifest = &in.Exact
	}
	return json.Marshal(result)
}

func Archive(ctx context.Context, runID string, inputs map[string]Input) ([]byte, error) {
	data, err := Manifest(runID, inputs)
	if err != nil {
		return nil, err
	}
	var buf bytes.Buffer
	writer := zip.NewWriter(&buf)
	write := func(name string, data []byte) error {
		if err := ctx.Err(); err != nil {
			return err
		}
		if len(data) > contracts.MaxArtifactPayloadBytes-buf.Len() {
			return contracts.Invalidf("archive exceeds artifact budget")
		}
		dst, err := writer.CreateHeader(&zip.FileHeader{Name: name, Method: zip.Store})
		if err != nil {
			return err
		}
		_, err = dst.Write(data)
		return err
	}
	if err := write("manifest.json", data); err != nil {
		return nil, err
	}
	for _, name := range slices.Sorted(maps.Keys(inputs)) {
		if !contracts.ValidName(name) {
			return nil, contracts.Invalidf("invalid archive slot")
		}
		if err := write("artifacts/"+name, inputs[name].Data); err != nil {
			return nil, err
		}
	}
	if err := writer.Close(); err != nil {
		return nil, err
	}
	if buf.Len() > contracts.MaxArtifactPayloadBytes {
		return nil, contracts.Invalidf("archive exceeds artifact budget")
	}
	return buf.Bytes(), nil
}

func text(in Input) bool {
	mt := in.Exact.MediaType
	return (strings.HasPrefix(mt, "text/") || mt == "application/json" || mt == "application/yaml") && utf8.Valid(in.Data) && !bytes.Contains(in.Data, []byte{0})
}

const contentsHeading = "# Contents\n\n"

func markdownHeadings(index int, name string, source contracts.ExactArtifact) (string, string) {
	link := fmt.Sprintf("- [%s](#section-%d)\n", name, index)
	header := fmt.Sprintf("\n<a id=\"section-%d\"></a>\n\n## %s\n\nSource `%s/%s` · revision `%s` · `%s`\n\n", index, name, source.Ref.Namespace, source.Ref.Name, *source.Ref.Revision, source.Digest)
	return link, header
}

// MarkdownSize checks both kinds of section source before any body read.
// Citations, anchors and the contents list count toward the output limit.
func MarkdownSize(inputs map[string]Input) (int, error) {
	if len(inputs) == 0 || len(inputs) > contracts.MaxSelectedMaterials {
		return 0, contracts.Invalidf("invalid Markdown section count")
	}
	total := int64(len(contentsHeading))
	for i, name := range slices.Sorted(maps.Keys(inputs)) {
		source := inputs[name].Exact
		if !contracts.ValidName(name) || source.MediaType != "text/markdown" || source.Validate() != nil {
			return 0, contracts.Invalidf("invalid Markdown section")
		}
		link, header := markdownHeadings(i+1, name, source)
		total += int64(len(link) + len(header) + 1)
		if source.SizeBytes > contracts.MaxArtifactPayloadBytes-total {
			return 0, contracts.Invalidf("document exceeds artifact budget")
		}
		total += source.SizeBytes
	}
	return int(total), nil
}

func Compose(inputs map[string]Input) ([]byte, error) {
	size, err := MarkdownSize(inputs)
	if err != nil {
		return nil, err
	}
	names := slices.Sorted(maps.Keys(inputs))
	headers := make([]string, len(names))
	var out bytes.Buffer
	out.Grow(size)
	out.WriteString(contentsHeading)
	for i, name := range names {
		in := inputs[name]
		if int64(len(in.Data)) != in.Exact.SizeBytes || !text(in) {
			return nil, contracts.Invalidf("invalid Markdown input or size")
		}
		link, header := markdownHeadings(i+1, name, in.Exact)
		out.WriteString(link)
		headers[i] = header
	}
	for i, name := range names {
		out.WriteString(headers[i])
		out.Write(inputs[name].Data)
		out.WriteByte('\n')
	}
	return out.Bytes(), nil
}

// MarkdownSections selects exact source revisions before the caller reads
// any section bodies. A set has no positional order.
func MarkdownSections(members []contracts.MaterialDescriptor) ([]contracts.MaterialDescriptor, error) {
	var selected []contracts.MaterialDescriptor
	var total int64
	for _, m := range members {
		if m.MediaType != "text/markdown" {
			continue
		}
		if m.SizeBytes > contracts.MaxArtifactPayloadBytes-total {
			return nil, contracts.Invalidf("Markdown sections exceed the artifact budget")
		}
		total += m.SizeBytes
		selected = append(selected, m)
	}
	if len(selected) == 0 {
		return nil, contracts.Invalidf("selection has no Markdown sections")
	}
	slices.SortFunc(selected, func(a, b contracts.MaterialDescriptor) int {
		if d := strings.Compare(a.Ref.Namespace, b.Ref.Namespace); d != 0 {
			return d
		}
		if d := strings.Compare(a.Ref.Name, b.Ref.Name); d != 0 {
			return d
		}
		if d := strings.Compare(*a.Ref.Revision, *b.Ref.Revision); d != 0 {
			return d
		}
		return strings.Compare(contracts.MaterialKey(a), contracts.MaterialKey(b))
	})
	return selected, nil
}
