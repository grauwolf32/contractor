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

var ErrManifestMismatch = errors.New("analysis manifest mismatch")

const manifestSchema = "contractor.artifact-manifest.v1"

func Manifest(runID string, inputs map[string]Input) ([]byte, error) {
	m := manifest{manifestSchema, runID, map[string]contracts.ExactArtifact{}}
	for name, in := range inputs {
		m.Entries[name] = in.Exact
	}
	return json.Marshal(m)
}

// Check compares selected bytes against a supplied manifest. An owner may
// upload any manifest, so even a match is not producer authentication.
func Check(inputs map[string]Input) ([]byte, error) {
	return check(inputs, false)
}

// CheckManifest compares an independent manifest with the entire named set.
// Only the descriptors of the current selection are authoritative.
func CheckManifest(inputs map[string]Input) ([]byte, error) {
	if _, ok := inputs["manifest"]; !ok || len(inputs) < 2 || len(inputs) > contracts.MaxSelectedMaterials {
		return nil, contracts.Invalidf("invalid manifest selection")
	}
	return check(inputs, true)
}

func check(inputs map[string]Input, complete bool) ([]byte, error) {
	result := struct {
		Status   string                             `json:"status"`
		RunID    string                             `json:"manifestRunId,omitempty"`
		Manifest *contracts.ExactArtifact           `json:"manifest,omitempty"`
		Compared map[string]contracts.ExactArtifact `json:"compared"`
	}{Status: "unverified", Compared: map[string]contracts.ExactArtifact{}}
	for k, in := range inputs {
		if complete && (!contracts.ValidName(k) || !in.Exact.HasMetadata() || in.Exact.Validate() != nil) {
			return nil, contracts.Invalidf("invalid selected descriptor")
		}
		if k != "manifest" {
			result.Compared[k] = in.Exact
		}
	}
	if in, ok := inputs["manifest"]; ok {
		var m manifest
		if in.Exact.MediaType != "application/json" || len(in.Data) > contracts.MaxMaterialDescriptorBytes {
			return nil, contracts.Invalidf("invalid manifest payload")
		}
		decode := strictjson.Decode
		if complete {
			decode = strictjson.DecodeNonNull
		}
		if decode(in.Data, &m) != nil || m.Schema != manifestSchema || !contracts.ValidResourceID(m.RunID) || len(m.Entries) > contracts.MaxSelectedMaterials {
			return nil, contracts.Invalidf("invalid analysis manifest")
		}
		if complete && len(m.Entries) != len(result.Compared) {
			return nil, ErrManifestMismatch
		}
		// ExactArtifact also supports digest-only records. For a complete
		// comparison a missing byte count cannot stand in for an empty file.
		if complete {
			var sizes struct {
				Entries map[string]struct {
					Size *int64 `json:"sizeBytes"`
				} `json:"entries"`
			}
			if json.Unmarshal(in.Data, &sizes) != nil {
				return nil, ErrManifestMismatch
			}
			for k := range m.Entries {
				if sizes.Entries[k].Size == nil {
					return nil, ErrManifestMismatch
				}
			}
		}
		for k, v := range m.Entries {
			if !contracts.ValidName(k) || !v.HasMetadata() || v.Validate() != nil {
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
		if complete {
			result.Manifest = &in.Exact
		} else {
			result.RunID = m.RunID
		}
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

func Compose(inputs map[string]Input) ([]byte, error) {
	var out bytes.Buffer
	names := slices.Sorted(maps.Keys(inputs))
	out.WriteString("# Contents\n\n")
	for i, name := range names {
		if !contracts.ValidName(name) {
			return nil, contracts.Invalidf("invalid document slot")
		}
		fmt.Fprintf(&out, "- [%s](#section-%d)\n", name, i+1)
	}
	for i, name := range names {
		in := inputs[name]
		if in.Exact.MediaType != "text/markdown" || !text(in) || len(in.Data) > contracts.MaxArtifactPayloadBytes-out.Len() {
			return nil, contracts.Invalidf("invalid Markdown input or size")
		}
		fmt.Fprintf(&out, "\n<a id=\"section-%d\"></a>\n\n## %s\n\nSource `%s/%s` · revision `%s` · `%s`\n\n", i+1, name, in.Exact.Ref.Namespace, in.Exact.Ref.Name, *in.Exact.Ref.Revision, in.Exact.Digest)
		out.Write(in.Data)
		out.WriteString("\n")
	}
	if out.Len() > contracts.MaxArtifactPayloadBytes {
		return nil, contracts.Invalidf("document exceeds artifact budget")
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
