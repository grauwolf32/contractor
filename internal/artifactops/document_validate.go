package artifactops

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/documentyaml"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
	"go.yaml.in/yaml/v4"
	"go.yaml.in/yaml/v4/plugin/limit"
)

const (
	maxSyntaxDepth = 64
	maxSyntaxNodes = 250000
)

// ValidateStructuredDocument reports the exact selection without serializing its values.
// No parser diagnostic, tag or document content crosses this boundary.
func ValidateStructuredDocument(ctx context.Context, in Input) ([]byte, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	valid := false
	if len(in.Data) <= MaxDocumentBytes && utf8.Valid(in.Data) {
		switch in.Exact.MediaType {
		case "application/json":
			_, err := decodeStructuredJSON(in.Data)
			valid = err == nil
		case "application/yaml":
			valid = validYAML(ctx, in.Data)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !valid {
		return nil, contracts.Invalidf("invalid structured document")
	}
	return json.Marshal(struct {
		Status   string                  `json:"status"`
		Document contracts.ExactArtifact `json:"document"`
	}{"valid", in.Exact})
}

// The syntax check and field merge share one bounded, lossless JSON reader.
func decodeStructuredJSON(data []byte) (any, error) {
	if !strictjson.ValidUnicodeEscapes(data) {
		return nil, strictjson.ErrInvalid
	}
	bounds := strictjson.Bounds{MaxDepth: maxSyntaxDepth, MaxNodes: maxSyntaxNodes, NamesAreNodes: true}
	return strictjson.DecodeBounded(data, bounds, func(s string) (json.Number, bool) { return json.Number(s), true })
}

func validYAML(ctx context.Context, data []byte) bool {
	loader, err := yaml.NewLoader(bytes.NewReader(data), yaml.WithUniqueKeys(), yaml.WithPlugin(limit.New(limit.AliasValue(0), limit.DepthValue(maxSyntaxDepth))))
	if err != nil {
		return false
	}
	var doc, trailing yaml.Node
	if loader.Load(&doc) != nil || doc.Kind != yaml.DocumentNode || len(doc.Content) != 1 {
		return false
	}
	// Inspect the syntax tree directly. Never construct or expand an alias.
	nodes := 0
	var visit func(*yaml.Node, int, bool) bool
	visit = func(n *yaml.Node, depth int, key bool) bool {
		nodes++
		if depth > maxSyntaxDepth || nodes > maxSyntaxNodes || ctx.Err() != nil || n.Anchor != "" || n.Style&yaml.TaggedStyle != 0 {
			return false
		}
		if key {
			_, ok := documentyaml.Key(n)
			return ok && n.Tag == "!!str"
		}
		if n.Kind == yaml.ScalarNode {
			_, ok := documentyaml.Scalar(n)
			return ok
		}
		if !documentyaml.Collection(n) || len(n.Content) > maxSyntaxNodes-nodes {
			return false
		}
		var seen map[string]bool
		if n.Kind == yaml.MappingNode {
			seen = make(map[string]bool, len(n.Content)/2)
		}
		for i, child := range n.Content {
			isKey := seen != nil && i%2 == 0
			if !visit(child, depth+1, isKey) {
				return false
			}
			if isKey {
				if seen[child.Value] {
					return false
				}
				seen[child.Value] = true
			}
		}
		return true
	}
	return visit(doc.Content[0], 1, false) && loader.Load(&trailing) == io.EOF
}
