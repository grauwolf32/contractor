package artifactops

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"reflect"

	"github.com/grauwolf32/contractor/internal/contracts"
)

// ErrJSONMergeConflict deliberately contains neither keys nor values.
var ErrJSONMergeConflict = errors.New("incompatible changes to the same JSON field")

// MergeJSON combines three complete objects. Only the private decoded left
// tree is edited. A conflict discards it without exposing a partial result.
func MergeJSON(ctx context.Context, base, left, right Input) ([]byte, error) {
	var objects [3]map[string]any
	for i, in := range [...]Input{base, left, right} {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if in.Exact.MediaType != "application/json" || ValidateDocument(in) != nil {
			return nil, contracts.Invalidf("invalid JSON merge input")
		}
		value, err := decodeStructuredJSON(in.Data)
		obj, ok := value.(map[string]any)
		if err != nil || !ok {
			return nil, contracts.Invalidf("expected a JSON object")
		}
		objects[i] = obj
	}
	changed, err := mergeObject(ctx, objects[0], objects[1], objects[2])
	if err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if !changed {
		return bytes.Clone(left.Data), nil
	}
	// encoding/json sorts string keys and preserves json.Number tokens. A
	// union of individually valid inputs may exceed the byte or node budget.
	data, err := json.Marshal(objects[1])
	if err != nil || len(data) >= MaxDocumentBytes {
		return nil, contracts.Invalidf("JSON merge exceeds byte budget")
	}
	data = append(data, '\n')
	if _, err := decodeStructuredJSON(data); err != nil {
		return nil, contracts.Invalidf("JSON merge exceeds syntax budget")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return data, nil
}

// Recurse only into objects present in all three versions. Other subtrees
// (including whole arrays) are compared as units, never at every ancestor.
// The presence flags distinguish a deleted member from an explicit null.
func mergeObject(ctx context.Context, base, left, right map[string]any) (bool, error) {
	changed := false
	for name, old := range base {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		a, hasLeft := left[name]
		b, hasRight := right[name]
		parent, baseObject := old.(map[string]any)
		current, leftObject := a.(map[string]any)
		proposed, rightObject := b.(map[string]any)
		if baseObject && leftObject && rightObject {
			updated, err := mergeObject(ctx, parent, current, proposed)
			if err != nil {
				return false, err
			}
			changed = changed || updated
			continue
		}
		if (hasRight && reflect.DeepEqual(old, b)) || (hasLeft == hasRight && reflect.DeepEqual(a, b)) {
			continue
		}
		if !hasLeft || !reflect.DeepEqual(old, a) {
			return false, ErrJSONMergeConflict
		}
		if hasRight {
			left[name] = b
		} else {
			delete(left, name)
		}
		changed = true
	}
	// Left-only additions are already present. Both sides adding the same
	// previously absent key must agree on its entire value.
	for name, b := range right {
		if err := ctx.Err(); err != nil {
			return false, err
		}
		if _, exists := base[name]; exists {
			continue
		}
		if a, exists := left[name]; exists {
			if !reflect.DeepEqual(a, b) {
				return false, ErrJSONMergeConflict
			}
			continue
		}
		left[name] = b
		changed = true
	}
	return changed, nil
}
