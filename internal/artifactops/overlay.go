package artifactops

import (
	"bytes"
	"cmp"
	"context"
	"errors"
	"maps"
	"slices"
	"strings"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/strictjson"
)

var ErrOverlayConflict = errors.New("concurrent workspace edits conflict")

const MaxOverlayBytes = 16 << 20

type overlayOp struct {
	Op   string  `json:"op" strictjson:"required"`
	Path string  `json:"path" strictjson:"required"`
	Text *string `json:"text,omitempty"`
}

type overlay struct {
	Version string      `json:"apiVersion" strictjson:"required"`
	Kind    string      `json:"kind" strictjson:"required"`
	Base    string      `json:"baseWorkspaceDigest" strictjson:"required"`
	Result  string      `json:"resultWorkspaceDigest" strictjson:"required"`
	Ops     []overlayOp `json:"operations" strictjson:"required"`
}

type node struct{ kind, text string }
type workspace map[string]node

func invalidState() error { return contracts.Invalidf("invalid or conflicting workspace overlay") }

func (w workspace) digest() (string, error) {
	if len(w) > maxEntries {
		return "", invalidState()
	}
	dirs := []string{}
	files := []map[string]string{}
	size := 0
	for _, p := range slices.Sorted(maps.Keys(w)) {
		n := w[p]
		if i := strings.LastIndexByte(p, '/'); i >= 0 && w[p[:i]].kind != "dir" {
			return "", invalidState()
		}
		if n.kind == "dir" {
			dirs = append(dirs, p)
			continue
		}
		size += len(n.text)
		if size > maxExpanded || len(n.text) > maxFile || strings.ContainsRune(n.text, 0) {
			return "", invalidState()
		}
		files = append(files, map[string]string{"path": p, "text": n.text})
	}
	return contentdigest.CanonicalJSON(map[string]any{"directories": dirs, "files": files})
}

func depthOrder(a, b string) int {
	if d := cmp.Compare(strings.Count(a, "/"), strings.Count(b, "/")); d != 0 {
		return d
	}
	return cmp.Compare(a, b)
}

func covered(p string, deletes map[string]bool) bool {
	for i := range p {
		if p[i] == '/' && deletes[p[:i]] {
			return true
		}
	}
	return false
}

// encodeState reproduces Runtime's canonical delete/create/write order, with
// ancestor deletions covering descendants and only changed text emitted.
func encodeState(base, result workspace, baseDigest string) ([]byte, error) {
	digest, err := result.digest()
	if err != nil {
		return nil, err
	}
	state := overlay{"contractor.workspace/v1", "WorkspaceOverlay", baseDigest, digest, []overlayOp{}}
	deleted := map[string]bool{}
	for _, p := range slices.SortedFunc(maps.Keys(base), depthOrder) {
		if base[p].kind != result[p].kind && !covered(p, deleted) {
			deleted[p] = true
			state.Ops = append(state.Ops, overlayOp{"delete_path", p, nil})
		}
	}
	for _, p := range slices.SortedFunc(maps.Keys(result), depthOrder) {
		if result[p].kind == "dir" && base[p].kind != "dir" {
			state.Ops = append(state.Ops, overlayOp{"create_directory", p, nil})
		}
	}
	for _, p := range slices.Sorted(maps.Keys(result)) {
		n := result[p]
		if n.kind == "file" && base[p] != n {
			state.Ops = append(state.Ops, overlayOp{"write_file", p, &n.text})
		}
	}
	data, err := strictjson.Canonical(state)
	if err != nil || len(data) > MaxOverlayBytes {
		return nil, invalidState()
	}
	return data, nil
}

func decodeState(ctx context.Context, in Input, base workspace, digest string) (workspace, error) {
	var state overlay
	if in.Exact.MediaType != contracts.OverlayMediaType || len(in.Data) > MaxOverlayBytes || strictjson.Decode(in.Data, &state) != nil || len(state.Ops) > 3*maxEntries || state.Base != digest {
		return nil, invalidState()
	}
	w := maps.Clone(base)
	deleted := map[string]bool{}
	for _, op := range state.Ops {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		if !validPath(op.Path) {
			return nil, invalidState()
		}
		if op.Op == "delete_path" {
			deleted[op.Path] = true
		}
	}
	for p := range w {
		if deleted[p] || covered(p, deleted) {
			delete(w, p)
		}
	}
	for _, op := range state.Ops {
		switch op.Op {
		case "delete_path":
		case "create_directory":
			w[op.Path] = node{kind: "dir"}
		case "write_file":
			if op.Text == nil {
				return nil, invalidState()
			}
			w[op.Path] = node{"file", *op.Text}
		default:
			return nil, invalidState()
		}
	}
	canonical, err := encodeState(base, w, digest)
	if err != nil || !bytes.Equal(in.Data, canonical) {
		return nil, invalidState()
	}
	return w, nil
}

// MergeOverlay accepts a managed text ZIP. Matching the two Runtime base
// digests proves the projection before any three-way reconciliation.
func MergeOverlay(ctx context.Context, inputs map[string]Input) ([]byte, error) {
	t, err := sourceTree(ctx, inputs["source"])
	if err != nil {
		return nil, err
	}
	base := workspace{}
	for p := range t.dirs {
		base[p] = node{kind: "dir"}
	}
	for p, data := range t.files {
		if binary(data) {
			return nil, invalidState()
		}
		base[p] = node{"file", string(data)}
	}
	digest, err := base.digest()
	if err != nil {
		return nil, err
	}
	left, err := decodeState(ctx, inputs["left"], base, digest)
	if err != nil {
		return nil, err
	}
	right, err := decodeState(ctx, inputs["right"], base, digest)
	if err != nil {
		return nil, err
	}
	all := maps.Clone(base)
	maps.Copy(all, left)
	maps.Copy(all, right)
	for p := range all {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		switch {
		case left[p] == right[p], right[p] == base[p]:
			all[p] = left[p]
		case left[p] == base[p]:
			all[p] = right[p]
		default:
			return nil, ErrOverlayConflict
		}
		if all[p].kind == "" {
			delete(all, p)
		}
	}
	for path, n := range all {
		if i := strings.LastIndexByte(path, '/'); i >= 0 && n.kind != "" && all[path[:i]].kind != "dir" {
			return nil, ErrOverlayConflict
		}
	}
	return encodeState(base, all, digest)
}
