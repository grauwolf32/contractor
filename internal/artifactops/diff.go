package artifactops

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"unicode/utf8"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
	"github.com/grauwolf32/contractor/internal/helpers/zipdirectory"
)

const (
	maxEntries  = 10000
	maxExpanded = 64 << 20
	maxFile     = 16 << 20
	maxPatch    = 16 << 20
)

type tree struct {
	dirs  map[string]bool
	files map[string][]byte
}

func validPath(path string) bool {
	return contracts.RelativePathProblem(path, contracts.MaxWorkspaceTargetBytes, contracts.MaxWorkspaceTargetComponents) == ""
}

func sourceTree(ctx context.Context, in Input) (tree, error) {
	t := tree{map[string]bool{}, map[string][]byte{}}
	bad := contracts.Invalidf("invalid or oversized source archive")
	if in.Exact.MediaType != "application/zip" || len(in.Data) > maxExpanded {
		return t, bad
	}
	if _, err := zipdirectory.Check(in.Data, maxEntries); err != nil {
		return t, bad
	}
	reader, err := zip.NewReader(bytes.NewReader(in.Data), int64(len(in.Data)))
	if err != nil || len(reader.File) > maxEntries {
		return t, bad
	}
	seen := map[string]bool{}
	remaining := maxExpanded
	for _, f := range reader.File {
		if err := ctx.Err(); err != nil {
			return t, err
		}
		name := strings.TrimSuffix(f.Name, "/")
		if !validPath(name) || seen[name] || f.NonUTF8 || f.Flags&1 != 0 {
			return t, bad
		}
		seen[name] = true
		for i := range name {
			if name[i] == '/' {
				parent := name[:i]
				if _, ok := t.files[parent]; ok {
					return t, bad
				}
				t.dirs[parent] = true
			}
		}
		if f.FileInfo().IsDir() {
			if !strings.HasSuffix(f.Name, "/") || f.UncompressedSize64 != 0 {
				return t, bad
			}
			t.dirs[name] = true
		} else {
			if !f.Mode().IsRegular() || t.dirs[name] || f.UncompressedSize64 > uint64(min(remaining, maxFile)) {
				return t, bad
			}
			r, err := f.Open()
			if err != nil {
				return t, bad
			}
			data, err := io.ReadAll(io.LimitReader(r, int64(f.UncompressedSize64)+1))
			closeErr := r.Close()
			if err != nil || closeErr != nil || len(data) != int(f.UncompressedSize64) {
				return t, bad
			}
			remaining -= len(data)
			t.files[name] = data
		}
		if len(t.files)+len(t.dirs) > maxEntries {
			return t, bad
		}
	}
	return t, nil
}

type change struct {
	Path   string `json:"path"`
	Status string `json:"status"`
	Before string `json:"before,omitempty"`
	After  string `json:"after,omitempty"`
	Binary bool   `json:"binary,omitempty"`
}

func binary(data []byte) bool { return !utf8.Valid(data) || bytes.IndexByte(data, 0) >= 0 }

func SourceDiff(ctx context.Context, before, after Input) ([]byte, []byte, error) {
	a, err := sourceTree(ctx, before)
	if err != nil {
		return nil, nil, err
	}
	b, err := sourceTree(ctx, after)
	if err != nil {
		return nil, nil, err
	}
	changes := []change{}
	var patch bytes.Buffer
	paths := maps.Clone(a.files)
	maps.Copy(paths, b.files)
	for _, p := range slices.Sorted(maps.Keys(paths)) {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
		old, was := a.files[p]
		next, is := b.files[p]
		if was && is && bytes.Equal(old, next) {
			continue
		}
		row := change{Path: p, Status: "modified", Binary: binary(old) || binary(next)}
		if was {
			row.Before = contentdigest.Bytes(old)
		} else {
			row.Status = "added"
		}
		if is {
			row.After = contentdigest.Bytes(next)
		} else {
			row.Status = "deleted"
		}
		changes = append(changes, row)
		if !row.Binary {
			if err := unified(&patch, p, old, next, was, is); err != nil {
				return nil, nil, err
			}
		}
	}
	summary, err := json.Marshal(changes)
	return summary, patch.Bytes(), err
}

func TextDiff(inputs map[string]Input) ([]byte, error) {
	before, ok := inputs["before"]
	after := inputs["after"]
	if !text(after) || ok && !text(before) {
		return nil, contracts.Invalidf("expected UTF-8 documents")
	}
	if !ok {
		return []byte("# No baseline selected.\n"), nil
	}
	var out bytes.Buffer
	if !bytes.Equal(before.Data, after.Data) {
		if err := unified(&out, "document", before.Data, after.Data, true, true); err != nil {
			return nil, err
		}
	}
	return out.Bytes(), nil
}

// Emit an exact single hunk after dropping common whole-line prefix and
// suffix. Work is linear even for repetitive lines and uses no LCS table.
func unified(out *bytes.Buffer, path string, old, next []byte, was, is bool) error {
	a, b := "a/"+path, "b/"+path
	// With no lines to put in a hunk, bare unified headers are ignored.
	// Match the Runtime's explicit file records, separating adjacent patches.
	if was != is && len(old) == 0 && len(next) == 0 {
		action := "new"
		if was {
			action = "deleted"
		}
		// Valid source paths exclude backslashes and ASCII controls. Escape
		// only quotes: Git does not understand Go's Unicode escapes.
		quoted := strings.ReplaceAll(path, `"`, `\"`)
		fmt.Fprintf(out, "diff --git \"a/%s\" \"b/%s\"\n%s file mode 100644\n\n", quoted, quoted, action)
		if out.Len() > maxPatch {
			return contracts.Invalidf("patch budget exceeded")
		}
		return nil
	}
	if !was {
		a = "/dev/null"
	}
	if !is {
		b = "/dev/null"
	}
	fmt.Fprintf(out, "--- %s\t\n+++ %s\t\n", a, b)
	start := 1
	for len(old) > 0 && len(next) > 0 {
		i := bytes.IndexByte(old, '\n') + 1
		if i == 0 || i > len(next) || !bytes.Equal(old[:i], next[:i]) {
			break
		}
		old, next = old[i:], next[i:]
		start++
	}
	for len(old) > 0 && len(next) > 0 {
		i := bytes.LastIndexByte(old[:len(old)-1], '\n') + 1
		j := bytes.LastIndexByte(next[:len(next)-1], '\n') + 1
		if !bytes.Equal(old[i:], next[j:]) {
			break
		}
		old, next = old[:i], next[:j]
	}
	span := func(data []byte) string {
		if len(data) == 0 {
			return fmt.Sprintf("%d,0", start-1)
		}
		return fmt.Sprintf("%d,%d", start, 1+bytes.Count(data[:len(data)-1], []byte{'\n'}))
	}
	if len(old)+len(next) > 0 {
		fmt.Fprintf(out, "@@ -%s +%s @@\n", span(old), span(next))
	}
	lines := func(prefix byte, data []byte) error {
		for len(data) > 0 {
			line, rest, newline := bytes.Cut(data, []byte{'\n'})
			if len(line)+2 > maxPatch-out.Len() {
				return contracts.Invalidf("patch budget exceeded")
			}
			out.WriteByte(prefix)
			out.Write(line)
			out.WriteByte('\n')
			if !newline {
				out.WriteString("\\ No newline at end of file\n")
			}
			data = rest
		}
		return nil
	}
	if err := lines('-', old); err != nil {
		return err
	}
	if err := lines('+', next); err != nil {
		return err
	}
	if out.Len() > maxPatch {
		return contracts.Invalidf("patch budget exceeded")
	}
	return nil
}
