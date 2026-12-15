package artifactops

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/contracts/contractstest"
)

func doc(media, s string) Input {
	rev := "revision"
	return Input{contracts.ExactContent(contracts.ArtifactRef{Namespace: "inputs", Name: "document", Revision: &rev}, media, []byte(s)), []byte(s)}
}

func archive(t *testing.T, files map[string]string) Input {
	t.Helper()
	var b bytes.Buffer
	writer := zip.NewWriter(&b)
	for k, v := range files {
		f, err := writer.Create(k)
		if err != nil {
			t.Fatal(err)
		}
		if _, err = f.Write([]byte(v)); err != nil {
			t.Fatal(err)
		}
	}
	if err := writer.Close(); err != nil {
		t.Fatal(err)
	}
	return doc("application/zip", b.String())
}

func TestSharedWorkspaceMerge(t *testing.T) {
	var fixture struct {
		Base                map[string]string
		Left, Right, Merged string
	}
	if err := json.Unmarshal(contractstest.ReadFile(t, "api", "testdata", "workspace-merged-state.json"), &fixture); err != nil {
		t.Fatal(err)
	}
	in := map[string]Input{"source": archive(t, fixture.Base), "left": doc(contracts.OverlayMediaType, fixture.Left), "right": doc(contracts.OverlayMediaType, fixture.Right)}
	for range 2 {
		out, err := MergeOverlay(t.Context(), in)
		if err != nil || string(out) != fixture.Merged {
			t.Fatalf("merge = %s, %v", out, err)
		}
		in["left"], in["right"] = in["right"], in["left"]
	}
	in["right"] = doc(contracts.OverlayMediaType, fixture.Left+" ")
	if _, err := MergeOverlay(t.Context(), in); err == nil {
		t.Fatal("accepted noncanonical input")
	}
	base := workspace{"src": {"dir", ""}, "src/document": {"file", "old\n"}, "readme": {"file", "start\n"}}
	digest, _ := base.digest()
	for _, other := range []workspace{
		{"readme": {"file", "start\n"}},
		{"src": {"dir", ""}, "src/document": {"file", "different"}, "readme": {"file", "start\n"}},
	} {
		body, err := encodeState(base, other, digest)
		if err != nil {
			t.Fatal(err)
		}
		in["right"] = doc(contracts.OverlayMediaType, string(body))
		if _, err = MergeOverlay(t.Context(), in); err == nil {
			t.Fatal("accepted edit conflict")
		}
	}
}

func TestSourceAndDocumentDifferences(t *testing.T) {
	a := map[string]string{"a": "first\nold\nend", "binary": "\x00A", "deleted": "old", "empty": "", "same": "x"}
	b := map[string]string{"a": "first\nnew\nend", "binary": "\x00B", "added": "abc\n", "same": "x"}
	for i := range 1200 {
		k := fmt.Sprintf("src/%04d", i)
		a[k] = "one\n"
		b[k] = "two\n"
	}
	summary, patch, err := SourceDiff(t.Context(), archive(t, a), archive(t, b))
	if err != nil || bytes.Count(summary, []byte(`"status"`)) != 1205 || !bytes.Contains(summary, []byte(`"binary":true`)) || bytes.Contains(patch, []byte("binary")) || !bytes.Contains(patch, []byte("@@ -2,1 +2,1 @@\n-old\n+new\n")) || !bytes.Contains(patch, []byte("\\ No newline at end of file")) {
		t.Fatalf("files %d, patch %q %v", bytes.Count(summary, []byte(`"status"`)), patch[:min(320, len(patch))], err)
	}
	for _, bad := range []string{"../a", "/a", "d//x"} {
		if _, _, err := SourceDiff(t.Context(), archive(t, map[string]string{bad: "x"}), archive(t, nil)); err == nil {
			t.Fatal(bad)
		}
	}
	before := doc("text/plain", "a\nb\n")
	in := map[string]Input{"after": before}
	if p, err := TextDiff(in); err != nil || !bytes.Contains(p, []byte("No baseline")) {
		t.Fatal("missing baseline")
	}
	in["before"] = before
	if p, err := TextDiff(in); err != nil || len(p) != 0 {
		t.Fatal("unchanged baseline")
	}
	in["after"] = doc("text/plain", "a\nb\nc")
	if p, err := TextDiff(in); err != nil || !strings.Contains(string(p), "@@ -2,0 +3,1 @@\n+c\n") {
		t.Fatalf("%s %v", p, err)
	}
	in["after"] = doc("text/plain", strings.Repeat("x", maxPatch+1))
	if _, err := TextDiff(in); err == nil {
		t.Fatal("published partial patch")
	}
}

func TestSourcePatchAppliesMixedEmptyFileChanges(t *testing.T) {
	base := map[string]string{"b removed": "", "c.md": "first\nold\nlast\n", "d": "text"}
	next := map[string]string{"a added": "", "c.md": "first\nnew\nlast\n", "d": "", "e": ""}
	for _, suffix := range []string{"a\u00a0b", "a\u200bb", "a\"b", "a\u2028b"} {
		base["removed-"+suffix] = ""
		next["added-"+suffix] = ""
	}
	_, patch, err := SourceDiff(t.Context(), archive(t, base), archive(t, next))
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	for name, content := range base {
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0600); err != nil {
			t.Fatal(err)
		}
	}
	cmd := exec.CommandContext(t.Context(), "git", "apply", "--unidiff-zero", "-")
	cmd.Dir, cmd.Stdin = dir, bytes.NewReader(patch)
	if msg, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("applying source patch: %v %s", err, msg)
	}
	for name, content := range next {
		if raw, err := os.ReadFile(filepath.Join(dir, name)); err != nil || string(raw) != content {
			t.Fatalf("wrong result for %q: %q, %v", name, raw, err)
		}
	}
	for name := range base {
		if _, retained := next[name]; retained {
			continue
		}
		if _, err := os.Stat(filepath.Join(dir, name)); !os.IsNotExist(err) {
			t.Fatalf("deleted empty file %q remains: %v", name, err)
		}
	}
}

func TestManifestAndPackaging(t *testing.T) {
	in := map[string]Input{"b": doc("text/markdown", "second"), "a": doc("text/markdown", "first")}
	composed, err := Compose(in)
	if err != nil || strings.Index(string(composed), "first") >= strings.Index(string(composed), "second") || !bytes.Contains(composed, []byte(in["a"].Exact.Digest)) {
		t.Fatal(string(composed), err)
	}
	manifest, err := Manifest("run", in)
	if err != nil {
		t.Fatal(err)
	}
	one, err := Archive(t.Context(), "run", in)
	if err != nil {
		t.Fatal(err)
	}
	two, err := Archive(t.Context(), "run", in)
	if err != nil || !bytes.Equal(one, two) {
		t.Fatal("unstable archive")
	}
	files, err := sourceTree(t.Context(), doc("application/zip", string(one)))
	if err != nil || !bytes.Equal(files.files["manifest.json"], manifest) || string(files.files["artifacts/a"]) != "first" {
		t.Fatal("bad archive", err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := Archive(ctx, "run", in); err == nil {
		t.Fatal("ignored cancel")
	}
	if result, err := CheckManifest(in, ManifestPolicy{Subset: true, Optional: true}); err != nil || !bytes.Contains(result, []byte("unverified")) {
		t.Fatal("absent manifest")
	}
	in["manifest"] = doc("application/json", string(manifest))
	if _, err := CheckManifest(in, ManifestPolicy{Subset: true, Optional: true}); err != nil {
		t.Fatal(err)
	}
	in["b"] = doc("text/markdown", "modified")
	if _, err := CheckManifest(in, ManifestPolicy{Subset: true, Optional: true}); err == nil {
		t.Fatal("accepted stale reports")
	}
}

func TestMarkdownSections(t *testing.T) {
	var members []contracts.MaterialDescriptor
	for i := range contracts.MaxSelectedMaterials {
		revision := fmt.Sprintf("v%02d", contracts.MaxSelectedMaterials-i)
		members = append(members, contracts.MaterialDescriptor{Ref: contracts.ArtifactRef{Namespace: "docs", Name: "section", Revision: &revision}, MediaType: "text/markdown", SizeBytes: contracts.MaxArtifactPayloadBytes / contracts.MaxSelectedMaterials})
	}
	selected, err := MarkdownSections(members)
	if err != nil || len(selected) != contracts.MaxSelectedMaterials || *selected[0].Ref.Revision != "v01" {
		t.Fatal(selected, err)
	}
	members[0].SizeBytes++
	if _, err = MarkdownSections(members); err == nil {
		t.Fatal("oversized selection")
	}
	members[0].MediaType = "text/plain"
	if selected, err = MarkdownSections(members); err != nil || len(selected) != len(members)-1 {
		t.Fatal("excluded bytes counted", err)
	}
}

func TestMarkdownSizeBeforeReads(t *testing.T) {
	for _, prefix := range []string{"part-", "section-"} {
		t.Run(prefix, func(t *testing.T) {
			inputs := map[string]Input{}
			for i := 1; i <= contracts.MaxSelectedMaterials; i++ {
				inputs[fmt.Sprintf("%s%02d", prefix, i)] = doc("text/markdown", "Bücher\n")
			}
			size, err := MarkdownSize(inputs)
			result, composeErr := Compose(inputs)
			if err != nil || composeErr != nil || size != len(result) {
				t.Fatalf("size=%d actual=%d errors=%v, %v", size, len(result), err, composeErr)
			}
			key := prefix + "01"
			first := inputs[key]
			first.Data = nil
			first.Exact.SizeBytes += int64(contracts.MaxArtifactPayloadBytes - size)
			inputs[key] = first
			if got, err := MarkdownSize(inputs); err != nil || got != contracts.MaxArtifactPayloadBytes {
				t.Fatalf("limit: %d %v", got, err)
			}
			first.Exact.SizeBytes++
			inputs[key] = first
			if _, err := MarkdownSize(inputs); err == nil {
				t.Fatal("ignored citation overhead")
			}
			first = doc("text/plain", "wrong type")
			inputs[key] = first
			if _, err := MarkdownSize(inputs); err == nil {
				t.Fatal("accepted non-Markdown")
			}
			first = doc("text/markdown", "missing revision")
			first.Exact.Ref.Revision = nil
			inputs[key] = first
			if _, err := MarkdownSize(inputs); err == nil {
				t.Fatal("accepted unpinned citation")
			}
		})
	}
	if _, err := Compose(nil); err == nil {
		t.Fatal("no sections")
	}
}
