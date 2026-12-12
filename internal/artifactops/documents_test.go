package artifactops

import (
	"archive/zip"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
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
	if result, err := Check(in); err != nil || !bytes.Contains(result, []byte("unverified")) {
		t.Fatal("absent manifest")
	}
	in["manifest"] = doc("application/json", string(manifest))
	if _, err := Check(in); err != nil {
		t.Fatal(err)
	}
	in["b"] = doc("text/markdown", "modified")
	if _, err := Check(in); err == nil {
		t.Fatal("accepted stale reports")
	}
}
