package artifactops

import (
	"context"
	"encoding/json"
	"fmt"
	"maps"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestArtifactManifestCheck(t *testing.T) {
	const media = "application/json"
	selected := map[string]Input{"source": doc("text/plain", "one"), "empty": doc("text/plain", "")}
	makeManifest := func(inputs map[string]Input) string {
		raw, err := Manifest("external-run", inputs)
		if err != nil {
			t.Fatal(err)
		}
		return string(raw)
	}
	raw := makeManifest(selected)
	check := func(body string, valid bool) {
		t.Helper()
		inputs := maps.Clone(selected)
		if body != "" {
			inputs["manifest"] = doc(media, body)
		}
		data, err := CheckManifest(inputs, ManifestPolicy{})
		if !valid {
			if err == nil || data != nil {
				t.Fatal("accepted invalid selection")
			}
			return
		}
		var result struct {
			Status   string
			Manifest contracts.ExactArtifact
			Compared map[string]contracts.ExactArtifact
		}
		if err != nil || json.Unmarshal(data, &result) != nil || result.Status != "matched" || len(result.Compared) != len(selected) || result.Manifest.Verify(inputs["manifest"].Exact) != nil || strings.Contains(string(data), "external-run") {
			t.Fatalf("incorrect comparison %s %v", data, err)
		}
		for k, v := range selected {
			if result.Compared[k].Verify(v.Exact) != nil {
				t.Fatal("wrong selection", k)
			}
		}
	}
	check(raw, true)
	check(strings.ReplaceAll(raw, "revision\":\"revision", "revision\":\"foreign-revision"), true)
	for _, bad := range []string{"", strings.Replace(raw, "external-run", "bad run", 1), strings.Replace(raw, `"revision":"revision"`, `"revision":""`, 1), strings.Replace(raw, `"sizeBytes":3`, `"sizeBytes":4`, 1), strings.Replace(raw, `,"sizeBytes":0`, "", 1), strings.Replace(raw, `"sizeBytes":0`, `"sizeBytes":null`, 1), strings.Replace(raw, `"entries":`, `"entries":{},"entries":`, 1), raw + " {}", raw + strings.Repeat(" ", contracts.MaxMaterialDescriptorBytes)} {
		check(bad, false)
	}
	for _, v := range []Input{doc("text/plain", "two"), doc("text/markdown", "one")} {
		other := maps.Clone(selected)
		other["source"] = v
		check(makeManifest(other), false)
	}
	other := maps.Clone(selected)
	delete(other, "source")
	check(makeManifest(other), false)
	other = maps.Clone(selected)
	other["extra"] = doc("text/plain", "more")
	check(makeManifest(other), false)
	for len(selected) < contracts.MaxSelectedMaterials-1 {
		selected[fmt.Sprintf("file%d", len(selected))] = doc("text/plain", "file")
	}
	check(makeManifest(selected), true)
	selected["overflow"] = doc("text/plain", "file")
	check(makeManifest(selected), false)
}

func TestStructuredDocumentValidation(t *testing.T) {
	const js = "application/json"
	const yml = "application/yaml"
	check := func(media, body string, valid bool) {
		t.Helper()
		input := doc(media, body)
		data, err := ValidateStructuredDocument(t.Context(), input)
		if !valid {
			if err == nil || data != nil || strings.Contains(err.Error(), "PRIVATE") {
				t.Fatalf("bad rejection %s %.52q %v", media, body, err)
			}
			return
		}
		var report struct {
			Status   string
			Document contracts.ExactArtifact
		}
		if err != nil || json.Unmarshal(data, &report) != nil || report.Status != "valid" || report.Document.Verify(input.Exact) != nil || strings.Contains(string(data), "PRIVATE") {
			t.Fatalf("wrong report %s %.52q %v", media, body, err)
		}
	}
	for _, media := range []string{js, yml} {
		check(media, `{"name":"PRIVATE","list":[true, false, 3]}`, true)
		for _, bad := range []string{"", "\xff", `{"PRIVATE":1,"PRIVATE":2}`, `{"a":1,"\u0061":2}`, "[1", "[]\n{}"} {
			check(media, bad, false)
		}
		for _, n := range []int{maxSyntaxDepth - 1, maxSyntaxDepth} {
			check(media, strings.Repeat("[", n)+"0"+strings.Repeat("]", n), n < maxSyntaxDepth)
		}
		for _, n := range []int{maxSyntaxNodes - 1, maxSyntaxNodes} {
			check(media, "["+strings.Repeat("0,", n-1)+"0]", n < maxSyntaxNodes)
		}
	}
	check(js, `"\uD800"`, false)
	check(js, "{}"+strings.Repeat(" ", MaxDocumentBytes-2), true)
	check(js, "{}"+strings.Repeat(" ", MaxDocumentBytes-1), false)
	check("text/plain", "{}", false)
	check(yml, "---\nname: привет\nitems: [1, 2]\n...", true)
	for _, bad := range []string{"x: &a 1", "x: &a 1\ny: *a", "x: !!str 2", "x: ! 2", "x: ! [a]", "!!str key: value", "x: !PRIVATE 1", "!!map {}", "<<: {k: 1}", "true: value", "[a,b]: 1", "k: .inf", "k: 1\n---\nx: 2", "k: 1\n---"} {
		check(yml, bad, false)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := ValidateStructuredDocument(ctx, doc(js, "{}")); err != context.Canceled {
		t.Fatal(err)
	}
}

func TestManifestSubsetRequiresExplicitSize(t *testing.T) {
	selected := map[string]Input{"empty": doc("text/plain", "")}
	for _, policy := range []ManifestPolicy{{}, {Subset: true}, {Optional: true}} {
		if raw, err := CheckManifest(selected, policy); err == nil || raw != nil {
			t.Fatalf("missing required manifest accepted for %+v", policy)
		}
	}
	entries := maps.Clone(selected)
	entries["other"] = doc("text/plain", "extra")
	raw, err := Manifest("producer", entries)
	if err != nil {
		t.Fatal(err)
	}
	selected["manifest"] = doc("application/json", string(raw))
	if _, err := CheckManifest(selected, ManifestPolicy{}); err == nil {
		t.Fatal("extra file in exact mode")
	}
	result, err := CheckManifest(selected, ManifestPolicy{Subset: true})
	if err != nil || !strings.Contains(string(result), `"manifestRunId":"producer"`) {
		t.Fatalf("invalid subset: %s %v", result, err)
	}
	for _, replacement := range []string{"", `,"sizeBytes":null`} {
		selected["manifest"] = doc("application/json", strings.Replace(string(raw), `,"sizeBytes":0`, replacement, 1))
		if data, err := CheckManifest(selected, ManifestPolicy{Subset: true}); err == nil || data != nil {
			t.Fatal("missing or null size accepted as zero")
		}
	}
}
