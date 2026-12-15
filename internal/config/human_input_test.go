package config

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
)

func TestHumanInputWorkflow(t *testing.T) {
	raw, err := os.ReadFile("../../api/testdata/human-input/workflow.yaml")
	if err != nil {
		t.Fatal(err)
	}
	for _, change := range [][2]string{{"", ""}, {"markdown,json,both", "json,json"}, {"json,both", "json,other"}, {"3600", "0"}, {"3600", "86401"}, {"Which report format?", strings.Repeat("x", 2049)}, {"value: decide", "value: compare"}, {"next: compare", "succeed: {}"}, {"required: false", "required: true"}} {
		root := copyCoreFixture(t, "server-operations")
		data := strings.Replace(string(raw), change[0], change[1], 1)
		if err := os.WriteFile(filepath.Join(root, "workflows", "question.yaml"), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
		_, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
		if (err == nil) != (change[0] == "") {
			t.Fatalf("%q: %v", change[0], err)
		}
	}
	form := resolved.HumanInputForm{Question: strings.Repeat("a", 2048), TimeoutSeconds: 86400}
	for i := range 8 {
		form.Options = append(form.Options, strings.Repeat(string(rune('a'+i)), 64))
	}
	if err := form.Validate(); err != nil {
		t.Fatal(err)
	}
	form.Options = append(form.Options, "ninth")
	if form.Validate() == nil {
		t.Fatal("accepted ninth option")
	}
}
