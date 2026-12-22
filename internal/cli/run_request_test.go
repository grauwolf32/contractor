package cli

import (
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
)

func TestRunCreateRequestScope(t *testing.T) {
	const materials = `{"workflow":"sample@1","materialSets":{"docs":[{"namespace":"notes","name":"readme","revision":"rev-1"}]}}`
	for _, tc := range []struct {
		name, body     string
		project, valid bool
	}{
		{"standalone materials", materials, false, false},
		{"project materials", materials, true, true},
		{"project flags", `{"workflow":"a@1","parameters":{"Title":"yes"},"runtimeLabels":["small"],"labels":{"key":"val"},"artifacts":{"slot":{"namespace":"ns","name":"n","revision":"rev"}}}`, true, true},
		{"standalone digest", `{"workflow":"a@1","expectedModelSelectionDigest":"hash"}`, false, false},
		{"standalone finding", `{"workflow":"a@1","findingCheck":{}}`, false, false},
		{"valid standalone", `{"workflow":"a@1","parameters":{"Title":"yes"},"artifacts":{"slot":{"name":"n","namespace":"ns","revision":null}}}`, false, true},
		{"nullable maps", `{"workflow":"a@1","parameters":null,"artifacts":null}`, true, true},
		{"wrong case", `{"Workflow":"a@1"}`, true, false},
		{"duplicate", `{"workflow":"a@1","workfl\u006fw":"b@1"}`, false, false},
		{"nested duplicate", `{"workflow":"a@1","parameters":{"a":"x","a":"y"}}`, true, false},
		{"nested alias", `{"workflow":"a@1","artifacts":{"slot":{"Namespace":"ns","name":"n"}}}`, false, false},
		{"unknown input", `{"workflow":"a@1","artifacts":{"slot":{"namespace":"ns","name":"n","extra":false}}}`, true, false},
		{"null parameter", `{"workflow":"a@1","parameters":{"a":null}}`, true, false},
		{"null labels", `{"workflow":"a@1","labels":null}`, false, false},
		{"null materials", `{"workflow":"a@1","materialSets":null}`, true, false},
		{"null set", `{"workflow":"a@1","materialSets":{"docs":null}}`, true, false},
		{"trailing", `{"workflow":"a@1"}{}`, false, false},
		{"oversize", `{"workflow":"a@1"}` + strings.Repeat(" ", 1<<20), true, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			var calls atomic.Int32
			path := "/v1/runs"
			if tc.project {
				path = "/v1/projects/demo/runs"
			}
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				calls.Add(1)
				if !tc.valid || r.URL.Path != path || r.Method != http.MethodPost {
					t.Errorf("unexpected %s %s", r.Method, r.URL.Path)
				}
				var got, want any
				if json.NewDecoder(r.Body).Decode(&got) != nil || json.Unmarshal([]byte(tc.body), &want) != nil || !reflect.DeepEqual(got, want) {
					t.Error("request body changed")
				}
				w.Header().Set("Content-Type", "application/json")
				w.Header().Set("X-Contractor-API-Version", "contractor.public.v1")
				w.WriteHeader(http.StatusAccepted)
				_, _ = io.WriteString(w, `{"runId":"created"}`)
			}))
			defer srv.Close()
			file := "-"
			if tc.project {
				file = filepath.Join(t.TempDir(), "request.json")
				if err := os.WriteFile(file, []byte(tc.body), 0600); err != nil {
					t.Fatal(err)
				}
			}
			args := []string{"--server", srv.URL, "run", "create", "--request", file}
			if tc.name == "project flags" {
				args = []string{"--server", srv.URL, "run", "create", "a@1", "--param", "Title=yes", "--runtime-label", "small", "--label", "key=val", "--artifact", "slot=ns/n@rev"}
			}
			if tc.project {
				args = append(args, "--project", "demo")
			}
			cmd := New(strings.NewReader(tc.body), io.Discard, io.Discard, func(k string) string {
				if k == "CONTRACTOR_API_TOKEN" {
					return "fixture"
				}
				return ""
			})
			err := cmd.Run(t.Context(), args)
			var usage *UsageError
			if tc.valid && (err != nil || calls.Load() != 1) || !tc.valid && (!errors.As(err, &usage) || calls.Load() != 0) {
				t.Fatalf("error=%v requests=%d", err, calls.Load())
			}
		})
	}
}
