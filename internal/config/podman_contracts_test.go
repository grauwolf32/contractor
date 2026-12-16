package config

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
)

func TestPodmanAuthoringChecksWithoutFleetLookup(t *testing.T) {
	for _, test := range []struct {
		name, mode, profile, tool string
		want                      string
	}{
		{"direct", "direct", "podman@1", "exec_command", ""},
		{"network-direct", "direct", "podman-network@1", "exec_command", ""},
		{"network-overlay", "overlay", "podman-network@1", "exec_command", "requires context.workspace.mode direct"},
		{"overlay", "overlay", "podman@1", "exec_command", "requires context.workspace.mode direct"},
		{"missing-workspace", "", "podman@1", "exec_command", "requires context.workspace.mode direct"},
		{"host-fallback", "direct", "local-workdir@1", "exec_command", "requires one of SandboxProfiles"},
		{"unknown-tool", "direct", "podman@1", "exec_python", "does not export selected tool"},
	} {
		t.Run(test.name, func(t *testing.T) {
			root := filepath.Join(t.TempDir(), "config")
			if err := os.CopyFS(root, os.DirFS("testdata/valid")); err != nil {
				t.Fatal(err)
			}
			path := filepath.Join(root, "agent-templates/artifact_builder.yaml")
			replaceFile(t, path, "sandboxProfile: local-workdir@1", "sandboxProfile: "+test.profile)
			replaceFile(t, path, `    - ref: run-artifacts@1
      tools: [list_artifacts, read_artifact, write_artifact]`, "    - ref: code-execution@1\n      tools: ["+test.tool+"]")
			if test.mode != "" {
				workflow := filepath.Join(root, "workflows/artifact_copy.yaml")
				replaceFile(t, workflow, "      context:\n", "      context:\n        workspace:\n          mode: "+test.mode+"\n          sources: [{artifact: source, target: \"\"}]\n")
				replaceFile(t, workflow, "source: {required: true, mediaTypes: [text/plain]}", "source: {required: true, mediaTypes: [application/zip]}")
			}
			snapshot, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
			if test.want == "" {
				if err != nil || snapshot == nil {
					t.Fatalf("valid Podman authoring: %v", err)
				}
			} else if err == nil || !strings.Contains(err.Error(), test.want) {
				t.Fatalf("error = %v, want %s", err, test.want)
			}
		})
	}
}

func TestPodmanSandboxEnvironmentIsSnapshotAuthority(t *testing.T) {
	root := filepath.Join(t.TempDir(), "config")
	if err := os.CopyFS(root, os.DirFS("testdata/valid")); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(root, "agent-templates/artifact_builder.yaml")
	replaceFile(t, path, "sandboxProfile: local-workdir@1", "sandboxProfile: podman@1")
	workflow := filepath.Join(root, "workflows/artifact_copy.yaml")
	replaceFile(t, workflow, "      context:\n", "      sandboxEnvironment: math@1\n      context:\n        workspace:\n          mode: direct\n          sources: [{artifact: source, target: \"\"}]\n")
	replaceFile(t, workflow, "source: {required: true, mediaTypes: [text/plain]}", "source: {required: true, mediaTypes: [application/zip]}")
	env := resolved.SandboxEnvironment{Ref: "math@1", AMD64: "sha256:" + strings.Repeat("a", 64), ARM64: "sha256:" + strings.Repeat("b", 64)}
	load := func() (*Snapshot, error) { return LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed")) }
	if _, err := load(); err == nil {
		t.Fatal("unknown selection")
	}
	write := func(data string) {
		t.Helper()
		if err := os.WriteFile(filepath.Join(root, "sandbox-environments.json"), []byte(data), 0600); err != nil {
			t.Fatal(err)
		}
	}
	entry, _ := json.Marshal(env)
	for _, raw := range []string{"[]", "[null]", "[{}]", "[" + string(entry) + "," + string(entry) + "]", "[" + strings.Replace(string(entry), env.AMD64, "latest", 1) + "]"} {
		write(raw)
		if _, err := load(); err == nil {
			t.Fatalf("accepted %s", raw)
		}
	}
	python := resolved.SandboxEnvironment{Ref: "python@1", ARM64: "sha256:" + strings.Repeat("c", 64)}
	entries, err := json.Marshal([]resolved.SandboxEnvironment{env, python})
	if err != nil {
		t.Fatal(err)
	}
	write(string(entries))
	snapshot, err := load()
	if err != nil {
		t.Fatal(err)
	}
	digests, err := snapshot.catalogDigests()
	if err != nil || digests["sandbox-environments/math@1"] == "" {
		t.Fatalf("lock: %v", err)
	}
	yaml, err := os.ReadFile(workflow)
	if err != nil {
		t.Fatal(err)
	}
	next := strings.Replace(string(yaml), "artifact-copy", "copy-two", 1)
	candidate, err := snapshot.prepareWorkflowDocument(strings.Replace(next, "math@1", "python@1", 1))
	if err != nil {
		t.Fatal(err)
	}
	if candidate.workflow.Stages["copy"].SandboxEnvironment != python || snapshot.withPublication(candidate).environments[env.Ref] != env {
		t.Fatal("managed publication lost the environment")
	}
	for _, bad := range []string{"null", "{ref: math@1}", "late@1", "latest", "registry.test/math:1"} {
		if _, err := snapshot.prepareWorkflowDocument(strings.Replace(next, "math@1", bad, 1)); err == nil {
			t.Fatalf("accepted %q", bad)
		}
	}
	w, err := snapshot.Workflow("artifact-copy@1")
	if err != nil {
		t.Fatal(err)
	}
	raw, err := resolved.EncodeResolvedWorkflowSnapshot(w)
	if err != nil {
		t.Fatal(err)
	}
	write("[]")
	replay, err := resolved.DecodeResolvedWorkflowSnapshot(raw)
	if err != nil || replay.Stages["copy"].SandboxEnvironment != env {
		t.Fatalf("replayed environment: %v", err)
	}
	for _, bad := range []string{"null", "{}", strings.Replace(string(entry), env.ARM64, env.AMD64, 1)} {
		if _, err := resolved.DecodeResolvedWorkflowSnapshot([]byte(strings.Replace(string(raw), string(entry), bad, 1))); err == nil {
			t.Fatalf("accepted %s", bad)
		}
	}
}
