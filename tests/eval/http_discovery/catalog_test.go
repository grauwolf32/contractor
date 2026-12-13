package httpdiscovery_test

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/configload"
	"github.com/grauwolf32/contractor/internal/helpers/contentdigest"
)

func TestHTTPDiscoveryPreservesContracts(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "../../../configs")
	catalog, _, err := configload.LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	before, err := catalog.Workflow("vulnerability-chaining@1")
	if err != nil {
		t.Fatal(err)
	}
	after, err := catalog.Workflow("web-discovery-review@1")
	if err != nil {
		t.Fatal(err)
	}
	scanner, err := catalog.Workflow("ffuf-wordlist@2")
	if err != nil {
		t.Fatal(err)
	}
	scan := after.Stages["scan"]
	priorScan := scanner.Stages["scan"]
	if scan.On.Succeeded.NextStage != "check" || scan.WorkflowOutputs["discovery_report"] != "report" {
		t.Fatal("Missing exact one-scan handoff")
	}
	// The combined Workflow retains the checker's one-hour Stage ceiling.
	// The scanner's own 240/300-second deadlines remain exactly pinned below.
	if scan.StageTimeoutSeconds != before.Stages["check"].StageTimeoutSeconds {
		t.Fatal("Unexpected outer discovery Stage deadline")
	}
	scan.StageTimeoutSeconds = priorScan.StageTimeoutSeconds
	scan.On = priorScan.On
	scan.WorkflowOutputs = priorScan.WorkflowOutputs
	if !reflect.DeepEqual(scan, priorScan) {
		t.Fatal("Scanner, transport, wordlist binding, model absence or budget changed")
	}
	old := before.Stages["check"]
	stage := after.Stages["check"]
	if !strings.HasSuffix(stage.Instructions.Text, old.Instructions.Text) || !strings.Contains(stage.Instructions.Text, "soft-404") {
		t.Fatal("Original dynamic evidence method replaced")
	}
	binding, ok := stage.Context.Artifacts["discovery_report"]
	if !ok || !binding.Required || binding.Namespace != "scanner" || binding.Name != "report" {
		t.Fatal("Report not selected exactly")
	}
	delete(stage.Context.Artifacts, "discovery_report")
	for name, agent := range stage.Agents {
		prior := old.Agents[name].Template
		current := agent.Template
		if current.Ref.Version != "2" || current.Instructions != stage.Instructions {
			t.Fatal("Wrong reviewer successor")
		}
		current.Ref = prior.Ref
		current.Instructions = prior.Instructions
		if !reflect.DeepEqual(prior, current) {
			t.Fatal("Reviewer gained tools, Skills or changed boundary")
		}
		agent.Template = current
		stage.Agents[name] = agent
		selection := stage.ExecutionConfig.Agents[name]
		selection.Origins = old.ExecutionConfig.Agents[name].Origins
		stage.ExecutionConfig.Agents[name] = selection
	}
	stage.Instructions = old.Instructions
	after.Stages["check"] = stage
	delete(after.Stages, "scan")
	after.EntryStage = before.EntryStage
	after.Ref = before.Ref
	delete(after.Inputs, "wordlist")
	delete(after.Parameters, "target")
	delete(after.Outputs, "discovery_report")
	if !reflect.DeepEqual(before, after) {
		t.Fatal("Non-discovery Workflow, effective model/budget, source or result contract changed")
	}
	profile, err := catalog.ResolveAuditProfile(context.Background(), "web-discovery-review@1")
	if err != nil {
		t.Fatal(err)
	}
	if len(profile.Program.Workflows) != 1 || len(profile.Program.InitialWork) != 1 || profile.Program.Continuation != nil || len(profile.Program.Hypotheses) != 0 || profile.Program.SeedSource != nil {
		t.Fatal("Discovery can repeat per assertion")
	}
	limits := profile.Program.Limits
	if limits.MaxTasks != 1 || limits.BatchSize != 1 || limits.MaxSubmittedRuns != 1 || limits.MaxAttempts != 1 || profile.Program.Policy.ActiveOperations != "allowed" {
		t.Fatal("One bounded controlled Run is not enforced")
	}
	resolved, err := catalog.Workflow("web-discovery-review@1")
	if err != nil || !reflect.DeepEqual(resolved, profile.Workflows["review"]) {
		t.Fatal("Profile selected another checking closure")
	}
	for _, slot := range []string{"brief", "engagement", "wordlist"} {
		if !profile.Program.Inputs[slot].Required {
			t.Fatal("Missing required selected material", slot)
		}
	}
	if !profile.Program.Parameters["target"].Required || profile.Program.Workflows["review"].ParameterInputs["target"] != "target" {
		t.Fatal("Target not pinned from launch")
	}
}

func TestAcceptedChainingDependencyBytesRemainExact(t *testing.T) {
	_, file, _, _ := runtime.Caller(0)
	root := filepath.Join(filepath.Dir(file), "../../../configs")
	data, err := os.ReadFile(filepath.Join(filepath.Dir(file), "testdata/dependency-digests.json"))
	if err != nil {
		t.Fatal(err)
	}
	var expected map[string]string
	if err = json.Unmarshal(data, &expected); err != nil || len(expected) != 8 {
		t.Fatal("Invalid accepted dependency fixture", err)
	}
	for name, digest := range expected {
		// The acceptance record predates workspace preparation. Keep the
		// current contract test above on the unmodified shipped catalog.
		source := root
		switch name {
		case "agent-templates/vulnerability_chain_analyst.yaml",
			"agent-templates/vulnerability_chain_verifier.yaml",
			"workflows/vulnerability_chain_proposals.yaml",
			"workflows/vulnerability_chaining.yaml":
			source = filepath.Join(filepath.Dir(file), "testdata/before-workspace")
		}
		raw, err := os.ReadFile(filepath.Join(source, name))
		if err != nil || contentdigest.Bytes(raw) != digest {
			t.Fatal("Accepted dependency changed", name, err)
		}
	}
}
