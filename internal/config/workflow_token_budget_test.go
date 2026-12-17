package config

import (
	"path/filepath"
	"strings"
	"testing"

	"github.com/grauwolf32/contractor/internal/config/resolved"
)

func TestRunTokenBudgetPublication(t *testing.T) {
	root := copyCoreFixture(t)
	catalog, err := LoadUnionReadOnly(root, filepath.Join(t.TempDir(), "managed"))
	if err != nil {
		t.Fatal(err)
	}
	source := string(readFile(t, filepath.Join(root, "workflows", "artifact_copy.yaml")))
	const budget = "  tokenBudget: {maxTotalTokens: 22000, verificationReserve: 6000}\n"
	const grant = "      tokenGrant: {planner: 0, agents: {builder: 8000}, verification: true}\n"
	source = strings.Replace(source, "spec:\n", "spec:\n"+budget, 1)
	source = strings.Replace(source, "    copy:\n", "    copy:\n"+grant, 1)
	candidate, err := catalog.prepareWorkflowDocument(source)
	if err != nil {
		t.Fatal(err)
	}
	catalog.workflows["artifact-copy@1"] = candidate.workflow.Clone()
	if err := catalog.validatePinnedWorkflow(*candidate.workflow); err != nil {
		t.Fatal(err)
	}
	w := candidate.workflow.Clone()
	if w.TokenBudget == nil || w.TokenBudget.MaxTotalTokens != 22000 || w.TokenBudget.VerificationReserve != 6000 || !w.Stages["copy"].TokenGrant.Verification {
		t.Fatal("missing budget or grant")
	}
	w.TokenBudget.MaxTotalTokens = 0
	w.Stages["copy"].TokenGrant.Agents["builder"] = 1234
	if candidate.workflow.TokenBudget.MaxTotalTokens != 22000 || candidate.workflow.Stages["copy"].TokenGrant.Agents["builder"] != 8000 {
		t.Fatal("mutated pinned allowance")
	}
	if err := catalog.validatePinnedWorkflow(w); err == nil {
		t.Fatal("accepted a different budget during replay")
	}
	if err := resolved.ValidateWorkflowGraph(*candidate.workflow); err != nil {
		t.Fatal(err)
	}
	for _, test := range []struct{ old, next string }{
		{budget, ""}, {grant, ""}, {"maxTotalTokens: 22000", "maxTotalTokens: -1"},
		{"maxTotalTokens: 22000", "maxTotalTokens: 9007199254740992"},
		{"maxTotalTokens: 22000", "maxTotalTokens: 20000.0"},
		{"verificationReserve: 6000", "verificationReserve: 22001"},
		{"planner: 0", "planner: 1"}, {"planner: 0", "planner: null"}, {"planner: 0, ", ""}, {"verification: true", "verification: null"},
		{"builder: 8000", "other: 8000"}, {"builder: 8000", "builder: 8000, other: 1"}, {"builder: 8000", "builder: 0"}, {"builder: 8000", "builder: 0.3"}, {"builder: 8000", "builder: 8000.1"},
	} {
		bad := strings.Replace(source, test.old, test.next, 1)
		if bad == source {
			t.Fatal("unchanged mutation")
		}
		if _, err := catalog.prepareWorkflowDocument(bad); err == nil {
			t.Errorf("accepted %q -> %q", test.old, test.next)
		}
	}
}
