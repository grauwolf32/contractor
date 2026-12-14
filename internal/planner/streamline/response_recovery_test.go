package streamline

import (
	"testing"

	"github.com/grauwolf32/contractor/internal/contracts"
)

func TestDocumentFinishRecoveryAuthority(t *testing.T) {
	for _, tc := range []struct {
		runtime, toolset, version string
		tools                     []string
		want                      bool
	}{
		{"adk", "memory-tools", "1", []string{"list_memories", "read_memory", "write_memory", "append_memory", "search_memory", "list_memory_tags"}, true},
		{"adk", "run-artifacts", "1", []string{"read_artifact"}, true},
		{"adk", "text-artifacts", "1", []string{"write_text_artifact"}, true},
		{"adk", "text-artifacts", "1", []string{"write_report"}, true},
		{"adk", "security-findings", "1", []string{"list_project_findings", "read_project_finding", "select_project_findings", "read_finding_selection"}, true},
		{"adk", "text-artifacts", "1", nil, false},
		{"adk", "http", "1", []string{"request"}, false},
		{"adk", "security-findings", "1", []string{"finding"}, false},
		{"adk", "run-artifacts", "2", []string{"read_artifact"}, false},
		{"adk", "text-artifacts", "1", []string{"exec_command"}, false},
		{"tool", "run-artifacts", "1", []string{"read_artifact"}, false},
		{"adk", "run-artifacts", "1", []string{"write_report"}, false},
		{"adk", "security-findings", "1", []string{"fact"}, true},
		{"adk", "security-findings", "2", []string{"fact"}, false},
		{"adk", "text-artifacts", "1", []string{"fact"}, false},
		{"adk", "security-findings", "1", []string{"fact", "finding"}, false},
		{"adk", "filesystem", "1", []string{"read_file"}, false},
		{"adk", "code-analysis", "1", []string{"find_symbol"}, false},
	} {
		tplt := contracts.ResolvedAgentTemplate{
			Runtime: contracts.WorkerRuntimeRef{RuntimeID: tc.runtime, Version: "1"},
			Toolsets: []contracts.ToolsetSelection{{
				Ref:   contracts.ToolsetRef{ToolsetID: tc.toolset, Version: tc.version},
				Tools: tc.tools,
			}},
		}
		if documentToolsOnly(tplt) != tc.want {
			t.Fatalf("unexpected document finish authority for %+v", tc)
		}
		tplt.Skills = []contracts.ArtifactRef{{}}
		if documentToolsOnly(tplt) {
			t.Fatal("Skill expanded terminal Planner recovery")
		}
	}
}
