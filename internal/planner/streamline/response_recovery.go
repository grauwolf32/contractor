package streamline

import (
	"github.com/grauwolf32/contractor/internal/contracts"
	"github.com/grauwolf32/contractor/internal/stageresult"
)

func (p *streamlinePlanner) readyForDocumentRecovery() bool {
	if p.finishRecovery || p.plan.CanFinish(stageresult.StageSucceeded) != nil {
		return false
	}
	for _, binding := range p.invocation.Stage.Agents {
		if !documentToolsOnly(binding.Template) {
			return false
		}
	}
	for name, slot := range p.resultContract {
		if slot.Required && !p.recoveryArtifacts[name] {
			return false
		}
	}
	return len(p.invocation.Stage.Agents) > 0
}

// Only terminal Planner recovery depends on document capabilities. A Worker
// retry is independent of Planner settings and cannot grant Planner authority.
func documentToolsOnly(t contracts.ResolvedAgentTemplate) bool {
	if t.Runtime.RuntimeID != "adk" || t.Runtime.Version != "1" || len(t.Skills) != 0 || len(t.Toolsets) == 0 {
		return false
	}
	allowed := map[string]map[string]bool{
		"memory-tools": {
			"list_memories": true, "read_memory": true,
			"write_memory": true, "append_memory": true,
			"search_memory": true, "list_memory_tags": true,
		},
		"run-artifacts":  {"read_artifact": true},
		"text-artifacts": {"write_text_artifact": true, "write_report": true},
		"security-findings": {
			"fact":                  true,
			"list_project_findings": true, "read_project_finding": true,
			"select_project_findings": true, "read_finding_selection": true,
		},
	}
	for _, selection := range t.Toolsets {
		if len(selection.Tools) == 0 {
			return false
		}
		for _, name := range selection.Tools {
			if selection.Ref.Version != "1" || !allowed[selection.Ref.ToolsetID][name] {
				return false
			}
		}
	}
	return true
}
