package contracts

// Review summary tools expose counts only. No selection grants a record read.
const (
	FactsSummaryTool      = "get_facts_summary"
	FindingsSummaryTool   = "get_findings_summary"
	HypothesesSummaryTool = "get_hypotheses_summary"
)
