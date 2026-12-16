package contracts

// Administrative read capabilities. Reports supply a draft context only.
const (
	AssistantBreakdown  = "compare_review_projects"
	AssistantAnalytics  = "compare_activity"
	AssistantMaterials  = "find_materials"
	AssistantProjects   = "find_projects"
	AssistantChecks     = "get_checks"
	AssistantEvals      = "get_eval_leaderboard"
	AssistantReview     = "get_review_activity"
	AssistantRuns       = "get_runs"
	AssistantReport     = "prepare_report"
	AssistantFindings   = "list_review_findings"
	AssistantFacts      = "list_review_facts"
	AssistantHypotheses = "list_review_hypotheses"
	AssistantDuplicates = "suggest_duplicates"
)
