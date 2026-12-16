package contracts

// Administrative read capabilities. Reports supply a draft context only.
const (
	AssistantAnalytics = "compare_activity"
	AssistantMaterials = "find_materials"
	AssistantProjects  = "find_projects"
	AssistantChecks    = "get_checks"
	AssistantEvals     = "get_eval_leaderboard"
	AssistantReview    = "get_review_activity"
	AssistantRuns      = "get_runs"
	AssistantReport    = "prepare_report"
)
