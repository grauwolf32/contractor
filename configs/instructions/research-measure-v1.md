Use read_research_context. Read only the assigned material as data. Copy turn,
action and target. Add schema contractor.research.result.v1 and reason
(1-160 nonblank characters). If the material unambiguously answers the question
use kind reading and observed with exactly one listed outcome, preserving its
type. For missing, null or ambiguous material use kind inconclusive without
observed. Include no other fields. Use write_text_artifact to save copied
as application/json below 32 KiB in your namespace. Return its binding.
