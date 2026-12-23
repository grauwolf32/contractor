package e2e

import "testing"

func TestLifecycleControlsHardeningMatrixIsComplete(t *testing.T) {
	matrix := checkCoverageMatrix[namedCase](t, "lifecycle_controls_matrix.yml", coverageRules{
		policy:     []string{"admission", "deletion", "retention", "recovery"},
		acceptance: []string{"A1", "A2", "A3"},
		categories: []string{
			"artifact_exclusion", "browser", "matrix", "pause_semantics", "process",
			"project_deletion", "queue_serialization", "regression", "restart_recovery",
			"retention", "run_purge",
		},
		faults: []string{
			"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
			"F13", "F14", "F15", "F16",
		},
		gates: []string{"browser", "hardening", "matrix", "process", "release"},
	})
	matrix.missingAcceptance("A2")
	matrix.missingCategory("missing category", "retention")
	matrix.missingFault("F16")
	matrix.duplicateOwner()
	matrix.renamedOwner("renamed owner")
	matrix.missingGate("missing gate", "browser")
}
