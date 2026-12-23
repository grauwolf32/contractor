package e2e

import "testing"

func TestSchedulerConcurrencyMatrixIsComplete(t *testing.T) {
	matrix := checkCoverageMatrix[namedCase](t, "scheduler_concurrency_matrix.yml", coverageRules{
		policy:     []string{"limit", "resize", "capacity", "recovery"},
		acceptance: []string{"A1", "A2", "A3", "A4"},
		categories: []string{
			"browser", "cancellation", "claims", "default", "deferred", "invalidation",
			"lease_loss", "matrix", "pause", "persistence", "process", "project_deletion",
			"release", "resize", "runtime_capacity", "shutdown",
		},
		faults: []string{
			"F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10", "F11", "F12",
			"F13", "F14", "F15", "F16", "F17", "F18", "F19",
		},
		gates: []string{"browser", "hardening", "matrix", "process", "release"},
	})
	matrix.missingPolicy("capacity")
	matrix.missingAcceptance("A4")
	matrix.missingCategory("missing category", "lease_loss")
	matrix.missingFault("F19")
	matrix.renamedOwner("renamed owner")
	matrix.missingGate("missing release gate", "release")
}
